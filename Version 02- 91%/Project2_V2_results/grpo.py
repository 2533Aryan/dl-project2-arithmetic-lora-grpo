"""GRPO using either all rows uniformly or extra weight on SFT training mistakes."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from predict import load_base, messages, hardware, digest, write_json, generate, REVISION, MODEL, MAX_NEW
from reward import arithmetic_reward, INVALID
from prepare import training_rows
from sft import check_lora


def schedule(steps):
    return sorted({max(1, steps//8), max(1, steps//2), steps})


def reweight(rows, misses, seed):
    """Resample the original rows only. Never edit question text or reference answers."""
    correct = [r for r in rows if r["id"] not in misses]
    incorrect = [r for r in rows if r["id"] in misses]
    if not correct or not incorrect:
        return list(rows)
    rng = random.Random(seed)
    # Cap the number of repeats of any single example. Retain the same training-set length.
    n = min(len(rows)//2, 6*len(incorrect))
    n = max(n, len(incorrect))
    def take(group, count):
        pool = []
        while len(pool)<count:
            chunk=group.copy()
            rng.shuffle(chunk)
            pool.extend(chunk)
        return pool[:count]
    resampled = take(incorrect, n)+take(correct, len(rows)-n)
    rng.shuffle(resampled)
    return resampled


def focus(net, tok, rows, out, seed):
    # Greedy evaluation on TRAIN only for data reweighting, before updating this adapter.
    print("Finding training mistakes on train.csv", flush=True)
    started = time.monotonic()
    outputs = generate(net,tok,rows,batch=32)
    assert [r["id"] for r in rows]==[p["id"] for p in outputs]
    missed = {r["id"] for r,p in zip(rows,outputs)
              if p["prediction"]==INVALID or p["prediction"]!=int(r["answer"])}
    resampled = reweight(rows,missed,seed)
    write_json(out/"sampling.json",dict(train_mistakes=len(missed), train_size=len(rows),
             resampled_mistakes=sum(r["id"] in missed for r in resampled),
             seconds=time.monotonic()-started, missed_train_ids=sorted(missed)))
    print(f"Initial errors on train.csv = {len(missed)}/{len(rows)}", flush=True)
    return resampled


class Snapshots(TrainerCallback):
    def __init__(self, out):
        self.out = out

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step in schedule(state.max_steps) and state.global_step < state.max_steps:
            model.save_pretrained(self.out/f"step_{state.global_step}", safe_serialization=True,
                                  save_embedding_layers=False)
        return control

    def on_log(self, args, state, control, **kwargs):
        write_json(self.out/"history.json", state.log_history)


def run(a):
    set_seed(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    base, tok = load_base(a.cpu)
    net = PeftModel.from_pretrained(base, str(a.sft), is_trainable=True)
    count = check_lora(net)
    before = {n:p.detach().cpu().clone() for n,p in net.named_parameters() if p.requires_grad}
    rows = training_rows()
    if a.arm=="focused":
        rows = focus(net,tok,rows,a.out,a.seed)
    set_seed(a.seed)
    net.train()
    ds = Dataset.from_list([{"prompt":messages(r["expression"]), "answer":int(r["answer"])}
                            for r in rows])
    cfg = GRPOConfig(
        output_dir=str(a.out), max_steps=a.steps, seed=a.seed, data_seed=a.seed,
        num_generations=4, per_device_train_batch_size=4, gradient_accumulation_steps=2,
        max_prompt_length=128, max_completion_length=MAX_NEW, temperature=1.05,
        top_p=1.0, top_k=None, beta=0.002, loss_type="grpo", num_iterations=1,
        learning_rate=5e-6, lr_scheduler_type="cosine", max_grad_norm=1.0, weight_decay=0.0,
        fp16=not a.cpu and base.dtype==torch.float16, bf16=not a.cpu and base.dtype==torch.bfloat16,
        use_cpu=a.cpu, gradient_checkpointing=False, use_vllm=False, logging_steps=min(5, a.steps),
        logging_first_step=True, save_strategy="no", report_to="none", remove_unused_columns=False,
        disable_tqdm=True, dataloader_pin_memory=not a.cpu
    )
    trainer=GRPOTrainer(model=net, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward,
                        train_dataset=ds, callbacks=[Snapshots(a.out)])
    # A three-step pilot leaves little room for automatic FP16 scale backoff on a T4.
    scaler = getattr(trainer.accelerator, "scaler", None)
    if cfg.fp16 and scaler is not None and scaler.is_enabled():
        state = scaler.state_dict()
        state["scale"] = 512.0
        scaler.load_state_dict(state)
    if not a.cpu:
        torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    trainer.train()
    seconds=time.monotonic()-t
    if not all(torch.isfinite(p).all().item() for p in net.parameters() if p.requires_grad):
        raise RuntimeError("Invalid adapter weights")
    delta = sum((p.detach().cpu()-before[n]).square().sum().item()
                for n,p in net.named_parameters() if p.requires_grad)**0.5
    if not delta>0 or trainer.state.global_step!=a.steps:
        raise RuntimeError("GRPO did not complete with updated LoRA weights")
    net.save_pretrained(a.out/f"step_{a.steps}", safe_serialization=True, save_embedding_layers=False)
    write_json(a.out/"history.json", trainer.state.log_history)
    stats = dict(**hardware(), seconds=seconds, model=MODEL, revision=REVISION, seed=a.seed,
                 steps=trainer.state.global_step, trainable_parameters=count, arm=a.arm,
                 snapshots=schedule(a.steps), group_size=cfg.num_generations, temperature=cfg.temperature,
                 beta=cfg.beta, learning_rate=cfg.learning_rate, max_completion_length=cfg.max_completion_length,
                 sft_sha256=digest(a.sft/"adapter_model.safetensors"), parameter_change_l2=delta)
    write_json(a.out/"stats.json",stats)
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sft",type=Path,default=Path("runs/sft/adapter"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=["uniform","focused"],required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    if a.steps<1:
        p.error("Expected a positive number of GRPO steps")
    run(a)
