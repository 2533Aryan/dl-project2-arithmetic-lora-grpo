"""GRPO using either all rows uniformly or extra weight on original two-digit product rows."""
import argparse
import json
from steps import digits
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from predict import load_base, messages, hardware, digest, write_json, REVISION, MODEL, MAX_NEW
from reward import arithmetic_reward
from prepare import training_rows
from sft import check_lora


def schedule(steps):
    return sorted({max(1, steps//4), max(1, steps//2), steps})


def distribution(rows, arm, out):
    # Repeat complete, original training rows. No changes to prompts, answers or rewards.
    # Five copies of each target row yield a 50% share in the weighted pool.
    target = [r for r in rows if digits(r)]
    if len(rows)!=1800 or len(target)!=300:
        raise ValueError("Unexpected training set composition")
    pool = list(rows) if arm=="uniform" else list(rows)+4*target
    stats={"arm":arm, "unique_train_rows":len({r["id"] for r in pool}), "pool_size":len(pool),
           "product_rows":sum(digits(r) is not None for r in pool)}
    write_json(out/"sampling.json",stats)
    print(stats)
    return pool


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
    rows = distribution(training_rows(),a.arm,a.out)
    set_seed(a.seed)
    net.train()
    ds = Dataset.from_list([{"prompt":messages(r["expression"]), "answer":int(r["answer"])}
                            for r in rows])
    cfg = GRPOConfig(
        output_dir=str(a.out), max_steps=a.steps, seed=a.seed, data_seed=a.seed,
        num_generations=8, per_device_train_batch_size=8, gradient_accumulation_steps=2,
        max_prompt_length=128, max_completion_length=MAX_NEW, temperature=1.05,
        top_p=1.0, top_k=None, beta=0.002, loss_type="grpo", num_iterations=1,
        learning_rate=4e-6, lr_scheduler_type="cosine", max_grad_norm=1.0, weight_decay=0.0,
        fp16=not a.cpu and base.dtype==torch.float16, bf16=not a.cpu and base.dtype==torch.bfloat16,
        use_cpu=a.cpu, gradient_checkpointing=False, use_vllm=False, logging_steps=min(5, a.steps),
        logging_first_step=True, save_strategy="no", report_to="none", remove_unused_columns=False,
        disable_tqdm=True, dataloader_pin_memory=not a.cpu
    )
    trainer=GRPOTrainer(model=net, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward,
                        train_dataset=ds, callbacks=[Snapshots(a.out)])
    # Use a modest starting scale for FP16 on a T4.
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
    p.add_argument("--arm",choices=["uniform","weighted"],required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    if a.steps<1:
        p.error("Expected a positive number of GRPO steps")
    run(a)
