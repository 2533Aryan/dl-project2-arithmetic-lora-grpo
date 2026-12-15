"""Paired GRPO experiments from the same SFT adapter. Only the training reward changes."""
import argparse
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from predict import load_base, messages, hardware, digest, read_csv, write_json, REVISION, MODEL
from reward import arithmetic_reward, parse_answer, INVALID
from sft import check_lora


def partial_reward(completions, answer, **kwargs):
    # Only compare the model text and the provided training label. No expression evaluation.
    result = []
    for item, label in zip(completions, answer):
        text = item[0]["content"] if isinstance(item, list) else item
        pred = parse_answer(text)
        if pred == INVALID:
            result.append(0.)
        elif pred == int(label):
            result.append(1.)
        else:
            a, b = str(pred), str(int(label))
            matches = sum(x == y for x, y in zip(a[::-1], b[::-1]))
            result.append(0.1 + 0.15*matches/max(len(a), len(b)))
    return result


class Snapshots(TrainerCallback):
    def __init__(self, out):
        self.out = out

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == max(1, state.max_steps//3) and state.global_step < state.max_steps:
            model.save_pretrained(self.out/"early", safe_serialization=True, save_embedding_layers=False)
        return control

    def on_log(self, args, state, control, **kwargs):
        write_json(self.out/"history.json", state.log_history)


def run(a):
    set_seed(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    base, tok = load_base(a.cpu)
    net = PeftModel.from_pretrained(base, str(a.sft), is_trainable=True)
    count = check_lora(net)
    before = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if p.requires_grad}
    rows = read_csv("train.csv")
    if len(rows) != 1800:
        raise ValueError("Expected 1,800 training examples")
    ds = Dataset.from_list([{"prompt": messages(r["expression"]), "answer": int(r["answer"])}
                            for r in rows])
    reward = arithmetic_reward if a.reward == "standard" else partial_reward
    cfg = GRPOConfig(
        output_dir=str(a.out), max_steps=a.steps, seed=a.seed, data_seed=a.seed,
        num_generations=4, per_device_train_batch_size=8, gradient_accumulation_steps=1,
        max_prompt_length=128, max_completion_length=16, temperature=1.0,
        top_p=1.0, top_k=None, beta=0.01, loss_type="grpo", num_iterations=1,
        learning_rate=8e-6, lr_scheduler_type="cosine", max_grad_norm=1.0, weight_decay=0.0,
        fp16=not a.cpu and base.dtype == torch.float16, bf16=not a.cpu and base.dtype == torch.bfloat16,
        use_cpu=a.cpu, gradient_checkpointing=False, use_vllm=False, logging_steps=min(5, a.steps),
        logging_first_step=True, save_strategy="no", report_to="none", remove_unused_columns=False,
        disable_tqdm=True, dataloader_pin_memory=not a.cpu
    )
    trainer = GRPOTrainer(model=net, args=cfg, processing_class=tok, reward_funcs=reward,
                          train_dataset=ds, callbacks=[Snapshots(a.out)])
    if not a.cpu:
        torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    trainer.train()
    seconds = time.monotonic()-t
    if not all(torch.isfinite(p).all().item() for p in net.parameters() if p.requires_grad):
        raise RuntimeError("Invalid adapter weights")
    delta = sum((p.detach().cpu()-before[n]).square().sum().item()
                for n, p in net.named_parameters() if p.requires_grad)**0.5
    if not delta > 0:
        raise RuntimeError("GRPO did not change the adapter. Inspect rewards and increase steps.")
    net.save_pretrained(a.out/"last", safe_serialization=True, save_embedding_layers=False)
    write_json(a.out/"history.json", trainer.state.log_history)
    stats = dict(**hardware(), seconds=seconds, model=MODEL, revision=REVISION, seed=a.seed,
                 steps=trainer.state.global_step, trainable_parameters=count, reward=a.reward,
                 group_size=cfg.num_generations, temperature=cfg.temperature, beta=cfg.beta,
                 learning_rate=cfg.learning_rate, max_completion_length=cfg.max_completion_length,
                 sft_sha256=digest(a.sft/"adapter_model.safetensors"), parameter_change_l2=delta)
    write_json(a.out/"stats.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sft", type=Path, default=Path("runs/sft/adapter"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reward", choices=["standard", "partial"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=90)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.steps < 1:
        p.error("Expected a positive number of GRPO steps")
    run(a)
