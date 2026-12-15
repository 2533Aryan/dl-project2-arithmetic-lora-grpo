"""Optional warm start using only the supplied training answers, with completion-only loss."""
import argparse
import random
import time
from pathlib import Path

import torch
from peft import get_peft_model, LoraConfig
from transformers import set_seed
from predict import load_base, evaluate, messages, read_csv, write_json, hardware, MODEL, REVISION


def new_lora(base):
    # Same allocation as the team run. No restricted output vocabulary.
    config = LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, bias="none", lora_dropout=0.0,
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
                        rank_pattern={"down_proj": 3}, alpha_pattern={"down_proj": 6})
    return get_peft_model(base, config)


def check_lora(net):
    pairs = [(name, p) for name, p in net.named_parameters() if p.requires_grad]
    count = sum(p.numel() for _, p in pairs)
    if count != 955392 or count > 1000000 or not all("lora_" in n for n, _ in pairs):
        raise ValueError(f"Unexpected trainable tensors, count={count}")
    for _, p in pairs:
        p.data = p.data.float()
    print(f"Trainable LoRA parameters = {count:,}", flush=True)
    return count


def encode(tok, row):
    prompt = tok.apply_chat_template(messages(row["expression"]), tokenize=True, add_generation_prompt=True)
    target = tok.encode("FINAL: " + row["answer"], add_special_tokens=False) + [tok.eos_token_id]
    return prompt + target[:-1], target


def pack(batch, pad, device):
    # Align target tokens with the final prediction positions, masking the prompt and all padding.
    width = max(len(x) for x, _ in batch)
    k = max(len(y) for _, y in batch)
    x = torch.tensor([[pad]*(width-len(x))+x for x, _ in batch], device=device)
    y = torch.tensor([[-100]*(k-len(y))+y for _, y in batch], device=device)
    mask = x.ne(pad).long()
    positions = (mask.cumsum(1)-1).clamp_min(0)
    return x, y, mask, positions


def train(a):
    set_seed(a.seed)
    base, tok = load_base(a.cpu)
    model = new_lora(base)
    count = check_lora(model)
    train = [encode(tok, r) for r in read_csv("train.csv")]
    if len(train) != 1800:
        raise ValueError("Expected 1,800 training rows")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    fp16 = base.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    best, best_epoch, logs, train_seconds = -1, 0, [], 0.0
    if not a.cpu:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs+1):
        data = train.copy()
        random.Random(a.seed+epoch).shuffle(data)
        model.train()
        t = time.monotonic()
        total, tokens, steps = 0., 0, 0
        for i in range(0, len(data), a.batch):
            x, y, mask, positions = pack(data[i:i+a.batch], tok.pad_token_id, model.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=x, attention_mask=mask, position_ids=positions,
                           use_cache=False, logits_to_keep=y.size(1)).logits
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0,1), y.flatten(), ignore_index=-100)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite SFT loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            n = int(y.ne(-100).sum())
            total += loss.item()*n
            tokens += n
            steps += 1
            if steps == 1 or steps % 20 == 0:
                print(f"SFT epoch {epoch}, batch {steps}, token loss {total/tokens:.4f}", flush=True)
            del logits, loss
            if a.max_batches and steps >= a.max_batches:
                break
        train_seconds += time.monotonic()-t
        score = evaluate(model, tok, out / f"epoch_{epoch}")
        if score > best:
            best, best_epoch = score, epoch
            model.save_pretrained(out/"adapter", safe_serialization=True, save_embedding_layers=False)
        logs.append(dict(epoch=epoch, loss=total/tokens, steps=steps, accuracy=score, train_seconds=train_seconds))
        write_json(out/"stats.json", {**hardware(), "base_model": MODEL, "revision": REVISION,
          "trainable_parameters": count, "batch": a.batch, "seed": a.seed, "lr": a.lr,
          "requested_epochs": a.epochs, "max_batches": a.max_batches, "best_epoch": best_epoch, "seconds": train_seconds, "history": logs})
        if epoch-best_epoch >= 2:
            print("Stopping after two epochs without validation improvement.")
            break
    print(f"Selected SFT epoch {best_epoch}, accuracy {best:.2%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/sft"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-batches", type=int, default=0, help="Smoke test only. Zero uses all training rows.")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0:
        p.error("Expected positive settings")
    train(args)
