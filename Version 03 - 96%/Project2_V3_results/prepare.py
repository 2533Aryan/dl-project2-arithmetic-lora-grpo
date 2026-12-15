"""Training only. Obtain optional working from the allowed Qwen model on the original train.csv.

Never construct another question or compute a numerical answer. A training response may
start with symbols copied from the original row. Qwen supplies the rest of the working.
Any intermediate numerals are masked in SFT. The inference module never imports this file.
"""
import argparse
import collections
from steps import collect, digits
import re
import time
from pathlib import Path

import torch
from transformers import GenerationConfig, set_seed
from predict import load_base, messages, read_csv, digest, write_json, hardware, MODEL, REVISION

TRAIN_HASH = "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6"
N = r"([0-9]+)"


def layout(expression):
    # Only rearrange existing operand strings for the start of the TRAINING reply.
    # Return the remaining operator and original operand to check copying, not to evaluate them.
    m = re.fullmatch(N+r" \+ "+N+r" \* "+N, expression)
    if m:
        a, b, c = m.groups()
        return b+" * "+c, a+" + ", ""
    m = re.fullmatch(r"\("+N+" - "+N+r"\) \* "+N, expression)
    if m:
        a, b, c = m.groups()
        return a+" - "+b, "", " * "+c
    m = re.fullmatch(N+r" \* "+N+" - "+N, expression)
    if m:
        a, b, c = m.groups()
        return a+" * "+b, "", " - "+c
    if re.fullmatch(N+r" [-+*] "+N, expression):
        return None
    raise ValueError("Unexpected training format")


def training_rows():
    if digest("train.csv") != TRAIN_HASH:
        raise ValueError("This training routine expects the original 1,800-row train.csv")
    rows = read_csv("train.csv")
    if len(rows)!=1800 or len(set(r["id"] for r in rows)) != 1800:
        raise ValueError("Duplicate or missing training rows")
    return rows


def balanced_subset(rows, per_type=0):
    # Only used with train.csv. The short experiment takes the first 25 rows of each form.
    if not per_type:
        return list(rows)
    counts=collections.Counter()
    chosen=[]
    for r in rows:
        kind="".join(c for c in r["expression"] if c in "()*+-")
        counts[kind]+=1
        if counts[kind]<=per_type:
            chosen.append(r)
    if len(chosen)!=6*per_type:
        raise ValueError("Expected six groups of training questions")
    return chosen


def accepted_mid(row, text):
    # Check the two lines of the proposed working using string matches only.
    # The last result must equal the ORIGINAL training answer. No extra math labels.
    first, left, right = layout(row["expression"])
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(lines)<2:
        return None
    match = re.fullmatch(re.escape(first)+r"\s*=\s*([+-]?[0-9]{1,6})", lines[0])
    if not match:
        return None
    mid = match[1]
    expected = left+mid+right+"="+row["answer"]
    if re.sub(r"\s+", "", lines[1]) != expected.replace(" ", ""):
        return None
    return mid


@torch.inference_mode()
def propose(net, tok, rows, batch, sample=False):
    net.eval()
    options = dict(do_sample=sample, max_new_tokens=28, num_beams=1, num_return_sequences=1,
                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                   use_cache=True, repetition_penalty=1.0)
    if sample:
        options.update(temperature=0.85, top_p=0.96, top_k=0)
    cfg = GenerationConfig(**options)
    for i in range(0,len(rows),batch):
        group = rows[i:i+batch]
        prefixes = [layout(r["expression"])[0]+" = " for r in group]
        texts = [tok.apply_chat_template(messages(r["expression"]), tokenize=False,
                   add_generation_prompt=True)+p for r,p in zip(group,prefixes)]
        inp = tok(texts,padding=True,return_tensors="pt",add_special_tokens=False).to(net.device)
        ids = net.generate(**inp,generation_config=cfg)
        completions = tok.batch_decode(ids[:,inp["input_ids"].shape[1]:],skip_special_tokens=True)
        for row, prefix, completion in zip(group,prefixes,completions):
            yield row, prefix+completion


def build(out, seed=42, batch=32, rounds=3, cpu=False, per_type=0):
    set_seed(seed)
    rows=balanced_subset(training_rows(),per_type)
    multi=[r for r in rows if layout(r["expression"]) is not None]
    net,tok = load_base(cpu)
    short=[r for r in multi if not digits(r)]
    long=[r for r in multi if digits(r)]
    started=time.monotonic()
    good={}
    counts=[]
    for method, source in (("short",short), ("partial products",long)):
        for k in range(rounds):
            todo=[r for r in source if r["id"] not in good]
            if not todo:
                break
            before=len(good)
            for i in range(0,len(todo),batch):
                group=todo[i:i+batch]
                if method=="short":
                    for r,text in propose(net,tok,group,batch,sample=k>0):
                        if accepted_mid(r,text) is not None:
                            good[r["id"]]=text
                else:
                    good.update(collect(net,tok,group,sample=k>0))
                if i%(batch*4)==0 or i+batch>=len(todo):
                    print(method,"pass",k+1,"processed",i+len(group),"/",len(todo),
                          "accepted this pass",len(good)-before,flush=True)
            counts.append(dict(strategy=method,trial=k+1,attempted=len(todo),accepted=len(good)-before))
    stats={**hardware(), "model":MODEL, "revision":REVISION, "seed":seed, "batch":batch,
           "seconds":time.monotonic()-started, "train_sha256":TRAIN_HASH, "proposed_rows":len(multi),
           "rounds":rounds, "passes":counts, "accepted":len(good),
           "partial_product_rows":len(long), "partial_product_accepted":sum(r["id"] in good for r in long),
           "accepted_by_difficulty":dict(collections.Counter(r["difficulty"] for r in multi if r["id"] in good))}
    print(stats)
    write_json(out/"working.json",good)
    write_json(out/"stats.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("runs/prepare"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--per-type",type=int,default=0,help="Optional training-only smoke check")
    a=p.parse_args()
    if a.batch<1 or a.rounds<1:
        p.error("Invalid batch size or training pass count")
    build(a.out,a.seed,a.batch,a.rounds,a.cpu,a.per_type)
