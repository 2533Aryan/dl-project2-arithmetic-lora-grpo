"""One greedy Qwen completion per expression. No score-dependent retries or answer repairs."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from reward import parse_answer, INVALID

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LEVELS = ("easy", "medium", "hard")
MAX_NEW = 16
BATCH = 16
TEMPLATE = ("Calculate {expression}. Use standard order of operations. "
            "Reply with only one line in the format FINAL: <integer>.")


def messages(expression):
    return [{"role": "user", "content": TEMPLATE.format(expression=expression)}]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_base(cpu=False):
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU and rerun setup.")
    device = "cpu" if cpu else "cuda"
    dtype = torch.bfloat16 if cpu or torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True
    ).to(device)
    net.requires_grad_(False)
    print("Loaded", MODEL, REVISION, device, dtype, flush=True)
    return net, tok


def hardware():
    return {"device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            "torch": str(torch.__version__), "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else None}


def validation_scores(records, predictions):
    if len(records) != len(predictions) or not all(r["id"] == t["id"] for r, t in zip(records, predictions)):
        raise ValueError("Validation IDs differ")
    result = {}
    for level in ("all",) + LEVELS:
        subset = [(r, p) for r, p in zip(records, predictions) if level == "all" or r["difficulty"] == level]
        n = len(subset)
        right = sum(p["prediction"] == int(r["answer"]) and p["prediction"] != INVALID for r, p in subset)
        bad = sum(p["prediction"] == INVALID for _, p in subset)
        result[level] = dict(correct=right, total=n, accuracy=right/n, invalid=bad)
        print(f"{level:7s} {right}/{n} = {right/n:.2%}    invalid {bad}")
    return result


@torch.inference_mode()
def generate(net, tok, records, batch=BATCH):
    net.eval()
    # A new configuration also clears the model's default repetition penalty.
    cfg = GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
                           max_new_tokens=MAX_NEW, use_cache=True, repetition_penalty=1.0,
                           pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    results = []
    for i in range(0, len(records), batch):
        rows = records[i:i+batch]
        prompts = [tok.apply_chat_template(messages(r["expression"]), tokenize=False,
                                            add_generation_prompt=True) for r in rows]
        inp = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(net.device)
        ids = net.generate(**inp, generation_config=cfg)
        suffix = ids[:, inp["input_ids"].shape[1]:]
        texts = tok.batch_decode(suffix, skip_special_tokens=True)
        if len(texts) != len(rows) or suffix.size(1) > MAX_NEW:
            raise ValueError("Generation violated the decoding contract")
        for r, text in zip(rows, texts):
            results.append({"id": r["id"], "completion": text, "prediction": parse_answer(text)})
        if len(results) % (10*batch) == 0:
            print("Generated", len(results), "/", len(records), flush=True)
    return results


def trace_file(path, traces):
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces), encoding="utf-8")


def evaluate(net, tok, out, batch=BATCH):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    val = read_csv("validation.csv")
    traces = generate(net, tok, val, batch)
    scores = validation_scores(val, traces)
    trace_file(out / "validation.jsonl", traces)
    write_json(out / "metrics.json", scores)
    return scores["all"]["accuracy"]


def export_csv(out, sample, traces):
    # Only use the sample's IDs. Its placeholder answer column is ignored.
    ids = [r["id"] for r in sample]
    raw = {t["id"]: t for t in traces}
    if len(set(ids)) != len(ids) or set(ids) != set(raw) or len(traces) != len(ids):
        raise ValueError("Missing or duplicate predictions")
    for t in traces:
        if parse_answer(t["completion"]) != t["prediction"]:
            raise ValueError("Trace and parsed answer disagree")
    tmp = out / "submission.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        writer.writerows((i, raw[i]["prediction"]) for i in ids)
    saved = read_csv(tmp)
    if [r["id"] for r in saved] != ids or any(int(r["answer"]) != raw[r["id"]]["prediction"] for r in saved):
        raise ValueError("Submission failed re-read check")
    tmp.replace(out / "submission.csv")
    print(f"Saved {len(saved)} predictions. Invalid outputs left at {INVALID}:",
          sum(t["prediction"] == INVALID for t in traces))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["frozen", "validate", "submit"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--cpu", action="store_true", help="Use BF16 CPU for local checks")
    args = parser.parse_args()
    if args.batch < 1 or ((args.mode == "frozen") != (args.adapter is None)):
        parser.error("Specify --adapter for validate or submit only, and a positive batch size")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "submit" and (out / "submission.csv").exists():
        raise FileExistsError("Final predictions already exist here. Reuse the saved file.")
    net, tok = load_base(args.cpu)
    if args.adapter:
        net = PeftModel.from_pretrained(net, str(args.adapter), is_trainable=False)
    start = time.monotonic()
    if args.mode != "submit":
        evaluate(net, tok, out, args.batch)
    else:
        test, sample = read_csv("test.csv"), read_csv("sample_submission.csv")
        if not test or any("answer" in r for r in test):
            raise ValueError("Expected unlabeled test rows")
        if len(test) != len(sample) or len(set(r["id"] for r in test)) != len(test) or (
                set(r["id"] for r in test) != set(r["id"] for r in sample)):
            raise ValueError("Test and template ID mismatch")
        traces = generate(net, tok, test, args.batch)
        trace_file(out / "submission.jsonl", traces)
        export_csv(out, sample, traces)
    log = {**hardware(), "model": MODEL, "revision": REVISION, "prompt": TEMPLATE,
           "seconds": time.monotonic()-start, "max_new_tokens": MAX_NEW, "batch": args.batch,
           "do_sample": False, "num_beams": 1, "num_return_sequences": 1,
           "parser_sha256": digest("reward.py"), "script_sha256": digest(__file__)}
    if args.adapter:
        log["adapter_sha256"] = digest(args.adapter / "adapter_model.safetensors")
    if args.mode == "submit":
        log["submission_sha256"] = digest(out / "submission.csv")
    write_json(out / "inference.json", log)


if __name__ == "__main__":
    main()
