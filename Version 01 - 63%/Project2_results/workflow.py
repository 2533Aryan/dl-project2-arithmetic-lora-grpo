"""Run one project stage at a time in fresh processes. Only final() can request test predictions."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from collections import Counter

from predict import (LEVELS, MODEL, REVISION, TEMPLATE, digest, read_csv,
                     validation_scores, write_json, INVALID, parse_answer)

ROOT = Path("runs")
SOURCES = ["predict.py", "sft.py", "grpo.py", "workflow.py", "reward.py", "baseline.py", "requirements.txt"]
DATA = ["train.csv", "validation.csv", "test.csv", "sample_submission.csv"]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_data():
    for name, n in zip(DATA, (1800, 300, 600, 600)):
        rows = read_csv(name)
        ids = [r["id"] for r in rows]
        if len(rows) != n or len(set(ids)) != n or any(not x for x in ids):
            raise ValueError(f"{name} does not contain {n} unique IDs")
        if name != "sample_submission.csv":
            if Counter(r["difficulty"] for r in rows) != {k:n//3 for k in LEVELS}:
                raise ValueError("Unexpected difficulty counts")
            if any(not r["expression"].strip() for r in rows):
                raise ValueError("Missing expression")
        if name in ("train.csv", "validation.csv"):
            if any(int(r["answer"]) == INVALID for r in rows):
                raise ValueError("Missing label")
        if name == "test.csv":
            if "answer" in rows[0]:
                raise ValueError("Use the original unlabeled test file")
            test_ids = set(ids)
        if name == "sample_submission.csv":
            if test_ids != set(ids) or list(rows[0]) != ["id", "answer"]:
                raise ValueError("Incorrect template")
        print(name, len(rows), "unique IDs")
    train = {r["expression"] for r in read_csv("train.csv")}
    val = {r["expression"] for r in read_csv("validation.csv")}
    print("Exact train/validation expression overlaps =", len(train & val))


def call(*args):
    args = list(map(str, args))
    print("\nRunning", " ".join(args), flush=True)
    with (ROOT/"commands.txt").open("a", encoding="utf-8") as log:
        log.write("python "+" ".join(args)+"\n")
    subprocess.run([sys.executable, "-u", *args], check=True)


def check_runtime(a):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this notebook. Select a GPU runtime.")
    import transformers, peft, trl, accelerate, datasets
    from trl import GRPOTrainer
    print("GPU", torch.cuda.get_device_name(), "Torch", torch.__version__,
          "Precision", "BF16" if torch.cuda.get_device_capability()[0] >= 8 else "FP16")
    for module in [transformers, peft, trl, accelerate, datasets]:
        print(module.__name__, module.__version__)
    check_data()
    call("reward.py")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    # Keep a version inventory without local paths or authenticated package locations.
    (ROOT/"packages.txt").write_text("".join(x+"\n" for x in frozen.splitlines()
                                              if "==" in x and "@" not in x and "/" not in x))
    print("Model revision", REVISION)


def fit_sft(a):
    stats = ROOT/"sft"/"stats.json"
    if not (ROOT/"sft"/"finished.json").exists():
        call("sft.py", "--epochs", a.epochs, "--seed", a.seed)
        write_json(ROOT/"sft"/"finished.json", {"best_epoch":load(stats)["best_epoch"]})
    epoch = load(stats)["best_epoch"]
    print("SFT best validation epoch", epoch, load(ROOT/"sft"/f"epoch_{epoch}"/"metrics.json"))


def validate(path, adapter=None):
    if not (path/"inference.json").exists():
        cmd = ["predict.py", "frozen" if adapter is None else "validate", "--out", path]
        if adapter is not None:
            cmd.extend(["--adapter", adapter])
        call(*cmd)
    if adapter and load(path/"inference.json")["adapter_sha256"] != digest(adapter/"adapter_model.safetensors"):
        raise ValueError("Saved validation does not match these weights. Use a fresh run folder.")
    return load(path/"metrics.json")


def grpo_run(a, kind):
    path = ROOT/kind
    if not (ROOT/"sft"/"finished.json").exists():
        raise ValueError("Run the SFT cell first")
    if not (path/"stats.json").exists():
        call("grpo.py", "--out", path, "--steps", a.steps, "--reward", kind, "--seed", a.seed)
    if load(path/"stats.json")["sft_sha256"] != digest(ROOT/"sft"/"adapter"/"adapter_model.safetensors"):
        raise ValueError("Warm start mismatch")
    for which in ("early", "last"):
        adapter = path/which
        if adapter.exists():
            validate(path/(which+"_val"), adapter)


def course_predictions(name, adapter=None):
    path = ROOT/name
    path.mkdir(exist_ok=True, parents=True)
    if (path/"metrics.json").exists():
        return
    args = ["baseline.py", "predict", "--data", "validation.csv", "--output", path/"validation.csv"]
    if adapter:
        args.extend(["--adapter", adapter])
    call(*args)
    traces = [json.loads(s) for s in (path/"validation.jsonl").read_text().splitlines()]
    write_json(path/"metrics.json", validation_scores(read_csv("validation.csv"), traces))


def course(a):
    # The two original course scripts are used unchanged. Their prompt differs from the new one.
    course_predictions("course_frozen")
    path = ROOT/"course"
    if not (path/"stats.json").exists():
        call("baseline.py", "train", "--data", "train.csv", "--steps", 150, "--rank", 8,
             "--lr", "2e-5", "--seed", 42, "--output", path)
    course_predictions("course", path/"adapter")


def results():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, eligible = [], []
    def add(label, folder, adapter=None):
        f = ROOT/folder/"metrics.json"
        if not f.exists():
            return
        m = load(f)
        if m["all"]["total"] != 300:
            raise ValueError("Only full validation passes are comparable")
        row = {"method":label, **{k: m[k]["accuracy"] for k in ("all",)+LEVELS},
               "invalid":m["all"]["invalid"], "correct":m["all"]["correct"]}
        rows.append(row)
        if adapter is not None:
            if load(f.parent/"inference.json")["adapter_sha256"] != digest(adapter/"adapter_model.safetensors"):
                raise ValueError("Validation adapter mismatch")
            if digest(adapter/"adapter_model.safetensors") == digest(ROOT/"sft"/"adapter"/"adapter_model.safetensors"):
                return
            eligible.append((row, adapter, f.parent))
    add("Frozen / course prompt", "course_frozen")
    add("Supplied GRPO / course prompt", "course")
    add("Frozen / direct prompt", "frozen")
    sft = load(ROOT/"sft"/"stats.json")
    add("SFT only", "sft/epoch_"+str(sft["best_epoch"]))
    sft_acc = rows[-1]["all"]
    curves = []
    for kind in ("standard", "partial", "course"):
        path = ROOT/kind
        if not (path/"stats.json").exists():
            continue
        stats = load(path/"stats.json")
        if kind != "course":
            for which, step in (("early", max(1, stats["steps"]//3)), ("last",stats["steps"])):
                add(f"SFT + GRPO / {kind} / {step}", f"{kind}/{which}_val", path/which)
        hist = load(path/"history.json")
        pts = [(s["step"],s["reward"],s.get("frac_reward_zero_std")) for s in hist if "reward" in s]
        if pts:
            curves.append((kind, pts))
    if not eligible:
        raise ValueError("First train and validate at least one adapted GRPO model.")
    # The winner is chosen solely from trained GRPO candidates by exact validation accuracy.
    # Stable ordering prioritizes the standard reward, then the earlier checkpoint, on ties.
    best, adapter, valdir = max(eligible, key=lambda x:x[0]["correct"])
    print("\nMethod".ljust(40), "Overall    Easy  Medium    Hard   Invalid")
    for row in rows:
        print(row["method"].ljust(39), " ".join(f"{row[col]:7.2%}" for col in ("all",)+LEVELS),
              f"{row['invalid']:7d}")
    with (ROOT/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info = {"method":best["method"],"adapter":str(adapter),"validation":best,
            "adapter_sha256":digest(adapter/"adapter_model.safetensors"),
            "grpo_minus_sft_pp":100*(best["all"]-sft_acc)}
    write_json(ROOT/"selection.json", info)
    print("Selected", info["method"], f"GRPO change from SFT {info['grpo_minus_sft_pp']:+.2f} pp")
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(11.3,4.0), constrained_layout=True)
        for (name,pts), color in zip(curves, ("#245B8F","#AF4518","#238363")):
            x,y,z = zip(*pts)
            axes[0].plot(x,y,marker=".",lw=1.5,color=color,label=name)
            if None not in z:
                axes[1].plot(x,z,marker=".",lw=1.5,color=color,label=name)
        for axis,title,ylab in zip(axes,["Training reward","Groups with identical rewards"],
                                   ["Mean reward","Fraction of sampled groups"]):
            axis.set(xlabel="Optimizer step", ylabel=ylab, title=title, ylim=(-.04,1.04))
            axis.grid(axis="y",alpha=.22)
            axis.spines[['right','top']].set_visible(False)
            if axis.lines:
                axis.legend(frameon=False)
        fig.savefig(ROOT/"reward.png",dpi=170)
        plt.close(fig)
    val = {r["id"]:r for r in read_csv("validation.csv")}
    examples = {}
    for line in (valdir/"validation.jsonl").read_text().splitlines():
        t = json.loads(line)
        r = val[t["id"]]
        flag = "correct" if t["prediction"]==int(r["answer"]) else "incorrect"
        key = r["difficulty"]+" "+flag
        if key not in examples:
            examples[key] = {**r, **t}
            print(key, r["expression"], "model", repr(t["completion"]), "label", r["answer"])
    write_json(ROOT/"validation_examples.json", examples)
    return info


def archive(complete):
    # Exclude competition input files. Keep exact scripts, weights, logs and predictions.
    name = "Project2_results.zip" if complete else "Project2_checkpoint.zip"
    with zipfile.ZipFile(name, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for item in SOURCES+["README.md"]:
            z.write(item)
        for f in ROOT.rglob("*"):
            if f.is_file() and f.suffix not in (".tmp", ".bin") and "__pycache__" not in f.parts:
                z.write(f)
    print("Saved", name)


def finish():
    final = ROOT/"final"
    if (final/"submission.csv").exists():
        if not (final/"inference.json").exists():
            raise RuntimeError("Incomplete final manifest. Inspect the output directory first.")
        print("Reusing the existing test pass. No new predictions were generated.")
    else:
        info = results()
        adapter = Path(info["adapter"])
        shutil.copytree(adapter, final/"adapter", dirs_exist_ok=True)
        write_json(final/"selection.json", info)
        call("predict.py","submit","--adapter",final/"adapter","--out",final)
    meta = load(final/"inference.json")
    if (digest(final/"submission.csv") != meta["submission_sha256"] or
        digest(final/"adapter"/"adapter_model.safetensors") != meta["adapter_sha256"] or
        meta["adapter_sha256"] != load(final/"selection.json")["adapter_sha256"]):
        raise ValueError("Final artifact integrity check failed")
    sample = read_csv("sample_submission.csv")
    saved = read_csv(final/"submission.csv")
    traces = [json.loads(s) for s in (final/"submission.jsonl").read_text().splitlines()]
    by_id = {t["id"]:parse_answer(t["completion"]) for t in traces}
    if len(by_id) != 600 or len(traces) != 600 or len(saved) != 600 or [r["id"] for r in saved]!=[r["id"] for r in sample]:
        raise ValueError("Expected 600 correctly ordered, unique predictions")
    if not all(by_id[r["id"]] == int(r["answer"]) for r in saved):
        raise ValueError("CSV and model traces differ")
    print("Verified all 600 predictions against the official parser and saved generations.")
    print("Final adapter",load(final/"selection.json")["method"])
    archive(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["check","frozen","sft","standard","partial","course","review","final","all"])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--steps", type=int, default=90)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    settings = dict(epochs=a.epochs, steps=a.steps, seed=a.seed, model=MODEL, revision=REVISION, prompt=TEMPLATE,
                    files={k:digest(k) for k in SOURCES+DATA})
    config = ROOT/"settings.json"
    if config.exists() and load(config) != settings:
        raise RuntimeError("Code, data or settings changed. Save the first run and use a fresh working directory.")
    write_json(config, settings)
    stages = ["check","frozen","sft","standard","partial","course","review","final"] if a.stage=="all" else [a.stage]
    for stage in stages:
        if (ROOT/"final"/"submission.csv").exists() and stage not in ("check","review","final"):
            print("Final predictions exist. Keeping the existing experiment.")
            continue
        if stage=="check":
            check_runtime(a)
        elif stage=="frozen":
            validate(ROOT/"frozen")
        elif stage=="sft":
            fit_sft(a)
        elif stage in ("standard","partial"):
            grpo_run(a, stage)
            results()
            archive(False)
        elif stage=="course":
            course(a)
        elif stage=="review":
            results()
            archive(False)
        elif stage=="final":
            finish()


if __name__ == "__main__":
    main()
