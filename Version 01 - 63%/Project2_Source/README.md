# Arithmetic reasoning with Qwen2.5, LoRA and GRPO

This is a fresh experiment for the Fall 2026 NYU Deep Learning Project 2. It runs on one GPU. It does not import a previous submission or any saved team weights. The final CSV and all scores must come from an executed run.

## Run in Colab

Use the private notebook with its embedded competition CSVs, or run the data-free notebook and supply the four original CSVs when prompted. Choose a GPU runtime. Run the cells in order. The default notebook runs all comparisons. It downloads one results archive when the final stage succeeds. No Kaggle credentials are needed. Save a copy of the executed notebook with its outputs. Keep the private notebook and the course CSVs out of the public repository.

## Run from a clean working directory

Use a current CUDA GPU with a compatible PyTorch installation. The course suggests PyTorch 2.7.1 with CUDA 12.6 as one option. The runner uses the installed PyTorch build and records its version. Install Matplotlib if needed. Put the four original CSVs beside the scripts. Use Python 3.11 or 3.12 if setting up a new environment.

```bash
python -m pip install -r requirements.txt matplotlib
python workflow.py all
```

Use the same command again to skip finished stages. An interrupted training stage starts that stage over. If settings change, use a fresh working directory. Keep a separate backup of completed runs. To reproduce the default workflow one stage at a time, run the following commands.

```bash
python workflow.py check
python workflow.py frozen
python workflow.py sft
python workflow.py standard
python workflow.py partial
python workflow.py course
python workflow.py review
python workflow.py final
```

The active options are recorded in `runs/settings.json`. The defaults are seed 42, up to 4 SFT epochs and 90 steps per GRPO variant. If these change, pass the same `--seed`, `--epochs` and `--steps` to each stage. The course reference uses its own fixed defaults. Inspect `runs/commands.txt` for the exact subprocess commands.

## Reproduce the final predictions

Place the original test and sample submission CSVs beside the scripts. Run this command in a fresh output directory with the exported adapter.

```bash
python predict.py submit --adapter runs/final/adapter --out replay
```

Every prompt contains only a fixed instruction and the expression. The raw continuation is decoded with one greedy sequence, one beam, a 16-token limit and no sampling. The supplied parser in `reward.py` extracts the answer. Invalid completions stay at the course sentinel. No fallback inference, solver or manual editing is used. The CSV follows the template's ID order. Different GPU precision or kernels can change near-tied model decisions. Preserve the original environment inventory and generated traces.

## Experiment and selection

- The frozen base is Qwen/Qwen2.5-0.5B-Instruct. The direct-answer path pins revision 7ae557604adf67be50417f59c2c2f167def9a775. The supplied course baseline uses the original loader.
- The course comparison calls the unchanged baseline and parser. It reports the original prompt before and after the supplied 150-step GRPO run. The new path also measures the frozen base with its own direct-answer prompt.
- The new LoRA setup adapts q, k, v and o at rank 4 with alpha 8, plus down at rank 3 with alpha 6 in each of 24 layers. It asserts exactly 955,392 trainable LoRA parameters and freezes the base.
- SFT shuffles only train.csv, uses full-vocabulary cross-entropy on the labeled final line and end token, and ignores prompt and padding positions. The defaults are batch 16 and AdamW with learning rate 0.0001. Retain the highest exact-match validation epoch. Stop after two epochs without improvement.
- Both new GRPO arms start from that same adapter. They sample four completions per training question, two groups per update, at temperature 1.0. KL coefficient is 0.01 and learning rate starts at 0.000008 with cosine decay. The trainer uses the frozen base as its reference when disabling LoRA. The course reward gives 1 for exact, 0.1 for a valid wrong output and 0 for invalid. The variation adds up to 0.15 for right-aligned matching characters of a valid incorrect answer, normalized by the longer string length. It uses the training label only. This tests whether more groups receive different rewards. Compare exact match across arms because the reward scales differ.
- Compare the two arms at equal steps. Each saves an early and last checkpoint. Use all 300 validation rows to choose among these GRPO checkpoints. Break exact-match ties by standard reward first, then by earlier step within the same arm. The SFT-only and course runs serve as references. Only the selected model is applied to the 600 test rows.
- The report should distinguish any measured gains from prompt changes, SFT and GRPO. A negative GRPO contribution should be reported as observed. Results are model-selection estimates from one validation set.

## Files to keep

The final archive includes the selection, training logs, reward plot, configurations, scripts, adapter, inference log, raw generations and submission CSV. The validation examples use the first correct and incorrect answer available per difficulty. The optional checkpoint archive includes the completed stages up to that point. Reuse it in a fresh session by restoring the `runs` folder next to the scripts before rerunning the same configuration. Do not merge different runs. Check what the course permits you to redistribute before posting validation traces or starter materials. Never commit tokens or private notebook data.

## Credits for the team to review

- NYU Deep Learning, Project 2, Fall 2026. Assignment, competition data, baseline.py and reward.py provided by course staff.
- The team's original train_arithmetic.py provided the LoRA allocation and motivated the digit-overlap experiment. This implementation uses standard text generation and the course parser.
- OpenAI ChatGPT (Codex) assisted with the code audit, implementation, testing and Colab packaging. Review and disclose the assistance actually used.
- Qwen team, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Hu et al., [LoRA](https://arxiv.org/abs/2106.09685). Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300). The training implementation uses Hugging Face Transformers, PEFT and TRL.
