# Project 2 · V3 · Partial products

V2's best GRPO checkpoint answered 281 of 300 validation questions correctly. It got 33 of 50 questions of the form `a * b - c` and 248 of the other 250. This experiment asks whether Qwen can write two simpler products, add them, then subtract. Both the decision to try this method and checkpoint selection use validation results. Treat validation as a model selection measurement.

## Run from the exported code

Put the original train.csv, validation.csv, test.csv and sample_submission.csv in the directory containing these scripts. Start a fresh directory for every independent experiment. Install a CUDA build of PyTorch compatible with your GPU. For the exact environment of a completed run see runs/packages.txt and the individual statistics files.

```bash
python -m pip install -r requirements.txt matplotlib
python workflow.py all --epochs 3 --steps 60 --seed 42
```

The notebook uses those defaults and launches each stage separately. The commands, inputs, settings and source checksums are recorded in runs/commands.txt and runs/settings.json. A repeated stage can reuse completed results within the same run. The private results ZIP omits the original four CSVs and the temporary working.json training cache, which the preparation stage regenerates. For a clean retraining use a fresh folder with only the scripts, dependencies, references and original CSVs. For the same adapter's predictions use the replay command below.

## Model and training

- The sole model is Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. Freeze it before adding LoRA. Across all 24 layers use rank 4 and alpha 8 for query, key, value and output attention projections and rank 3 and alpha 6 for the down projection, without bias or dropout. Verify 955,392 trainable parameters and LoRA-only training in both stages.
- The learner trains on the 1,800 original training rows. It does not use outside questions, generated labeled problems or an external teacher. In prepare.py, the same frozen Qwen proposes working for each original multi-operation question. For a two-digit product followed by subtraction, steps.py uses the digits of the input as the tens and units in the assistant's training response. It keeps the complete original question and progressively extends a single training response. Qwen supplies the numerical results. The first attempt is greedy and failed training rows may receive up to two sampled attempts. This preparation is confined to training.
- The script retains a proposed chain only if the last result matches the supplied training answer. Intermediate values have no independent correctness check. The supervised loss masks all occurrences of those proposed numbers. The model learns the response structure, copied input symbols, place-value formatting and the supplied final label. For a rejected chain, it learns only the opening prefix with no end token. Each original input has one supervised record. The optimizer is AdamW, learning rate 0.0001, batch size 8, gradient norm clip 1.0, up to three epochs. Select the best validation epoch with earlier epochs winning ties.
- Run two GRPO arms from identical copies of that SFT checkpoint. Uniform samples from all 1,800 rows. Weighted gives each of the 300 two-digit product and subtraction rows five times the weight of each other row. This raises their share of the sampling pool from one sixth to one half. Questions and labels are unchanged. All other GRPO settings are identical. Use group size 8, two groups per optimizer step, temperature 1.05, KL coefficient 0.002, initial learning rate 0.000004 with cosine decay, 60 optimizer steps and a 112-token completion cap. The reward is 1 for an exact answer, 0.1 for a valid but wrong integer, zero for an invalid response. The reference model is the frozen base with LoRA disabled. Compare the two arms at matching steps. Comparing V2 and V3 alone cannot isolate the effect of one change.
- Validate at steps 15, 30 and 60. Choose the highest overall exact match among changed GRPO adapters. Ties favor uniform, then the earlier step within an arm. Report the SFT result and the measured GRPO change even if that change is zero or negative. V2 results in references.json come from the prior results archive. The course baseline numbers come from V1. These historical summaries never enter the loss or prompts.

## Inference and reporting

The 285/300 validation threshold is our decision rule for spending a submission. It is not a course rule. A lower score produces a results archive without predictions. Once a submission exists, the notebook reuses the saved predictions. No code uploads anything to Kaggle.

For a selected adapter in a new environment, put the two original test input files beside predict.py and reward.py. Reproduce the submission in an empty directory using the recorded packages and GPU precision.

```bash
python predict.py submit --adapter runs/final/adapter --out replay
```

Only the unmodified expression enters the prompt. The model generates one greedy completion with one beam and up to 112 new tokens. The unchanged course parser extracts the answer. An invalid answer retains the course sentinel. There is no inference-time decomposition, arithmetic, answer repair, reranking or voting. The runner checks the 600 IDs, adapter and script hashes and the correspondence of the raw text to the saved CSV.

Keep runs/comparison.csv, runs/by_expression.csv, runs/reward.png, runs/validation_examples.json, the per-stage statistics, the executed notebook and the winning adapter. Preserve the V1 archive for the supplied baseline and V2 for its control results. Report the actual final Kaggle score separately. The notebook embeds the provided datasets. Keep it private. Use the source scripts for the public repository and follow course data sharing rules.

## Acknowledgments

NYU Tandon Deep Learning Project 2, Fall 2026 supplied the rules, dataset, starter baseline and reward.py. This experiment builds on the team's V1 and V2 work. OpenAI ChatGPT (Codex) assisted with error analysis, experiment design, programming and tests. The implementation uses PyTorch, Transformers, Datasets, PEFT, Accelerate and TRL.

- Qwen team, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Hu et al., [LoRA](https://arxiv.org/abs/2106.09685).
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300).
