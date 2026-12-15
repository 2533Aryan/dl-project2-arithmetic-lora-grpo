# Project 2 · Short working before the final answer

## Run and reproduce

This notebook trains new LoRA weights on Qwen/Qwen2.5-0.5B-Instruct. It does not load an earlier adapter. Keep the private notebook and the four competition CSVs out of the public repository. The exported scripts and the reproducible run folder contain the training settings, logs, saved weights, validation results, and final inference code.

For Colab, start a GPU runtime and run the notebook top to bottom. For a local CUDA run, put the original four CSVs in the same directory as these scripts. Use a compatible CUDA-enabled PyTorch installation and run the following commands.

```bash
python -m pip install -r requirements.txt matplotlib
python workflow.py all
```

The default pipeline runs check, quick, prepare, frozen, sft, uniform, focused, review and final. Individual stages can also be run with `python workflow.py <stage>`. The default seed is 42. Other defaults are four epochs, an SFT batch size of eight and 120 GRPO updates per full comparison. See runs/settings.json, runs/commands.txt and runs/packages.txt for the actual configuration and versions. Use a fresh directory for a changed configuration. A completed stage can be reused within the same run.

To reproduce the chosen submission from the exported adapter, place test.csv and sample_submission.csv beside predict.py and reward.py. Use the same PyTorch, GPU precision and package versions where possible. Write to a new directory.

```bash
python predict.py submit --adapter runs/final/adapter --out replay
```

## Training

- Use only the 1,800 supplied training rows. The dataset checksums and original parser are checked before training. The historical comparison numbers in references.json came from the earlier Colab archive. They appear in the comparison table and set a validation threshold. They are never supplied as training inputs or used to alter individual predictions.
- In prepare.py the permitted frozen Qwen model proposes working on the original multi-operation training questions. A training-only response prefix copies existing symbols for the first operation. The user question stays intact. This script never computes an arithmetic answer. It checks for a consistent two-line response whose second result matches the supplied training answer. The full run tries a greedy training continuation and up to two sampled training retries for rows that still lack usable working.
- One SFT record is used per selected original training question. For a single operation, train on the original expression and answer with the required final line. For multi-operation questions, train on formatting, copies of the original input symbols and the supplied answer. Mask both appearances of the model-proposed intermediate numeral with -100. For rejected working, the target stops at the copied opening prefix with no end token. There are no new questions, additional computed labels, external teachers or symbolic solvers. The generated work can still contain an incorrect intermediate result. Only the final label and text consistency were checked.
- The frozen base revision is 7ae557604adf67be50417f59c2c2f167def9a775. The adapter uses rank 4 and alpha 8 on the query, key, value and output matrices, plus rank 3 and alpha 6 on the down projection. It trains 955,392 parameters across 24 layers. Every trainable tensor must be a LoRA tensor. The optimizer for SFT is AdamW with gradient norm clipping at 1.0. On an FP16 GPU the initial loss scale is 512 for the SFT and GRPO stages.
- The short comparison uses one SFT epoch on the first 25 original rows of each expression form, with batch size 6 and learning rate 0.0002. Its training continuations use one pass. It then uses three GRPO updates on uniformly sampled original train rows. This is a separate run from a fresh copy of the same frozen base. The full SFT uses learning rate 0.0001 and keeps the earliest highest-accuracy epoch. Training stops after two consecutive non-improving epochs.
- Both full GRPO runs reload the same full SFT adapter. Uniform samples from the original training set. Focused uses additional copies of questions missed in a greedy training-only pass, targeting half the sampled rows while limiting any missed row to six copies. Original labels are unchanged. The two GRPO runs use the same seed, training budget, temperature 1.05, group size 4, two groups per optimizer step, KL coefficient 0.002, initial learning rate 0.000005, cosine decay and the course reward. Only sampling weights change. Compare the runs at matching steps for a controlled experiment.
- GRPO compares sampled rewards within each question. The reference is the frozen base with its adapter disabled. The reward is 1 for an exact match, 0.1 for valid but incorrect and zero for an invalid output. The reward figure also shows the proportion of groups with no reward variation.

## Selection and reporting

The same prompt and parser apply to all V2 evaluations. Score all 300 validation questions. Choose one GRPO checkpoint using overall validation exact match. In a tie prefer full uniform, then full focused, then the short comparison. Within a full run prefer the earlier step. The default full snapshots are at 15, 60 and 120 updates. Report the change relative to the corresponding SFT warm start. These are model-selection estimates. The hidden leaderboard score remains unknown until submission.

By default the runner skips test generation if the best eligible validation checkpoint scores 197/300 or lower. This is a project choice to preserve an existing submission. The CLI option --force-export overrides the threshold. A successful new pass uses one fixed full-expression prompt, one beam, one greedy completion and at most 80 new tokens. No arithmetic is performed by the inference script. The supplied parser extracts each answer without editing. Invalid outputs retain the course sentinel. The runner verifies the template IDs and all saved raw generations, then writes runs/final/submission.csv. Nothing is uploaded automatically.

Keep the original V1 archive for the supplied course baseline. For V2 preserve the executed notebook privately, runs/reward.png, runs/comparison.csv, runs/by_expression.csv, runs/validation_examples.json and the selected adapter, scripts and CSV. Review any training or evaluation traces before making materials public. Document coding assistance in the report.

## Credits

- NYU Deep Learning Project 2, Fall 2026. Course dataset, rules, baseline and original reward.py.
- The team’s V1 work provided the LoRA configuration, earlier validation measurements and Colab setup.
- OpenAI ChatGPT (Codex) assisted with error analysis, notebook development and testing.
- Qwen team, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Hu et al., [LoRA](https://arxiv.org/abs/2106.09685). Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300). The code uses Hugging Face Transformers, PEFT, Accelerate, Datasets and TRL.
