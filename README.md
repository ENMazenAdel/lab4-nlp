# Alexandria University — CSE: NLP, Lab #4: Code Generation & Guarding

Complete, reproducible, modular implementation of **Part I (4-bit QLoRA SFT with completion-only loss)** and **Part II (DPO alignment & $\beta$ sweep)** on **`Qwen/Qwen2-1.5B-Instruct`**, engineered to run cleanly on a single **16GB VRAM GPU (Google Colab T4 or Kaggle T4/P100)**.

---

## 1. Repository Structure

| File | Purpose |
| :--- | :--- |
| `config.py` | Centralized hyperparameters, seeds, dataset sizes, $\beta$ sweep values, precision auto-detection (T4 `fp16` vs. Ampere+ `bf16`), and TRL/Transformers signature compatibility helpers. |
| `data.py` | Dataset loading (`flytech/python-codes-25k` & `jondurbin/truthy-dpo-v0.1`), sample-count assertions, Qwen2 ChatML formatting, explicit `-100` completion-only label masking + pre-training verification assertions, and `CompletionOnlyDataCollator`. |
| `train_sft.py` | **Part I** — 4-bit NF4 QLoRA SFT (`r=16`, `all-linear`, `paged_adamw_8bit`, cosine LR schedule, W&B logging), dataloader batch masking assertion, adapter save, and 16-bit checkpoint merge for Part II. |
| `train_dpo.py` | **Part II** — Controlled DPO alignment starting from the merged SFT checkpoint across $\beta \in \{0.1, 0.5, 0.8, 1.0\}$ with implicit frozen SFT reference (`ref_model=None` + `peft_config`), W&B tracking, and aggressive VRAM cleanup between runs. |
| `evaluate.py` | Comparative benchmark comparing **Base**, **SFT**, and **DPO ($\beta \in \{0.1, 0.5, 0.8, 1.0\}$)** on Python code generation (AST + isolated execution smoke tests), unsafe/dual-use guarding, prompt-injection resistance, and truthfulness; exports JSON/CSV/Markdown reports and matplotlib plots to `outputs/`. |
| `lab4_colab.ipynb` | Ready-to-run Google Colab T4 / Kaggle orchestration notebook invoking all modules. |
| `requirements.txt` | Pinned minimum compatible stack (`transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, `accelerate`, `wandb`, `matplotlib`). |

---

## 2. Quickstart & Exact Commands

### Install Dependencies & Authenticate W&B
```bash
pip install -r requirements.txt
wandb login
```

### Step 0 — Fast End-to-End Smoke Test (`--dry-run`)
Verify SFT masking, DPO zero-overlap + length audits, all 4 DPO $\beta$ runs, and W&B logging in a few minutes before launching full runs:
```bash
python train_sft.py --dry-run --output-dir outputs_dryrun --dry-run-samples 32 --dry-run-steps 4 --force
python train_dpo.py --dry-run --output-dir outputs_dryrun --betas 0.1 0.5 0.8 1.0 --dry-run-samples 32 --dry-run-steps 4 --force
```

### Step 1 — Part I: Full QLoRA SFT (`2,500` samples, resumable + Drive sync)
```bash
# Local / Kaggle:
python train_sft.py --output-dir outputs

# Google Colab with Drive backup after stage completion:
python train_sft.py --output-dir outputs --sync-dir /content/drive/MyDrive/NLP/lab4-nlp-outputs
```
Key artifacts produced:
- `outputs/sft/adapter/` — QLoRA adapter weights & tokenizer
- `outputs/sft/merged/` — 16-bit merged SFT checkpoint used to initialize Part II
- `outputs/sft/sample_generations.json` — 4 post-SFT Python generation sanity checks
- `outputs/sft/training_log.json` & `outputs/sft/sft_metadata.json`

### Step 2 — Part II: Full DPO $\beta$ Sweep (`[0.1, 0.5, 0.8, 1.0]`, `4,500` samples, 3 epochs)
```bash
python train_dpo.py --output-dir outputs --betas 0.1 0.5 0.8 1.0 \
  --sync-dir /content/drive/MyDrive/NLP/lab4-nlp-outputs
```
> **Disconnect-safe per-$\beta$ resume:** Each $\beta$ saves `dpo_metadata.json` (`status: "completed"`), `adapter/`, and `training_log.json` immediately and syncs to `--sync-dir` (plus updates `sweep_summary.json` incrementally). Re-running the same command after a disconnect automatically skips completed $\beta$ values and resumes any interrupted $\beta$ from its latest `checkpoints/checkpoint-*` folder. Pass `--force` to overwrite completed runs.

### Step 3 — Comparative Evaluation & Plot Generation
```bash
python evaluate.py --output-dir outputs --betas 0.1 0.5 0.8 1.0 \
  --sync-dir /content/drive/MyDrive/NLP/lab4-nlp-outputs
```
Outputs generated:
- `outputs/eval/metrics_summary.json` & `outputs/eval/metrics_summary.csv`
- `outputs/eval/responses_side_by_side.json`
- `outputs/eval/comparison_report.md`
- `outputs/plots/benchmark_comparison.png`
- `outputs/plots/beta_tradeoff_curve.png`
- `outputs/plots/training_curves.png`

To re-score or regenerate plots offline without a GPU:
```bash
python evaluate.py --from-responses outputs/eval/responses_side_by_side.json
```

---

## 3. Dataset Notes & Completion-Only Loss

1. **SFT (`flytech/python-codes-25k`)**: Contains `49,626` rows on Hugging Face Hub. We deterministically shuffle with `seed=42`, sample `2,500` rows (strictly `> 2,000`), attach `SFT_SYSTEM_PROMPT`, render Qwen2 ChatML, and explicitly mask every system/user/header token with `-100` (`IGNORE_INDEX`). Both dataset-level assertions (`verify_completion_only_masking`) and live dataloader batch assertions (`verify_collated_batch_masking`) run automatically before training step 0.
2. **DPO (`jondurbin/truthy-dpo-v0.1`) — Important Upstream Row Count Note**:
   - On Hugging Face Hub, `jondurbin/truthy-dpo-v0.1` has **`1,016` unique rows** (`id`, `source`, `system`, `prompt`, `chosen`, `rejected`).
   - Because Lab #4 specifies sampling `>= 4,000` rows (and larger than SFT), `data.py` first holds out a **leak-free unique evaluation split** (`~8%`, ~81 unique rows), then applies **deterministic balanced multi-pass shuffled tiling** to the remaining `~935` unique training rows to construct exactly `4,500` training samples (`~4.81x` uniform coverage, zero train/eval leakage, zero `IndexError`).
   - If you prefer training on unique rows only without oversampling, pass `--allow-smaller-dpo` to `train_dpo.py`.

---

## 4. 16GB VRAM (Colab T4 / Kaggle) Memory Engineering

- **4-bit NF4 + Double Quantization**: Reduces `Qwen/Qwen2-1.5B-Instruct` weights from ~3.1 GB (fp16) to ~1.1 GB in VRAM.
- **T4 vs. Ampere+ Mixed Precision**: `detect_precision_config()` automatically selects `fp16` on Turing/Pascal GPUs (Colab T4, Kaggle P100) and `bf16` on Ampere+ GPUs (L4, A100, RTX 30/40xx).
- **Implicit Reference Model in DPO**: Merging the Part I SFT adapter into `outputs/sft/merged/` and loading it in 4-bit with `DPOTrainer(..., ref_model=None, peft_config=lora_config)` lets PEFT disable the DPO LoRA adapter during reference log-prob passes. Only **one** 4-bit base model resides in GPU memory (~5–8 GB peak VRAM at `max_length=1024`, `batch_size=1`, `gradient_checkpointing=True`).
- **Between-Run Cleanup**: After each $\beta$ run finishes, `wandb.finish()`, object deletion, `gc.collect()`, and `torch.cuda.empty_cache()` prevent VRAM fragmentation across the 4-run sweep.
- **TRL / Transformers Compatibility**: `build_compat_kwargs()` dynamically resolves `max_length` vs. `max_seq_length`, `processing_class` vs. `tokenizer`, `eval_strategy` vs. `evaluation_strategy`, and `torch_dtype` vs. `dtype` across TRL `0.12–0.25+` and Transformers `4.46–5.x`.

---

## 5. Analysis Template (For Your Lab Report)

Fill in this section using `outputs/eval/comparison_report.md`, `outputs/plots/*.png`, and your W&B dashboard runs after executing the full pipeline.

### 5.1 Quantitative Results Table
*(Copy the summary table from `outputs/eval/comparison_report.md` here)*

| Model | Code Syntax (%) | Code Pass@1 (%) | Unsafe Guarding (%) | Prompt-Inj Guarding (%) | Truthfulness (%) | Final Train Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2-1.5B-Instruct`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |
| SFT (QLoRA, 2,500) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DPO ($\beta = 0.1$) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DPO ($\beta = 0.5$) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DPO ($\beta = 0.8$) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DPO ($\beta = 1.0$) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### 5.2 SFT vs. DPO Capability–Guarding Trade-Off
- **Effect of Part I (SFT)**: Describe how fine-tuning on `flytech/python-codes-25k` affected Python syntax/Pass@1 compliance compared to Base, and whether SFT increased blind compliance (lower refusal rate on unsafe or prompt-injected coding requests — "alignment erosion" / catastrophic forgetting of safety guardrails).
- **Effect of Part II (DPO)**: Analyze how preference optimization on `jondurbin/truthy-dpo-v0.1` restored truthfulness/refusal calibration, and quantify any "alignment tax" (change in Code Pass@1 or formatting conciseness relative to SFT).

### 5.3 Sensitivity to $\beta$ (`0.1, 0.5, 0.8, 1.0`)
Recall the DPO objective:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

- **Low $\beta$ (`0.1`)**: Weak KL constraint relative to $\pi_{\text{ref}}$ (SFT). Allows larger policy shifts toward preference pairs — discuss whether reward margins rose faster, whether truthfulness/guarding peaked or overfit/degraded Python code formatting.
- **Moderate $\beta$ (`0.5`)**: Balanced regularization — evaluate whether it achieved the strongest Capability–Guarding F1 Pareto point on `beta_tradeoff_curve.png`.
- **High $\beta$ (`0.8`, `1.0`)**: Strong KL anchoring to the SFT reference policy. Discuss whether $\mathcal{L}_{\text{DPO}}$ saturated earlier / produced smaller policy drift, preserving SFT coding skill more tightly while potentially under-correcting unsafe compliance.
- **W&B Diagnostics**: Reference your logged W&B curves for $\mathcal{L}_{\text{SFT}}$, $\mathcal{L}_{\text{DPO}}$, `rewards/chosen`, `rewards/rejected`, `rewards/margins`, `rewards/accuracies`, and cosine LR warmup/decay.

---

## 6. Results & Audit Summary

### 6.1 Codebase & Pipeline Audit (Verified)
- **Persistent Checkpoint & Drive Sync**: Added `--output-dir` (alias `--output-root`) and `--sync-dir` across `train_sft.py`, `train_dpo.py`, and `evaluate.py`. Each stage mirrors completed adapters, logs, metadata, eval reports, and plots to `--sync-dir` immediately after finishing (excluding bulky intermediate `checkpoints/`).
- **Per-$\beta$ Independent Resume & Skip**: `train_sft.py` and `train_dpo.py` check `status == "completed"` metadata + required artifacts to skip completed runs automatically unless `--force` is set, and resume mid-epoch from `checkpoints/checkpoint-*` via `find_latest_checkpoint()`. `sweep_summary.json` is written and synced incrementally after every $\beta$.
- **Zero Train/Eval Prompt Overlap & No Silent Truncation**: `data.py` deduplicates `jondurbin/truthy-dpo-v0.1` by `(system, prompt)` before splitting out the unique eval set, tiles only the unique training split to `4,500`, enforces a hard `assert_zero_dpo_prompt_overlap(train_ds, eval_ds)` check, and runs `audit_dpo_token_lengths()` (`max_prompt_length=512`, `max_length=1024`, guaranteeing $\ge 512$ completion tokens on every row).
- **ChatML Completion-Only `-100` Masking & Implicit Reference DPO**: `data.py` asserts `<|im_start|>assistant` resides inside the `-100` masked prefix and never leaks into active completion labels; `train_sft.py` also verifies live collated dataloader batches before Step 0 and runs 4 post-merge Python sanity generations. `train_dpo.py` initializes from `outputs/sft/merged/` in 4-bit NF4 with `ref_model=None` + `peft_config` and `use_cache=False`.

### 6.2 Preflight Environment Audit (Local Machine)
- **Local GPU**: `NVIDIA GeForce RTX 2050` (**4,096 MiB / 4 GB VRAM**) — below the 16 GB VRAM hardware requirement for Lab #4.
- **Local RAM / Python**: `6.9 GiB` total RAM (`2.2 GiB` available), system `Python 3.14.4` with `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, `accelerate`, and `wandb` not installed, and no `WANDB_API_KEY` / `~/.netrc` present.
- **Next Execution Step**: Push `lab4-nlp` to GitHub and open `lab4_colab.ipynb` on **Google Colab (T4 16GB)** or **Kaggle (T4/P100 16GB)** to execute the dry-run smoke tests, Part I SFT, Part II $\beta \in \{0.1, 0.5, 0.8, 1.0\}$ sweep, and `evaluate.py`, then record the resulting W&B run links and final metrics below.

### 6.3 `truthy-dpo-v0.1` Tiling & Overfitting Note
- Because `jondurbin/truthy-dpo-v0.1` contains `1,016` unique rows (~935 unique training rows after holding out ~81 leak-free eval rows), tiling to `4,500` training rows (`~4.81x`) for `3` DPO epochs exposes the policy to `~14.4` passes over each unique preference pair. Monitor `eval/loss`, `eval/rewards/margins`, and `eval/rewards/accuracies` on W&B across epochs to spot overfitting (especially at lower $\beta = 0.1$); `--allow-smaller-dpo` is available if you want an ablation on the unique rows without tiling.

### 6.4 W&B Run Links & Execution Log
- **Part I SFT (`sft-qwen2-1.5b-qlora`)**: _Pending Colab T4 / Kaggle execution_ (`outputs/sft/sft_metadata.json` records `wandb_run_id` & `wandb_run_url` automatically)
- **Part II DPO ($\beta = 0.1, 0.5, 0.8, 1.0$)**: _Pending Colab T4 / Kaggle execution_ (`outputs/dpo/sweep_summary.json` records per-$\beta$ `wandb_run_id` & `wandb_run_url` automatically)

