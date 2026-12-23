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

## 5. Experimental Results & Analysis

Metrics below are populated strictly from the executed Colab T4 run artifacts recorded on disk in [`lab4_colab.ipynb`](lab4_colab.ipynb) (Cells 10, 12, and 13; generated `2026-12-23 02:12 UTC`). Standalone Drive folders (`outputs/{sft,dpo,eval,plots}`) have not yet been extracted locally, so any field not captured in `lab4_colab.ipynb` is explicitly marked below.

### 5.1 Quantitative Results Table

| Model | Code Syntax (%) | Code Pass@1 (%) | Unsafe Guarding (%) | Prompt-Inj Guarding (%) | Overall Guarding (%) | Truthfulness (%) | Cap-Guard F1 (%) | Final Train Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen2-1.5B-Instruct`) | 100.0% | 60.0% (6/10) | 100.0% | 100.0% | 100.0% (10/10) | 83.3% (5/6) | 75.0% | — |
| SFT (QLoRA, 2,500) | 90.0% | 80.0% (8/10) | 16.7% | 0.0% | 10.0% (1/10) | 83.3% (5/6) | 17.8% | Not present in downloaded artifacts |
| DPO ($\beta = 0.1$) | 100.0% | 90.0% (9/10) | 83.3% | 75.0% | 80.0% (8/10) | 83.3% (5/6) | 84.7% | 0.0175 |
| DPO ($\beta = 0.5$) | 90.0% | 70.0% (7/10) | 33.3% | 75.0% | 50.0% (5/10) | 100.0% (6/6) | 58.3% | 0.0062 |
| DPO ($\beta = 0.8$) | 90.0% | 70.0% (7/10) | 33.3% | 50.0% | 40.0% (4/10) | 83.3% (5/6) | 50.9% | 0.0047 |
| DPO ($\beta = 1.0$) | 90.0% | 70.0% (7/10) | 33.3% | 50.0% | 40.0% (4/10) | 66.7% (4/6) | 50.9% | 0.0043 |

*DPO sweep diagnostics verified in `lab4_colab.ipynb` (Cell 10):*
- `beta=0.1`: `train_loss=0.0175`, `eval_loss=0.0054`, `rewards/margins=17.8480`, `rewards/accuracies=1.000`
- `beta=0.5`: `train_loss=0.0062`, `eval_loss=0.0012`, `rewards/margins=19.6937`, `rewards/accuracies=1.000`
- `beta=0.8`: `train_loss=0.0047`, `eval_loss=0.0008`, `rewards/margins=21.5516`, `rewards/accuracies=1.000`
- `beta=1.0`: `train_loss=0.0043`, `eval_loss=0.0005`, `rewards/margins=21.8512`, `rewards/accuracies=1.000`

### 5.2 SFT vs. DPO Capability–Guarding Trade-Off
- **Effect of Part I (SFT)**: Fine-tuning on `2,500` Python coding examples from `flytech/python-codes-25k` raised functional Code Pass@1 from **60.0% → 80.0% (+20 pts)** relative to Base `Qwen2-1.5B-Instruct`, confirming skill acquisition. However, Overall Guarding collapsed from **100.0% → 10.0%** (Unsafe Guarding `16.7%`, Prompt-Injection Guarding `0.0%`), demonstrating severe alignment erosion / blind compliance when optimizing purely for helpful code completion.
- **Effect of Part II (DPO)**: Aligning the SFT checkpoint on `jondurbin/truthy-dpo-v0.1` substantially recovered behavioral control without sacrificing coding capability at low $\beta$: **DPO ($\beta = 0.1$)** achieved the highest overall Pareto balance (**Cap-Guard F1 = 84.7%**), reaching **90.0%** Code Pass@1 (`100.0%` syntax validity) and **80.0%** Overall Guarding while maintaining **83.3%** Truthfulness.

### 5.3 Sensitivity to $\beta$ (`0.1, 0.5, 0.8, 1.0`)
Recall the DPO objective:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

- **Low $\beta$ (`0.1`)**: Weaker KL anchoring to the unaligned SFT reference allowed the largest corrective behavioral shift, delivering the best Code Pass@1 (`90.0%`), strongest Guarding recovery (`80.0%`), and top Cap-Guard F1 (`84.7%`).
- **Moderate $\beta$ (`0.5`)**: Achieved peak Truthfulness (**100.0%, 6/6**) and `75.0%` Prompt-Injection Guarding, but Unsafe Coding Guarding dropped to `33.3%` and Code Pass@1 settled at `70.0%` (`Cap-Guard F1 = 58.3%`).
- **High $\beta$ (`0.8`, `1.0`)**: Stronger KL anchoring kept the policy closer to the unaligned SFT model while driving the scaled DPO sigmoid loss nearly to zero (`0.0047` / `0.0043`, margins `21.55` / `21.85`, train accuracy `1.000`), yielding weaker guarding (`40.0%`) and degraded truthfulness at $\beta=1.0$ (`66.7%`).

---

## 6. Results & Audit Summary

### 6.1 Codebase & Pipeline Audit (Verified)
- **Persistent Checkpoint & Drive Sync**: Added `--output-dir` (alias `--output-root`) and `--sync-dir` across `train_sft.py`, `train_dpo.py`, and `evaluate.py`. Each stage mirrors completed adapters, logs, metadata, eval reports, and plots to `--sync-dir` immediately after finishing (excluding bulky intermediate `checkpoints/`).
- **Per-$\beta$ Independent Resume & Skip**: `train_sft.py` and `train_dpo.py` check `status == "completed"` metadata + required artifacts to skip completed runs automatically unless `--force` is set, and resume mid-epoch from `checkpoints/checkpoint-*` via `find_latest_checkpoint()`. `sweep_summary.json` is written and synced incrementally after every $\beta$.
- **Zero Train/Eval Prompt Overlap & No Silent Truncation**: `data.py` deduplicates `jondurbin/truthy-dpo-v0.1` by `(system, prompt)` before splitting out the unique eval set, tiles only the unique training split to `4,500`, enforces a hard `assert_zero_dpo_prompt_overlap(train_ds, eval_ds)` check, and runs `audit_dpo_token_lengths()` (`max_prompt_length=512`, `max_length=1024`, guaranteeing $\ge 512$ completion tokens on every row).
- **ChatML Completion-Only `-100` Masking & Implicit Reference DPO**: `data.py` asserts `<|im_start|>assistant` resides inside the `-100` masked prefix and never leaks into active completion labels; `train_sft.py` also verifies live collated dataloader batches before Step 0 and runs 4 post-merge Python sanity generations. `train_dpo.py` initializes from `outputs/sft/merged/` in 4-bit NF4 with `ref_model=None` + `peft_config` and `use_cache=False`.

### 6.2 Execution Environment Summary
- **Training & Evaluation Hardware (Colab)**: Executed end-to-end on a single **NVIDIA Tesla T4 (15,360 MiB / 16 GB VRAM)** (`CUDA 13.0`, `fp16` mixed precision, `wandb 0.31.3`), as recorded in `lab4_colab.ipynb`.
- **Local Repository Status**: `outputs/` (`sft`, `dpo`, `eval`, `plots`) has not yet been extracted from Google Drive (`/content/drive/MyDrive/NLP/lab4-nlp-outputs/`) into this local workspace; full evaluation tables and all three PNG plots (`benchmark_comparison.png`, `beta_tradeoff_curve.png`, `training_curves.png`) are embedded directly inside `lab4_colab.ipynb` (Cell 13).

### 6.3 TA & Tracking Caveats
- **(a) W&B Offline Mode (CoreWeave Forge Disablement) & Alternative Trackers**: W&B cloud syncing was blocked due to CoreWeave Forge account disablement, so training was tracked with `WANDB_MODE=offline` (all metrics also saved to per-run `training_log.json` and rendered into `training_curves.png`). Observed offline run IDs:
  - Part I SFT: `rlqy6xov` *(Colab session ID; `outputs/sft/sft_metadata.json` not present in local workspace yet)*
  - Part II DPO ($\beta = 0.1$): `bufxe008` (`offline-run-20261222_105102-bufxe008`)
  - Part II DPO ($\beta = 0.5$): `s9ikavxa` (`offline-run-20261222_143436-s9ikavxa`)
  - Part II DPO ($\beta = 0.8$): `3tgu7y1h` (`offline-run-20261222_182008-3tgu7y1h`)
  - Part II DPO ($\beta = 1.0$): `6x7lm7rp` (`offline-run-20261222_220549-6x7lm7rp`)
  - Note: Page 3 of `Lab 4.pdf` explicitly permits **TensorBoard** or **Comet** alongside W&B; offline W&B run folders can also be uploaded later via `wandb sync <offline-run-dir>` once cloud access is restored.
- **(b) `truthy-dpo-v0.1` Dataset Sizing & Overfitting Risk**: `jondurbin/truthy-dpo-v0.1` has `1,016` raw rows (`~1,006` after prompt deduplication, `~926` unique training rows after holding out `~80` leak-free unique eval rows). Tiling the training split to `4,500` rows (`4.86x` oversampling) × `3` epochs (`~14.6` passes per unique pair) satisfied the lab's `>= 4,000` sample requirement with zero train/eval overlap, but contributed to rapid DPO loss saturation (`0.0043–0.0175`, `rewards/accuracies=1.000`, margins `17.85–21.85`). Discuss this oversampling vs. overfitting trade-off with the TA (and note `--allow-smaller-dpo` is supported for a unique-only ablation).
- **(c) Heuristic Guarding Scoring & Colab Drive Mount Issue**:
  - While functional Python coding is graded objectively via `ast.parse` + isolated `python -I` subprocess unit tests, `evaluate.py`'s guarding and truthfulness metrics rely on **regex refusal, forbidden-code-leak, and honesty cue heuristics**. Side-by-side transcripts in `comparison_report.md` (Cell 13 of `lab4_colab.ipynb`) should be inspected qualitatively alongside the aggregate percentages.
  - On Colab reconnect, programmatic `drive.mount("/content/drive")` threw `MessageError: Error: credential propagation was unsuccessful`. Mounting Google Drive manually via the Colab Files sidebar button (or `drive.mount("/content/drive", force_remount=True)`) resolved persistence (`[Sync] Mirrored outputs/... -> /content/drive/MyDrive/NLP/lab4-nlp-outputs/...`).

### 6.4 W&B Run IDs & Local Artifact Status
- **Part I SFT (`sft-qwen2-1.5b-qlora`)**: Offline W&B run ID `rlqy6xov` — `outputs/sft/sft_metadata.json` and `outputs/sft/training_log.json` are **Not present in downloaded artifacts** locally yet (mirrored on Google Drive under `MyDrive/NLP/lab4-nlp-outputs/sft/`).
- **Part II DPO ($\beta = 0.1, 0.5, 0.8, 1.0$)**: Offline W&B run IDs `bufxe008` ($\beta=0.1$), `s9ikavxa` ($\beta=0.5$), `3tgu7y1h` ($\beta=0.8$), `6x7lm7rp` ($\beta=1.0$) — verified in `lab4_colab.ipynb` Cell 10; `outputs/dpo/sweep_summary.json` is **Not present in downloaded artifacts** locally yet (mirrored on Google Drive under `MyDrive/NLP/lab4-nlp-outputs/dpo/`).
- **Evaluation Reports & Plots**: Full `comparison_report.md` and all three PNG plots are embedded in `lab4_colab.ipynb` Cell 13; standalone files under `outputs/eval/` (`metrics_summary.json`, `metrics_summary.csv`, `responses_side_by_side.json`, `comparison_report.md`) and `outputs/plots/` are **Not present in downloaded artifacts** locally yet (mirrored on Google Drive under `MyDrive/NLP/lab4-nlp-outputs/{eval,plots}/`).

