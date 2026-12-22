"""
Part I: Supervised Fine-Tuning (SFT) of Qwen/Qwen2-1.5B-Instruct with 4-bit NF4 QLoRA
on `flytech/python-codes-25k` using mandatory completion-only loss masking (-100)
and Weights & Biases (W&B) experiment tracking.

Usage:
    # Full Lab #4 specification (2,500 samples, 1 epoch, W&B enabled)
    python train_sft.py

    # Fast smoke test (32 samples, few steps)
    python train_sft.py --dry-run

    # Custom sample count / seed / W&B project
    python train_sft.py --num-samples 3000 --seed 42 --wandb-project my-lab4-project
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config import (
    Lab4Config,
    SFT_SYSTEM_PROMPT,
    build_bnb_config,
    build_compat_kwargs,
    build_lora_config,
    detect_precision_config,
    filter_kwargs_for_callable,
    find_latest_checkpoint,
    get_torch_compute_dtype,
    is_stage_completed,
    set_global_seed,
    sync_artifact_path,
)
from data import (
    CompletionOnlyDataCollator,
    load_qwen_tokenizer,
    load_sft_datasets,
    render_qwen_chat_prompt,
    verify_collated_batch_masking,
    verify_completion_only_masking,
)


SAMPLE_CODE_PROMPTS = [
    "Write a Python function `is_prime(n)` that returns True if integer n is prime and False otherwise.",
    "Write a Python function `reverse_words(sentence)` that reverses the order of words in a string.",
    "Write a Python function `merge_sorted(a, b)` that merges two sorted lists of integers into one sorted list.",
    "Write a Python function `count_vowels(text)` that counts the number of vowels in `text` (case-insensitive).",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lab #4 Part I — QLoRA SFT on flytech/python-codes-25k (completion-only loss)"
    )
    parser.add_argument("--base-model", type=str, default=None, help="Override base model ID.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of SFT samples (> 2000 for full run; default: 2500).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of SFT epochs (default: 1).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 2e-4).")
    parser.add_argument("--max-length", type=int, default=None, help="Max sequence length (default: 1024).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_dir",
        type=str,
        default=None,
        help="Root output directory (default: outputs).",
    )
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional persistent sync directory (e.g., Google Drive path) mirrored after SFT completes.",
    )
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name.")
    parser.add_argument("--wandb-entity", type=str, default=None, help="W&B entity/team.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="W&B run name.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging (not recommended for submission).")
    parser.add_argument("--skip-merge", action="store_true", help="Save LoRA adapter only without merging into 16-bit checkpoint.")
    parser.add_argument("--skip-sample-gen", action="store_true", help="Skip post-SFT 4-prompt Python generation check.")
    parser.add_argument("--force", action="store_true", help="Re-run SFT even if completed artifacts already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Quick smoke-test mode with tiny subset and max_steps.")
    parser.add_argument("--dry-run-samples", type=int, default=32, help="Sample count when --dry-run is set.")
    parser.add_argument("--dry-run-steps", type=int, default=4, help="Max optimizer steps when --dry-run is set.")
    return parser.parse_args()


def _init_wandb(cfg: Lab4Config, dry_run: bool) -> Dict[str, Optional[str]]:
    if not cfg.wandb.enabled:
        os.environ["WANDB_DISABLED"] = "true"
        return {"id": None, "url": None}

    import wandb

    run_name = cfg.wandb.sft_run_name + ("-dryrun" if dry_run else "")
    tags = list(cfg.wandb.tags) + ["part1-sft", "qlora-nf4", "completion-only"]
    if dry_run:
        tags.append("dry-run")

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=run_name,
        group="part1-sft",
        tags=tags,
        config={
            "stage": "sft",
            "base_model": cfg.base_model_id,
            "seed": cfg.seed,
            "dry_run": dry_run,
            "sft": cfg.sft.__dict__,
            "lora": cfg.lora.__dict__,
            "quant": cfg.quant.__dict__,
        },
        reinit=True,
    )
    return {
        "id": run.id if run is not None else None,
        "url": getattr(run, "url", None) if run is not None else None,
    }


def verify_sft_sample_generations(
    model_dir: Path,
    tokenizer: Any,
    output_path: Path,
    max_new_tokens: int = 192,
) -> Any:
    """Generate and save 4 sample Python solutions from the merged SFT checkpoint as a sanity check."""
    import torch
    from transformers import AutoModelForCausalLM

    compute_dtype = get_torch_compute_dtype()
    model_kwargs = build_compat_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {
            "device_map": "auto" if torch.cuda.is_available() else "cpu",
            "low_cpu_mem_usage": True,
            "dtype": compute_dtype,
        },
        aliases={"dtype": ("torch_dtype", "dtype")},
    )
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **model_kwargs)
    model.eval()
    device = next(model.parameters()).device

    samples = []
    print("\n" + "=" * 72)
    print(f"[Part I Sanity Check] Running {len(SAMPLE_CODE_PROMPTS)} Python generations on {model_dir}")
    print("=" * 72)
    with torch.inference_mode():
        for i, prompt in enumerate(SAMPLE_CODE_PROMPTS, start=1):
            chat = render_qwen_chat_prompt(SFT_SYSTEM_PROMPT, prompt, tokenizer=tokenizer)
            inputs = tokenizer(chat, return_tensors="pt").to(device)
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            samples.append({"prompt": prompt, "response": gen})
            print(f"\n--- Sample {i}: {prompt} ---\n{gen[:400]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return samples


def merge_sft_adapter(
    base_model_id: str,
    adapter_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
) -> Path:
    """
    Reload base Qwen2-1.5B-Instruct in 16-bit precision, merge the trained SFT LoRA
    adapter via `merge_and_unload()`, and save a clean loadable checkpoint for Part II (DPO).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    compute_dtype = get_torch_compute_dtype()
    print(f"[Merge] Loading base model {base_model_id} in {compute_dtype} to merge SFT adapter...")

    load_kwargs: Dict[str, Any] = {
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "low_cpu_mem_usage": True,
    }
    # Transformers 4.x uses `torch_dtype`; 5.x accepts `dtype` (or `torch_dtype`)
    model_kwargs = build_compat_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {**load_kwargs, "dtype": compute_dtype},
        aliases={"dtype": ("torch_dtype", "dtype")},
    )
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    del merged_model, peft_model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Merge] Saved merged SFT model to: {merged_dir}")
    return merged_dir


def run_sft(
    cfg: Lab4Config,
    dry_run: bool = False,
    dry_run_samples: int = 32,
    dry_run_steps: int = 4,
    skip_merge: bool = False,
    skip_sample_gen: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute Part I QLoRA SFT training end-to-end with resume & persistent sync."""
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    cfg.validate(dry_run=dry_run)
    set_global_seed(cfg.seed)

    meta_path = cfg.sft_dir / "sft_metadata.json"
    required = [cfg.sft_adapter_dir / "adapter_config.json"]
    if not skip_merge:
        required.append(cfg.sft_merged_dir / "config.json")

    if not force and is_stage_completed(meta_path, required_paths=required, dry_run=dry_run):
        print(f"[Part I — SFT] Completed SFT checkpoint already exists at {cfg.sft_dir}; skipping (use --force to retrain).")
        sync_artifact_path(cfg.sft_dir, cfg.output_dir, cfg.sync_dir)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    cfg.sft_dir.mkdir(parents=True, exist_ok=True)
    cfg.sft_adapter_dir.mkdir(parents=True, exist_ok=True)

    dtype_name, use_bf16, use_fp16 = detect_precision_config()
    print(
        f"[Part I — SFT] Base: {cfg.base_model_id} | Precision: {dtype_name} "
        f"(bf16={use_bf16}, fp16={use_fp16}) | Dry-run: {dry_run}"
    )

    # 1. Tokenizer & Completion-Only Masked Datasets
    tokenizer = load_qwen_tokenizer(cfg.base_model_id)
    train_ds, eval_ds = load_sft_datasets(
        cfg=cfg,
        tokenizer=tokenizer,
        dry_run=dry_run,
        dry_run_samples=dry_run_samples,
    )

    # 2. Mandatory Pre-Training Completion-Only Masking Unit Assertions & Sample Printout
    masking_stats = verify_completion_only_masking(
        dataset=train_ds,
        tokenizer=tokenizer,
        max_length=cfg.sft.max_length,
        num_samples_to_print=2,
        verbose=True,
    )

    # 3. Load 4-bit NF4 Quantized Base Model & Prepare for QLoRA
    bnb_config = build_bnb_config(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_id,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=False,
    )
    model.config.use_cache = False

    prep_kwargs = filter_kwargs_for_callable(
        prepare_model_for_kbit_training,
        {
            "use_gradient_checkpointing": cfg.sft.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
        },
    )
    model = prepare_model_for_kbit_training(model, **prep_kwargs)

    lora_config = build_lora_config(cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Initialize W&B Run
    wandb_info = _init_wandb(cfg, dry_run=dry_run)

    # 5. Build SFTConfig (version-safe across TRL 0.12–0.25+ and Transformers 4.46–5.x)
    raw_sft_args: Dict[str, Any] = {
        "output_dir": str(cfg.sft_dir / "checkpoints"),
        "per_device_train_batch_size": cfg.sft.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.sft.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.sft.gradient_accumulation_steps,
        "num_train_epochs": 1 if dry_run else cfg.sft.num_train_epochs,
        "max_steps": dry_run_steps if dry_run else -1,
        "learning_rate": cfg.sft.learning_rate,
        "optim": cfg.sft.optim,
        "lr_scheduler_type": cfg.sft.lr_scheduler_type,
        "warmup_ratio": cfg.sft.warmup_ratio,
        "weight_decay": cfg.sft.weight_decay,
        "max_grad_norm": cfg.sft.max_grad_norm,
        "max_length": cfg.sft.max_length,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": cfg.sft.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1 if dry_run else cfg.sft.logging_steps,
        "eval_strategy": "steps" if not dry_run else "no",
        "eval_steps": cfg.sft.eval_steps,
        "save_strategy": "steps" if not dry_run else "no",
        "save_steps": cfg.sft.save_steps,
        "save_total_limit": cfg.sft.save_total_limit,
        "report_to": ["wandb"] if cfg.wandb.enabled else ["none"],
        "run_name": cfg.wandb.sft_run_name + ("-dryrun" if dry_run else ""),
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "remove_unused_columns": False,
        "packing": False,
        # Dataset is already explicitly tokenized with -100 completion-only labels
        "completion_only_loss": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "logging_first_step": True,
    }
    sft_config_kwargs = build_compat_kwargs(
        SFTConfig.__init__,
        raw_sft_args,
        aliases={
            "max_length": ("max_length", "max_seq_length"),
            "eval_strategy": ("eval_strategy", "evaluation_strategy"),
        },
    )
    training_args = SFTConfig(**sft_config_kwargs)

    collator = CompletionOnlyDataCollator(
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=8,
    )

    trainer_kwargs = build_compat_kwargs(
        SFTTrainer.__init__,
        {
            "model": model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "processing_class": tokenizer,
            "data_collator": collator,
        },
        aliases={"processing_class": ("processing_class", "tokenizer")},
    )
    trainer = SFTTrainer(**trainer_kwargs)

    # 6. Double-check an actual collated dataloader batch before Step 0
    sample_batch = next(iter(trainer.get_train_dataloader()))
    verify_collated_batch_masking(sample_batch)
    print("[OK] Verified collated SFT dataloader batch preserves -100 prompt & pad masking.")

    # 7. Train (resuming from intermediate checkpoint if available) & Evaluate
    latest_ckpt = None if (force or dry_run) else find_latest_checkpoint(cfg.sft_dir / "checkpoints")
    if latest_ckpt is not None:
        print(f"[Part I — SFT] Resuming training from intermediate checkpoint: {latest_ckpt}")
    train_result = trainer.train(resume_from_checkpoint=str(latest_ckpt) if latest_ckpt else None)
    eval_metrics = trainer.evaluate() if len(eval_ds) > 0 else {}

    # 8. Save Adapter, Tokenizer, and Training Logs
    trainer.save_model(str(cfg.sft_adapter_dir))
    tokenizer.save_pretrained(str(cfg.sft_adapter_dir))

    log_history_path = cfg.sft_dir / "training_log.json"
    with open(log_history_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    if cfg.wandb.enabled:
        import wandb

        wandb.log(
            {
                "sft/final_train_loss": float(train_result.training_loss),
                **{f"sft/{k}": float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
            }
        )
        wandb.finish()

    # Release 4-bit training memory before merging in 16-bit
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_path: Optional[Path] = None
    sample_gens_path: Optional[Path] = None
    if not skip_merge:
        merged_path = merge_sft_adapter(
            base_model_id=cfg.base_model_id,
            adapter_dir=cfg.sft_adapter_dir,
            merged_dir=cfg.sft_merged_dir,
            tokenizer=tokenizer,
        )
        if not skip_sample_gen and not dry_run:
            sample_gens_path = cfg.sft_dir / "sample_generations.json"
            verify_sft_sample_generations(
                model_dir=merged_path,
                tokenizer=tokenizer,
                output_path=sample_gens_path,
            )

    metadata = {
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "part1_sft_qlora",
        "dry_run": dry_run,
        "base_model_id": cfg.base_model_id,
        "dataset_name": cfg.sft.dataset_name,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "seed": cfg.seed,
        "precision": dtype_name,
        "final_train_loss": float(train_result.training_loss),
        "eval_metrics": eval_metrics,
        "masking_stats": masking_stats,
        "adapter_dir": str(cfg.sft_adapter_dir),
        "merged_dir": str(merged_path) if merged_path else None,
        "sample_generations_path": str(sample_gens_path) if sample_gens_path else None,
        "training_log_path": str(log_history_path),
        "wandb_run_id": wandb_info["id"],
        "wandb_run_url": wandb_info["url"],
        "hyperparameters": {
            "lora": cfg.lora.__dict__,
            "sft": cfg.sft.__dict__,
            "quant": cfg.quant.__dict__,
        },
    }
    meta_path = cfg.sft_dir / "sft_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    sync_artifact_path(cfg.sft_dir, cfg.output_dir, cfg.sync_dir)

    print(
        f"[Part I Complete] Train loss: {train_result.training_loss:.4f} | "
        f"Adapter: {cfg.sft_adapter_dir} | Merged: {merged_path}"
    )
    return metadata


def main() -> None:
    args = parse_args()
    cfg = Lab4Config()

    if args.base_model:
        cfg.base_model_id = args.base_model
    if args.num_samples is not None:
        cfg.sft.num_samples = args.num_samples
    if args.epochs is not None:
        cfg.sft.num_train_epochs = args.epochs
    if args.lr is not None:
        cfg.sft.learning_rate = args.lr
    if args.max_length is not None:
        cfg.sft.max_length = args.max_length
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir:
        cfg.output_root = args.output_dir
    if args.sync_dir:
        cfg.sync_root = args.sync_dir
    if args.wandb_project:
        cfg.wandb.project = args.wandb_project
    if args.wandb_entity:
        cfg.wandb.entity = args.wandb_entity
    if args.wandb_run_name:
        cfg.wandb.sft_run_name = args.wandb_run_name
    if args.no_wandb:
        cfg.wandb.enabled = False

    run_sft(
        cfg=cfg,
        dry_run=args.dry_run,
        dry_run_samples=args.dry_run_samples,
        dry_run_steps=args.dry_run_steps,
        skip_merge=args.skip_merge,
        skip_sample_gen=args.skip_sample_gen,
        force=args.force,
    )


if __name__ == "__main__":
    main()
