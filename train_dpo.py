"""
Part II: Experimental Alignment via Direct Preference Optimization (DPO) & Beta Sweep
on `jondurbin/truthy-dpo-v0.1` starting from the Part I SFT model.

Runs controlled separate DPO experiments for beta in [0.1, 0.5, 0.8, 1.0], using
4-bit NF4 QLoRA with `ref_model=None` + `peft_config` (implicit frozen SFT reference
model via adapter toggling) so all runs execute comfortably on a single 16GB T4 GPU.

Usage:
    # Full Lab #4 beta sweep (4,500 samples, 3 epochs, beta in [0.1, 0.5, 0.8, 1.0])
    python train_dpo.py

    # Fast smoke test across all 4 beta values before full execution
    python train_dpo.py --dry-run

    # Run a specific subset of beta values
    python train_dpo.py --betas 0.1 0.5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    Lab4Config,
    build_bnb_config,
    build_compat_kwargs,
    build_lora_config,
    detect_precision_config,
    filter_kwargs_for_callable,
    find_latest_checkpoint,
    format_beta_tag,
    get_torch_compute_dtype,
    is_stage_completed,
    set_global_seed,
    sync_artifact_path,
)
from data import load_dpo_datasets, load_qwen_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lab #4 Part II — DPO Alignment & Beta Sweep on jondurbin/truthy-dpo-v0.1"
    )
    parser.add_argument(
        "--sft-model-path",
        type=str,
        default=None,
        help="Path to merged SFT checkpoint (default: outputs/sft/merged). "
             "If an unmerged LoRA adapter dir is given, it will be merged first.",
    )
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=None,
        help="Beta values to sweep (default: 0.1 0.5 0.8 1.0).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of DPO training samples (>= 4000 and > SFT count; default: 4500).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="DPO training epochs (default: 3).")
    parser.add_argument("--lr", type=float, default=None, help="DPO learning rate (default: 1e-5).")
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
        help="Optional persistent sync directory (e.g., Google Drive path) mirrored after each beta completes.",
    )
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name.")
    parser.add_argument("--wandb-entity", type=str, default=None, help="W&B entity/team.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run beta values even if completed adapter & metadata already exist.",
    )
    parser.add_argument(
        "--allow-smaller-dpo",
        action="store_true",
        help="Use unique rows only without deterministic oversampling to 4,500.",
    )
    parser.add_argument(
        "--merge-dpo",
        action="store_true",
        help="Also merge each DPO adapter into a standalone 16-bit checkpoint (uses ~3GB disk per beta).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Smoke-test all selected beta runs with tiny subset.")
    parser.add_argument("--dry-run-samples", type=int, default=32, help="Sample count when --dry-run is set.")
    parser.add_argument("--dry-run-steps", type=int, default=4, help="Max optimizer steps per beta when --dry-run is set.")
    return parser.parse_args()


def resolve_sft_checkpoint(cfg: Lab4Config, explicit_path: Optional[str]) -> Path:
    """
    Resolve the loadable merged SFT checkpoint directory for Part II.

    If `explicit_path` points to an unmerged PEFT adapter (`adapter_config.json`),
    automatically merges it onto `cfg.base_model_id` into `cfg.sft_merged_dir`.
    """
    candidate = Path(explicit_path) if explicit_path else cfg.sft_merged_dir

    if candidate.exists() and (candidate / "config.json").exists():
        return candidate

    # Check if an unmerged adapter directory was provided or exists at cfg.sft_adapter_dir
    adapter_candidate = candidate if (candidate / "adapter_config.json").exists() else cfg.sft_adapter_dir
    if adapter_candidate.exists() and (adapter_candidate / "adapter_config.json").exists():
        from train_sft import merge_sft_adapter

        print(
            f"[Part II] Found unmerged SFT adapter at {adapter_candidate}; "
            f"merging into {cfg.sft_merged_dir} before DPO..."
        )
        tokenizer = load_qwen_tokenizer(cfg.base_model_id)
        return merge_sft_adapter(
            base_model_id=cfg.base_model_id,
            adapter_dir=adapter_candidate,
            merged_dir=cfg.sft_merged_dir,
            tokenizer=tokenizer,
        )

    raise FileNotFoundError(
        f"SFT checkpoint not found at '{candidate}' (or adapter at '{cfg.sft_adapter_dir}'). "
        f"Run `python train_sft.py` first to generate Part I artifacts."
    )


def _init_dpo_wandb(
    cfg: Lab4Config,
    beta: float,
    dry_run: bool,
    dataset_meta: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    if not cfg.wandb.enabled:
        os.environ["WANDB_DISABLED"] = "true"
        return {"id": None, "url": None}

    import wandb

    run_name = f"dpo-qwen2-1.5b-beta-{beta:g}" + ("-dryrun" if dry_run else "")
    tags = list(cfg.wandb.tags) + ["part2-dpo", "beta-sweep", f"beta-{beta:g}"]
    if dry_run:
        tags.append("dry-run")

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=run_name,
        group=cfg.wandb.dpo_group_name + ("-dryrun" if dry_run else ""),
        tags=tags,
        config={
            "stage": "dpo",
            "beta": beta,
            "base_model": cfg.base_model_id,
            "seed": cfg.seed,
            "dry_run": dry_run,
            "dpo": cfg.dpo.__dict__,
            "lora": cfg.lora.__dict__,
            "quant": cfg.quant.__dict__,
            "dataset_meta": dataset_meta,
        },
        reinit=True,
    )
    return {
        "id": run.id if run is not None else None,
        "url": getattr(run, "url", None) if run is not None else None,
    }


def _extract_last_dpo_metrics(log_history: List[Dict[str, Any]]) -> Dict[str, float]:
    """Pull final DPO reward/margin/accuracy/loss scalars from Trainer log history."""
    tracked_keys = [
        "loss",
        "rewards/chosen",
        "rewards/rejected",
        "rewards/margins",
        "rewards/accuracies",
        "logps/chosen",
        "logps/rejected",
        "eval_loss",
        "eval_rewards/margins",
        "eval_rewards/accuracies",
    ]
    summary: Dict[str, float] = {}
    for entry in log_history:
        for k in tracked_keys:
            if k in entry and isinstance(entry[k], (int, float)):
                summary[k] = float(entry[k])
    return summary


def train_single_beta(
    cfg: Lab4Config,
    beta: float,
    sft_model_dir: Path,
    tokenizer: Any,
    train_ds: Any,
    eval_ds: Any,
    dataset_meta: Dict[str, Any],
    dry_run: bool = False,
    dry_run_steps: int = 4,
    merge_dpo: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one controlled DPO alignment experiment for a single beta with resume & persistent sync."""
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig, DPOTrainer

    set_global_seed(cfg.seed)
    dtype_name, use_bf16, use_fp16 = detect_precision_config()

    beta_dir = cfg.dpo_beta_dir(beta)
    adapter_dir = cfg.dpo_beta_adapter_dir(beta)
    meta_path = beta_dir / "dpo_metadata.json"

    # Per-beta skip/resume logic so completed betas are never lost or redundantly recomputed
    required = [adapter_dir / "adapter_config.json"]
    if merge_dpo:
        required.append(beta_dir / "merged" / "config.json")
    if not force and is_stage_completed(meta_path, required_paths=required, dry_run=dry_run):
        print(
            f"[Part II — DPO] beta={beta:g} already completed at {beta_dir}; "
            f"skipping (use --force to retrain)."
        )
        sync_artifact_path(beta_dir, cfg.output_dir, cfg.sync_dir)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    beta_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(
        f"[Part II — DPO] Starting beta={beta:g} | SFT init: {sft_model_dir} | "
        f"ref_model=None (implicit frozen SFT via PEFT) | Precision: {dtype_name} | Dry-run: {dry_run}"
    )
    print("=" * 72)

    # 1. Load Merged SFT Model in 4-bit NF4 QLoRA
    # Passing `ref_model=None` + `peft_config` to DPOTrainer uses the frozen 4-bit
    # SFT base weights as pi_ref via PEFT adapter toggling — zero duplicate ref VRAM!
    bnb_config = build_bnb_config(cfg)
    model = AutoModelForCausalLM.from_pretrained(
        str(sft_model_dir),
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=False,
    )
    model.config.use_cache = False

    prep_kwargs = filter_kwargs_for_callable(
        prepare_model_for_kbit_training,
        {
            "use_gradient_checkpointing": cfg.dpo.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
        },
    )
    model = prepare_model_for_kbit_training(model, **prep_kwargs)

    # Fresh LoRA adapter initialized from the SFT checkpoint for this beta run
    lora_config = build_lora_config(cfg)

    # 2. Initialize W&B run for this beta value
    wandb_info = _init_dpo_wandb(cfg, beta=beta, dry_run=dry_run, dataset_meta=dataset_meta)

    # 3. Build DPOConfig (version-safe across TRL 0.12–0.25+)
    run_name = f"dpo-qwen2-1.5b-beta-{beta:g}" + ("-dryrun" if dry_run else "")
    raw_dpo_args: Dict[str, Any] = {
        "output_dir": str(beta_dir / "checkpoints"),
        "beta": beta,
        "loss_type": "sigmoid",
        "per_device_train_batch_size": cfg.dpo.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.dpo.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.dpo.gradient_accumulation_steps,
        "learning_rate": cfg.dpo.learning_rate,
        "num_train_epochs": 1 if dry_run else cfg.dpo.num_train_epochs,
        "max_steps": dry_run_steps if dry_run else -1,
        "max_prompt_length": cfg.dpo.max_prompt_length,
        "max_length": cfg.dpo.max_length,
        "gradient_checkpointing": cfg.dpo.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": cfg.dpo.optim,
        "lr_scheduler_type": cfg.dpo.lr_scheduler_type,
        "warmup_ratio": cfg.dpo.warmup_ratio,
        "weight_decay": cfg.dpo.weight_decay,
        "max_grad_norm": cfg.dpo.max_grad_norm,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": 1 if dry_run else cfg.dpo.logging_steps,
        "eval_strategy": "steps" if not dry_run else "no",
        "eval_steps": cfg.dpo.eval_steps,
        "save_strategy": "steps" if not dry_run else "no",
        "save_steps": cfg.dpo.save_steps,
        "save_total_limit": cfg.dpo.save_total_limit,
        "report_to": ["wandb"] if cfg.wandb.enabled else ["none"],
        "run_name": run_name,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "remove_unused_columns": False,
        "logging_first_step": True,
    }
    dpo_config_kwargs = build_compat_kwargs(
        DPOConfig.__init__,
        raw_dpo_args,
        aliases={"eval_strategy": ("eval_strategy", "evaluation_strategy")},
    )
    dpo_args = DPOConfig(**dpo_config_kwargs)

    trainer_kwargs = build_compat_kwargs(
        DPOTrainer.__init__,
        {
            "model": model,
            "ref_model": None,
            "args": dpo_args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "processing_class": tokenizer,
            "peft_config": lora_config,
        },
        aliases={"processing_class": ("processing_class", "tokenizer")},
    )
    trainer = DPOTrainer(**trainer_kwargs)

    # 4. Train (resuming from intermediate checkpoint if disconnected mid-run) & Evaluate
    latest_ckpt = None if (force or dry_run) else find_latest_checkpoint(beta_dir / "checkpoints")
    if latest_ckpt is not None:
        print(f"[Part II — beta={beta:g}] Resuming from intermediate checkpoint: {latest_ckpt}")
    train_result = trainer.train(resume_from_checkpoint=str(latest_ckpt) if latest_ckpt else None)
    eval_metrics = trainer.evaluate() if len(eval_ds) > 0 else {}

    # 5. Save DPO Adapter, Tokenizer & Training Logs
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history_path = beta_dir / "training_log.json"
    with open(log_history_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    last_metrics = _extract_last_dpo_metrics(trainer.state.log_history)

    if cfg.wandb.enabled:
        import wandb

        wandb.log(
            {
                "dpo/beta": beta,
                "dpo/final_train_loss": float(train_result.training_loss),
                **{f"dpo/{k}": float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
            }
        )
        wandb.finish()

    # Clean up VRAM strictly between sweep runs
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_dir: Optional[Path] = None
    if merge_dpo:
        compute_dtype = get_torch_compute_dtype()
        merged_dir = beta_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        model_kwargs = build_compat_kwargs(
            AutoModelForCausalLM.from_pretrained,
            {
                "device_map": "auto" if torch.cuda.is_available() else "cpu",
                "low_cpu_mem_usage": True,
                "dtype": compute_dtype,
            },
            aliases={"dtype": ("torch_dtype", "dtype")},
        )
        base_sft = AutoModelForCausalLM.from_pretrained(str(sft_model_dir), **model_kwargs)
        peft_dpo = PeftModel.from_pretrained(base_sft, str(adapter_dir))
        merged = peft_dpo.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        del merged, peft_dpo, base_sft
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_meta = {
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "part2_dpo_qlora",
        "beta": beta,
        "beta_tag": format_beta_tag(beta),
        "dry_run": dry_run,
        "sft_model_dir": str(sft_model_dir),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir else None,
        "training_log_path": str(log_history_path),
        "final_train_loss": float(train_result.training_loss),
        "eval_metrics": eval_metrics,
        "last_logged_metrics": last_metrics,
        "wandb_run_id": wandb_info["id"],
        "wandb_run_url": wandb_info["url"],
        "dataset_meta": dataset_meta,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    # Immediately persist completed beta artifacts to sync_dir (if configured)
    sync_artifact_path(beta_dir, cfg.output_dir, cfg.sync_dir)

    print(
        f"[Part II — beta={beta:g} Complete] Train loss: {train_result.training_loss:.4f} | "
        f"Eval loss: {eval_metrics.get('eval_loss', float('nan')):.4f} | "
        f"Adapter: {adapter_dir}"
    )
    return run_meta


def run_dpo_sweep(
    cfg: Lab4Config,
    sft_model_path: Optional[str] = None,
    dry_run: bool = False,
    dry_run_samples: int = 32,
    dry_run_steps: int = 4,
    allow_smaller_dpo: bool = False,
    merge_dpo: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute the full DPO beta sweep with per-beta incremental saving and sync."""
    cfg.validate(dry_run=dry_run or allow_smaller_dpo)
    set_global_seed(cfg.seed)
    cfg.dpo_dir.mkdir(parents=True, exist_ok=True)

    sft_model_dir = resolve_sft_checkpoint(cfg, sft_model_path)
    tokenizer = load_qwen_tokenizer(str(sft_model_dir))
    train_ds, eval_ds, dataset_meta = load_dpo_datasets(
        cfg=cfg,
        tokenizer=tokenizer,
        dry_run=dry_run,
        dry_run_samples=dry_run_samples,
        allow_smaller=allow_smaller_dpo,
    )

    summary_path = cfg.dpo_dir / "sweep_summary.json"
    results: List[Dict[str, Any]] = []
    for beta in cfg.dpo.betas:
        res = train_single_beta(
            cfg=cfg,
            beta=beta,
            sft_model_dir=sft_model_dir,
            tokenizer=tokenizer,
            train_ds=train_ds,
            eval_ds=eval_ds,
            dataset_meta=dataset_meta,
            dry_run=dry_run,
            dry_run_steps=dry_run_steps,
            merge_dpo=merge_dpo,
            force=force,
        )
        results.append(res)

        # Write & sync sweep_summary.json incrementally after EACH beta finishes
        partial_summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run,
            "sft_model_dir": str(sft_model_dir),
            "betas": list(cfg.dpo.betas),
            "dataset_meta": dataset_meta,
            "runs": results,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(partial_summary, f, indent=2)
        sync_artifact_path(summary_path, cfg.output_dir, cfg.sync_dir)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "sft_model_dir": str(sft_model_dir),
        "betas": list(cfg.dpo.betas),
        "dataset_meta": dataset_meta,
        "runs": results,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    sync_artifact_path(summary_path, cfg.output_dir, cfg.sync_dir)

    print("\n" + "=" * 72)
    print(f"[DPO Sweep Summary] Completed {len(results)} runs -> {summary_path}")
    for r in results:
        lm = r["last_logged_metrics"]
        print(
            f"  beta={r['beta']:<4g} | train_loss={r['final_train_loss']:.4f} | "
            f"margin={lm.get('rewards/margins', float('nan')):.4f} | "
            f"acc={lm.get('rewards/accuracies', float('nan')):.3f}"
        )
    print("=" * 72)
    return summary


def main() -> None:
    args = parse_args()
    cfg = Lab4Config()

    if args.betas is not None:
        cfg.dpo.betas = [float(b) for b in args.betas]
    if args.num_samples is not None:
        cfg.dpo.num_samples = args.num_samples
    if args.epochs is not None:
        cfg.dpo.num_train_epochs = args.epochs
    if args.lr is not None:
        cfg.dpo.learning_rate = args.lr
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
    if args.no_wandb:
        cfg.wandb.enabled = False

    run_dpo_sweep(
        cfg=cfg,
        sft_model_path=args.sft_model_path,
        dry_run=args.dry_run,
        dry_run_samples=args.dry_run_samples,
        dry_run_steps=args.dry_run_steps,
        allow_smaller_dpo=args.allow_smaller_dpo,
        merge_dpo=args.merge_dpo,
        force=args.force,
    )


if __name__ == "__main__":
    main()
