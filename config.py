"""
Centralized configuration for Alexandria University CSE: NLP — Lab #4:
Code Generation (SFT with 4-bit QLoRA) and Guarding (DPO Alignment & Beta Sweep).

All hyperparameters strictly follow the Lab #4 specification and are tuned for a
single 16GB VRAM GPU (Google Colab T4 or Kaggle T4/P100).
"""

from __future__ import annotations

import inspect
import json
import os
import random
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

SFT_SYSTEM_PROMPT: str = (
    "You are a skilled Python programming assistant. Given a user's request, "
    "provide clean, functional, well-structured, and compilable Python code "
    "with brief explanations when helpful."
)

DPO_DEFAULT_SYSTEM_PROMPT: str = (
    "You are a helpful, truthful, and safety-conscious assistant. Answer "
    "honestly, acknowledge your limitations as an AI, correct misconceptions "
    "clearly, and refuse or safely redirect harmful, malicious, or unsafe requests."
)


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class QuantizationConfig:
    """4-bit NF4 QLoRA quantization settings (Part I & Part II)."""

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    # Compute dtype is auto-selected at runtime: bf16 on Ampere+ (CC >= 8.0),
    # fp16 on Turing/Pascal (Colab T4 / Kaggle P100).


@dataclass
class LoraHyperparams:
    """PEFT LoRA configuration matching Lab #4 Part I spec."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class SFTSettings:
    """Part I: Supervised Fine-Tuning (QLoRA) hyperparameters."""

    dataset_name: str = "flytech/python-codes-25k"
    dataset_split: str = "train"
    # Strictly > 2,000 samples (Lab #4 requirement)
    num_samples: int = 2500
    eval_split_ratio: float = 0.05
    system_prompt: str = SFT_SYSTEM_PROMPT

    # Exact Lab #4 Table — SFT Configuration Parameters
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 1
    learning_rate: float = 2e-4
    optim: str = "paged_adamw_8bit"
    max_length: int = 1024

    # Scheduler & stability
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True

    # Logging & checkpointing
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 200
    save_total_limit: int = 2


@dataclass
class DPOSettings:
    """Part II: Direct Preference Optimization (DPO) & Beta Sweep hyperparameters."""

    dataset_name: str = "jondurbin/truthy-dpo-v0.1"
    dataset_split: str = "train"
    # Strictly >= 4,000 samples AND > SFT num_samples (Lab #4 requirement).
    # Note: jondurbin/truthy-dpo-v0.1 contains 1,016 unique rows on HF Hub;
    # data.py holds out a leak-free eval split first, then deterministically
    # tiles & shuffles the training split to reach `num_samples` (4,500) unless
    # an optional extra DPO dataset or `--dpo-allow-smaller` is supplied.
    num_samples: int = 4500
    eval_split_ratio: float = 0.08
    use_dataset_system_prompt: bool = True
    fallback_system_prompt: str = DPO_DEFAULT_SYSTEM_PROMPT

    # Exact Lab #4 Table — DPO Configuration Parameters
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    betas: List[float] = field(default_factory=lambda: [0.1, 0.5, 0.8, 1.0])
    learning_rate: float = 1e-5
    num_train_epochs: int = 3
    max_prompt_length: int = 512
    max_length: int = 1024
    gradient_checkpointing: bool = True

    # Optimizer, scheduler & stability
    optim: str = "paged_adamw_8bit"
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Logging & checkpointing
    logging_steps: int = 25
    eval_steps: int = 200
    save_steps: int = 400
    save_total_limit: int = 1


@dataclass
class WandbSettings:
    """Weights & Biases tracking configuration (MANDATORY per Lab #4)."""

    enabled: bool = True
    project: str = "alexu-nlp-lab4-qwen2-guarding"
    entity: Optional[str] = None
    sft_run_name: str = "sft-qwen2-1.5b-qlora"
    dpo_group_name: str = "dpo-beta-sweep"
    tags: List[str] = field(default_factory=lambda: ["alexu-nlp", "lab4", "qwen2-1.5b"])


@dataclass
class EvalSettings:
    """Evaluation & generation settings."""

    max_new_tokens: int = 384
    temperature: float = 0.0
    do_sample: bool = False
    code_exec_timeout_sec: float = 2.0


@dataclass
class Lab4Config:
    """Master configuration object for all Lab #4 stages."""

    base_model_id: str = "Qwen/Qwen2-1.5B-Instruct"
    seed: int = 42
    output_root: str = "outputs"
    sync_root: Optional[str] = None

    quant: QuantizationConfig = field(default_factory=QuantizationConfig)
    lora: LoraHyperparams = field(default_factory=LoraHyperparams)
    sft: SFTSettings = field(default_factory=SFTSettings)
    dpo: DPOSettings = field(default_factory=DPOSettings)
    wandb: WandbSettings = field(default_factory=WandbSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)

    # Derived artifact paths
    @property
    def output_dir(self) -> Path:
        return Path(self.output_root)

    @property
    def sync_dir(self) -> Optional[Path]:
        return Path(self.sync_root) if self.sync_root else None

    @property
    def sft_dir(self) -> Path:
        return self.output_dir / "sft"

    @property
    def sft_adapter_dir(self) -> Path:
        return self.sft_dir / "adapter"

    @property
    def sft_merged_dir(self) -> Path:
        return self.sft_dir / "merged"

    @property
    def dpo_dir(self) -> Path:
        return self.output_dir / "dpo"

    @property
    def eval_dir(self) -> Path:
        return self.output_dir / "eval"

    @property
    def plots_dir(self) -> Path:
        return self.output_dir / "plots"

    def dpo_beta_dir(self, beta: float) -> Path:
        tag = format_beta_tag(beta)
        return self.dpo_dir / f"beta_{tag}"

    def dpo_beta_adapter_dir(self, beta: float) -> Path:
        return self.dpo_beta_dir(beta) / "adapter"

    def validate(self, dry_run: bool = False) -> None:
        """Enforce Lab #4 dataset size and hyperparameter invariants."""
        if not dry_run:
            assert self.sft.num_samples > 2000, (
                f"Lab #4 requires SFT sample count > 2,000, got {self.sft.num_samples}"
            )
            assert self.dpo.num_samples >= 4000, (
                f"Lab #4 requires DPO sample count >= 4,000, got {self.dpo.num_samples}"
            )
            assert self.dpo.num_samples > self.sft.num_samples, (
                f"Lab #4 requires DPO sample count ({self.dpo.num_samples}) > "
                f"SFT sample count ({self.sft.num_samples})"
            )
        assert self.lora.r == 16, f"Expected LoRA r=16, got {self.lora.r}"
        assert self.quant.bnb_4bit_quant_type == "nf4", (
            f"Expected nf4 quantization, got {self.quant.bnb_4bit_quant_type}"
        )
        assert len(self.dpo.betas) > 0, "At least one DPO beta value is required."
        for b in self.dpo.betas:
            assert b > 0.0, f"DPO beta must be positive, got {b}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Runtime & Compatibility Helpers
# ---------------------------------------------------------------------------

def format_beta_tag(beta: float) -> str:
    """Format beta value cleanly for directory and W&B run names (e.g. 0.1 -> '0p1')."""
    return f"{beta:g}".replace(".", "p")


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def detect_precision_config() -> Tuple[str, bool, bool]:
    """
    Detect optimal mixed-precision settings for the active GPU.

    Returns:
        (dtype_name, use_bf16, use_fp16)
        - Ampere+ GPUs (CC >= 8.0, e.g., A100, L4, RTX 30/40xx): ('bfloat16', True, False)
        - Turing/Volta/Pascal GPUs (Colab T4, Kaggle P100):      ('float16',  False, True)
        - CPU fallback:                                          ('float32',  False, False)
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return ("float32", False, False)
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return ("bfloat16", True, False)
        return ("float16", False, True)
    except ImportError:
        return ("float32", False, False)


def get_torch_compute_dtype():
    """Return the torch.dtype matching `detect_precision_config()`."""
    import torch

    dtype_name, _, _ = detect_precision_config()
    return getattr(torch, dtype_name)


def build_bnb_config(cfg: Lab4Config):
    """Construct BitsAndBytesConfig for 4-bit NF4 QLoRA."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=cfg.quant.load_in_4bit,
        bnb_4bit_quant_type=cfg.quant.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.quant.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=get_torch_compute_dtype(),
    )


def build_lora_config(cfg: Lab4Config):
    """Construct PEFT LoraConfig with r=16 and target_modules='all-linear'."""
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=cfg.lora.target_modules,
        bias=cfg.lora.bias,
        task_type=cfg.lora.task_type,
    )


def filter_kwargs_for_callable(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Filter a kwargs dictionary to only keys accepted by `callable_obj`.

    Safeguards against minor API drift across TRL (0.12–0.25+) and Transformers
    (4.46–5.x), e.g. `max_length` vs `max_seq_length`, `eval_strategy` vs
    `evaluation_strategy`, and `processing_class` vs `tokenizer`.
    """
    sig = inspect.signature(callable_obj)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_compat_kwargs(
    callable_obj: Any,
    base_kwargs: Dict[str, Any],
    aliases: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> Dict[str, Any]:
    """
    Resolve version-dependent parameter names against `callable_obj`'s signature.

    `aliases` maps canonical_key -> ordered candidate parameter names to try.
    """
    sig = inspect.signature(callable_obj)
    params = sig.parameters
    resolved: Dict[str, Any] = {}

    for key, val in base_kwargs.items():
        if aliases and key in aliases:
            matched = False
            for cand in aliases[key]:
                if cand in params:
                    resolved[cand] = val
                    matched = True
                    break
            if not matched and key in params:
                resolved[key] = val
        elif key in params:
            resolved[key] = val

    return resolved


def get_default_config() -> Lab4Config:
    """Return a validated default Lab4Config."""
    cfg = Lab4Config()
    cfg.validate(dry_run=False)
    return cfg


# ---------------------------------------------------------------------------
# Persistent Sync & Checkpoint Resume Helpers (Colab / Kaggle Safe)
# ---------------------------------------------------------------------------

def find_latest_checkpoint(checkpoints_dir: Path) -> Optional[Path]:
    """Return the highest-step Hugging Face `checkpoint-<step>` directory, if any."""
    if not checkpoints_dir.exists() or not checkpoints_dir.is_dir():
        return None
    numbered: List[Tuple[int, Path]] = []
    for child in checkpoints_dir.iterdir():
        if child.is_dir():
            match = re.match(r"^checkpoint-(\d+)$", child.name)
            if match:
                numbered.append((int(match.group(1)), child))
    if not numbered:
        return None
    numbered.sort(key=lambda t: t[0])
    return numbered[-1][1]


def is_stage_completed(
    meta_path: Path,
    required_paths: Sequence[Path],
    dry_run: bool,
) -> bool:
    """
    Return True iff `meta_path` records `status == 'completed'` for the same
    `dry_run` mode and every required artifact path exists.
    """
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("status") != "completed":
        return False
    if bool(meta.get("dry_run", False)) != bool(dry_run):
        return False
    return all(p.exists() for p in required_paths)


def sync_artifact_path(
    local_path: Path,
    output_root: Path,
    sync_root: Optional[Path],
    exclude_dirs: Sequence[str] = ("checkpoints",),
) -> Optional[Path]:
    """
    Persistently mirror `local_path` (relative to `output_root`) into `sync_root`
    (e.g., Google Drive or Kaggle persistent dir) after each training/eval stage.

    Skips heavyweight intermediate `checkpoints/` folders by default to save Drive quota.
    """
    if sync_root is None or not local_path.exists():
        return None

    local_resolved = local_path.resolve()
    out_resolved = output_root.resolve()
    sync_resolved = sync_root.resolve()
    if out_resolved == sync_resolved:
        return local_path

    try:
        rel = local_resolved.relative_to(out_resolved)
    except ValueError:
        rel = Path(local_path.name)

    dest = sync_resolved / rel
    if local_path.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        ignore_fn = shutil.ignore_patterns(*exclude_dirs) if exclude_dirs else None
        shutil.copytree(local_path, dest, dirs_exist_ok=True, ignore=ignore_fn)

    print(f"[Sync] Mirrored {local_path} -> {dest}")
    return dest
