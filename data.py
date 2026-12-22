"""
Dataset loading, deterministic sampling assertions, Qwen2 ChatML formatting,
completion-only label masking (-100), and data collation for Lab #4.

Covers:
  - Part I  (SFT): `flytech/python-codes-25k` (49,626 rows on HF Hub)
  - Part II (DPO): `jondurbin/truthy-dpo-v0.1` (1,016 unique rows on HF Hub)
"""

from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import Lab4Config

IGNORE_INDEX: int = -100


# ---------------------------------------------------------------------------
# Tokenizer Loading & ChatML Utilities
# ---------------------------------------------------------------------------

def load_qwen_tokenizer(model_id_or_path: str):
    """Load Qwen2 tokenizer configured cleanly for causal LM training & DPO."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Right-padding is standard for SFT training; inference switches to left-padding as needed.
    tokenizer.padding_side = "right"
    return tokenizer


def render_qwen_chat_prompt(
    system_prompt: str,
    user_prompt: str,
    tokenizer: Any = None,
) -> str:
    """
    Render the system + user turn ending with the assistant generation prefix.

    Uses `tokenizer.apply_chat_template(..., add_generation_prompt=True)` when
    available, falling back to exact Qwen2 ChatML syntax for unit tests / offline checks.
    """
    messages: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt.strip()})

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    parts = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def format_assistant_completion(assistant_text: str, eos_token: str = "<|im_end|>") -> str:
    """Format assistant response ending with Qwen2 turn-end / EOS token."""
    text = assistant_text.strip()
    if eos_token and not text.endswith(eos_token):
        return f"{text}{eos_token}\n"
    return f"{text}\n"


# ---------------------------------------------------------------------------
# Part I: SFT Dataset (`flytech/python-codes-25k`) + Completion-Only Masking
# ---------------------------------------------------------------------------

def build_sft_user_message(example: Dict[str, Any]) -> str:
    """Combine `instruction` and optional non-empty `input` from flytech/python-codes-25k."""
    instruction = (example.get("instruction") or "").strip()
    extra_input = (example.get("input") or "").strip()

    # Many rows in flytech/python-codes-25k have trivial placeholder `input` like
    # "Setting up your daily to-do list..." or empty string. Include if substantive
    # and distinct from instruction.
    if extra_input and extra_input.lower() != instruction.lower():
        return f"{instruction}\n\nAdditional context:\n{extra_input}"
    return instruction


def tokenize_and_mask_sft_example(
    prompt_text: str,
    completion_text: str,
    tokenizer: Any,
    max_length: int = 1024,
) -> Dict[str, List[int]]:
    """
    Tokenize a single (prompt, completion) pair and strictly mask all prompt
    tokens (system + user + assistant header) with IGNORE_INDEX (-100).

    Only assistant completion tokens contribute to the SFT cross-entropy loss.
    """
    prompt_ids: List[int] = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]
    completion_ids: List[int] = tokenizer(
        completion_text,
        add_special_tokens=False,
    )["input_ids"]

    # Ensure EOS token terminates the completion
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not completion_ids or completion_ids[-1] != eos_id):
        completion_ids = completion_ids + [eos_id]

    # Truncation policy:
    # 1. If combined length exceeds max_length, trim completion first while keeping
    #    a guaranteed minimum completion window (if prompt itself is overly long,
    #    trim the prompt tail so completion tokens are never completely lost).
    min_completion_tokens = min(len(completion_ids), max(64, max_length // 4))
    if len(prompt_ids) + len(completion_ids) > max_length:
        max_prompt_allowed = max_length - min_completion_tokens
        if len(prompt_ids) > max_prompt_allowed:
            prompt_ids = prompt_ids[:max_prompt_allowed]
        remaining = max_length - len(prompt_ids)
        completion_ids = completion_ids[:remaining]

    input_ids = prompt_ids + completion_ids
    attention_mask = [1] * len(input_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_token_count": len(prompt_ids),
        "completion_token_count": len(completion_ids),
    }


def verify_completion_only_masking(
    dataset: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 1024,
    num_samples_to_print: int = 2,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Mandatory pre-training unit assertions & visual verification that prompt/system/user
    tokens are masked with -100 and loss is computed ONLY on assistant completion tokens.
    """
    assert len(dataset) > 0, "SFT dataset is empty."

    total_tokens = 0
    masked_tokens = 0
    active_tokens = 0

    for idx in range(len(dataset)):
        row = dataset[idx]
        input_ids = row["input_ids"]
        attention_mask = row["attention_mask"]
        labels = row["labels"]

        assert len(input_ids) == len(labels) == len(attention_mask), (
            f"Sample {idx}: length mismatch between input_ids/labels/attention_mask"
        )
        assert len(input_ids) <= max_length, (
            f"Sample {idx}: sequence length {len(input_ids)} exceeds max_length={max_length}"
        )

        # Find transition from masked prefix (-100) to active completion tokens
        first_active = next((i for i, y in enumerate(labels) if y != IGNORE_INDEX), None)
        assert first_active is not None, (
            f"Sample {idx}: ALL labels are -100 (no completion tokens to train on)."
        )
        assert first_active > 0, (
            f"Sample {idx}: prompt tokens were NOT masked! First label is {labels[0]}."
        )

        # Every token before first_active must be -100; every non-padding token from
        # first_active onward must match input_ids exactly.
        assert all(y == IGNORE_INDEX for y in labels[:first_active]), (
            f"Sample {idx}: non--100 label found in prompt prefix."
        )
        for j in range(first_active, len(labels)):
            if attention_mask[j] == 1:
                assert labels[j] == input_ids[j], (
                    f"Sample {idx} pos {j}: active label {labels[j]} != input_id {input_ids[j]}"
                )
            else:
                assert labels[j] == IGNORE_INDEX, (
                    f"Sample {idx} pos {j}: padding token not masked with -100"
                )

        n_masked = sum(1 for y in labels if y == IGNORE_INDEX)
        n_active = len(labels) - n_masked
        total_tokens += len(labels)
        masked_tokens += n_masked
        active_tokens += n_active

        if verbose and idx < num_samples_to_print:
            masked_prefix_ids = input_ids[:first_active]
            active_suffix_ids = [tok for tok, y in zip(input_ids, labels) if y != IGNORE_INDEX]
            masked_text = tokenizer.decode(masked_prefix_ids, skip_special_tokens=False)
            active_text = tokenizer.decode(active_suffix_ids, skip_special_tokens=False)
            # ChatML boundary sanity check: assistant header must reside in the masked prefix
            if "<|im_start|>" in masked_text:
                assert "<|im_start|>assistant" in masked_text, (
                    f"Sample {idx}: ChatML assistant header missing from masked prefix."
                )
                assert "<|im_start|>user" not in active_text and "<|im_start|>system" not in active_text, (
                    f"Sample {idx}: Prompt ChatML tags leaked into unmasked completion labels."
                )
            print("=" * 72)
            print(f"[Masking Verification — Sample #{idx}]")
            print(
                f"Total tokens: {len(input_ids)} | "
                f"Masked prompt tokens (-100): {n_masked} | "
                f"Active completion tokens (loss): {n_active}"
            )
            print("-" * 72)
            print("MASKED PREFIX (label = -100, NO LOSS):")
            print(masked_text[:450] + ("..." if len(masked_text) > 450 else ""))
            print("-" * 72)
            print("UNMASKED COMPLETION (label = token_id, LOSS COMPUTED HERE):")
            print(active_text[:450] + ("..." if len(active_text) > 450 else ""))
            print("=" * 72)

    stats = {
        "num_samples": float(len(dataset)),
        "avg_total_tokens": total_tokens / len(dataset),
        "avg_masked_prompt_tokens": masked_tokens / len(dataset),
        "avg_active_completion_tokens": active_tokens / len(dataset),
        "masked_ratio": masked_tokens / max(total_tokens, 1),
    }
    if verbose:
        print(
            f"[OK] Completion-only masking verified on all {len(dataset)} samples | "
            f"avg_total={stats['avg_total_tokens']:.1f}, "
            f"avg_masked={stats['avg_masked_prompt_tokens']:.1f} "
            f"({stats['masked_ratio']*100:.1f}%), "
            f"avg_active={stats['avg_active_completion_tokens']:.1f}"
        )
    return stats


def verify_collated_batch_masking(batch: Dict[str, Any]) -> None:
    """
    Assert that an actual trainer dataloader batch preserves completion-only -100
    masking on both prompt tokens and padding tokens.
    """
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]
    input_ids = batch["input_ids"]

    batch_size = labels.shape[0]
    for b in range(batch_size):
        row_labels = labels[b].tolist()
        row_mask = attention_mask[b].tolist()
        row_ids = input_ids[b].tolist()

        assert row_labels[0] == IGNORE_INDEX, (
            f"Batch item {b}: prompt start token is not masked (-100)."
        )
        active_positions = [i for i, y in enumerate(row_labels) if y != IGNORE_INDEX]
        assert len(active_positions) > 0, (
            f"Batch item {b}: no active completion tokens found in batch."
        )
        for i, (y, m, tid) in enumerate(zip(row_labels, row_mask, row_ids)):
            if m == 0:
                assert y == IGNORE_INDEX, f"Batch item {b} pos {i}: pad token not masked."
            elif y != IGNORE_INDEX:
                assert y == tid, f"Batch item {b} pos {i}: label {y} != input_id {tid}."


@dataclass
class CompletionOnlyDataCollator:
    """
    Dynamic-padding collator that strictly preserves pre-masked `labels` (-100)
    and pads `labels` with -100 so prompt & padding tokens never contribute to loss.

    Works consistently across all TRL (0.12–0.25+) and Transformers (4.46–5.x) versions.
    """

    pad_token_id: int
    label_pad_token_id: int = IGNORE_INDEX
    pad_to_multiple_of: Optional[int] = 8

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f["attention_mask"])
            labs = list(f["labels"])
            pad_len = max_len - len(ids)

            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(mask + [0] * pad_len)
            batch_labels.append(labs + [self.label_pad_token_id] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def load_sft_datasets(
    cfg: Lab4Config,
    tokenizer: Any,
    dry_run: bool = False,
    dry_run_samples: int = 32,
) -> Tuple[Any, Any]:
    """
    Load `flytech/python-codes-25k`, enforce sample-count assertions (> 2,000 in
    full mode), attach the custom system prompt, format with Qwen2 ChatML,
    tokenize, mask prompt tokens with -100, and return (train_ds, eval_ds).
    """
    from datasets import load_dataset

    target_total = dry_run_samples if dry_run else cfg.sft.num_samples
    if not dry_run:
        assert target_total > 2000, (
            f"Lab #4 requires SFT sample count > 2,000, got {target_total}"
        )

    raw_ds = load_dataset(cfg.sft.dataset_name, split=cfg.sft.dataset_split)
    # Filter out any malformed/empty outputs before sampling
    raw_ds = raw_ds.filter(
        lambda x: bool((x.get("instruction") or "").strip())
        and bool((x.get("output") or "").strip())
    )
    assert len(raw_ds) >= target_total, (
        f"SFT dataset only has {len(raw_ds)} valid rows, fewer than requested {target_total}"
    )

    sampled = raw_ds.shuffle(seed=cfg.seed).select(range(target_total))
    eos_token = getattr(tokenizer, "eos_token", "<|im_end|>") or "<|im_end|>"

    def _preprocess(example: Dict[str, Any]) -> Dict[str, Any]:
        user_msg = build_sft_user_message(example)
        prompt_text = render_qwen_chat_prompt(
            system_prompt=cfg.sft.system_prompt,
            user_prompt=user_msg,
            tokenizer=tokenizer,
        )
        completion_text = format_assistant_completion(
            example["output"],
            eos_token=eos_token,
        )
        return tokenize_and_mask_sft_example(
            prompt_text=prompt_text,
            completion_text=completion_text,
            tokenizer=tokenizer,
            max_length=cfg.sft.max_length,
        )

    tokenized = sampled.map(
        _preprocess,
        remove_columns=sampled.column_names,
        desc="Tokenizing & masking SFT dataset (completion-only)",
    )
    # Guard against any degenerate row with 0 completion tokens
    tokenized = tokenized.filter(lambda x: x["completion_token_count"] > 0)
    tokenized = tokenized.remove_columns(["prompt_token_count", "completion_token_count"])

    eval_size = max(4, int(round(len(tokenized) * cfg.sft.eval_split_ratio)))
    eval_size = min(eval_size, max(1, len(tokenized) // 5))
    split = tokenized.train_test_split(test_size=eval_size, seed=cfg.seed)
    train_ds, eval_ds = split["train"], split["test"]

    print(
        f"[SFT Dataset] Source: {cfg.sft.dataset_name} | "
        f"Sampled total: {len(tokenized)} (train={len(train_ds)}, eval={len(eval_ds)}) | "
        f"Seed={cfg.seed}"
    )
    return train_ds, eval_ds


# ---------------------------------------------------------------------------
# Part II: DPO Dataset (`jondurbin/truthy-dpo-v0.1`)
# ---------------------------------------------------------------------------

def deterministic_oversample_indices(
    num_available: int,
    target_size: int,
    seed: int,
) -> List[int]:
    """
    Produce deterministic indices of length `target_size` from `range(num_available)`.

    When `target_size > num_available` (as with `jondurbin/truthy-dpo-v0.1`, which
    contains 1,016 unique rows while Lab #4 requests >= 4,000 samples), performs
    balanced multi-pass shuffled tiling so every unique row appears uniformly
    (floor(target_size / num_available) or ceil(...) times) with zero dropped rows.
    """
    assert num_available > 0, "Cannot sample from an empty dataset."
    rng = random.Random(seed)

    if target_size <= num_available:
        idxs = list(range(num_available))
        rng.shuffle(idxs)
        return idxs[:target_size]

    full_passes = target_size // num_available
    remainder = target_size % num_available
    indices: List[int] = []
    base = list(range(num_available))

    for _ in range(full_passes):
        perm = list(base)
        rng.shuffle(perm)
        indices.extend(perm)

    if remainder > 0:
        perm = list(base)
        rng.shuffle(perm)
        indices.extend(perm[:remainder])

    assert len(indices) == target_size
    return indices


def format_dpo_record(
    example: Dict[str, Any],
    tokenizer: Any,
    use_dataset_system_prompt: bool = True,
    fallback_system_prompt: str = "",
) -> Dict[str, str]:
    """
    Format a `jondurbin/truthy-dpo-v0.1` row into Qwen2 ChatML `prompt`, `chosen`,
    and `rejected` fields compatible across all TRL `DPOTrainer` versions.
    """
    row_system = (example.get("system") or "").strip()
    sys_prompt = row_system if (use_dataset_system_prompt and row_system) else fallback_system_prompt

    prompt_text = render_qwen_chat_prompt(
        system_prompt=sys_prompt,
        user_prompt=(example.get("prompt") or "").strip(),
        tokenizer=tokenizer,
    )
    eos_token = getattr(tokenizer, "eos_token", "<|im_end|>") or "<|im_end|>"
    chosen_text = format_assistant_completion(example.get("chosen") or "", eos_token=eos_token)
    rejected_text = format_assistant_completion(example.get("rejected") or "", eos_token=eos_token)

    return {
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
    }


def assert_zero_dpo_prompt_overlap(train_ds: Any, eval_ds: Any) -> None:
    """Hard assertion verifying zero prompt overlap between DPO train and eval splits."""
    train_prompts = {str(p).strip() for p in train_ds["prompt"]}
    eval_prompts = {str(p).strip() for p in eval_ds["prompt"]}
    overlap = train_prompts & eval_prompts
    assert len(overlap) == 0, (
        f"Data leakage detected: {len(overlap)} prompts overlap between DPO train and eval splits!"
    )


def audit_dpo_token_lengths(
    dataset: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_prompt_length: int = 512,
    max_length: int = 1024,
    split_name: str = "train",
    sample_limit: Optional[int] = 1000,
) -> Dict[str, Any]:
    """
    Audit tokenized DPO prompt/chosen/rejected lengths against (max_prompt_length, max_length)
    and assert that NO row suffers silent full-completion truncation.
    """
    assert max_length > max_prompt_length, (
        f"DPO max_length ({max_length}) must exceed max_prompt_length ({max_prompt_length}) "
        f"so chosen/rejected completions are never truncated to 0 tokens."
    )
    n_total = len(dataset)
    n_check = min(n_total, sample_limit) if sample_limit else n_total

    prompt_lens: List[int] = []
    chosen_lens: List[int] = []
    rejected_lens: List[int] = []
    prompts_truncated = 0
    chosen_total_truncated = 0
    rejected_total_truncated = 0
    min_completion_budget = max_length - max_prompt_length

    for i in range(n_check):
        row = dataset[i]
        p_len = len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
        c_len = len(tokenizer(row["chosen"], add_special_tokens=False)["input_ids"])
        r_len = len(tokenizer(row["rejected"], add_special_tokens=False)["input_ids"])

        assert p_len > 0, f"DPO {split_name}[{i}] has empty tokenized prompt."
        assert c_len > 0, f"DPO {split_name}[{i}] has empty tokenized chosen response."
        assert r_len > 0, f"DPO {split_name}[{i}] has empty tokenized rejected response."

        eff_p = min(p_len, max_prompt_length)
        avail_for_completion = max_length - eff_p
        assert avail_for_completion >= min_completion_budget > 0, (
            f"DPO {split_name}[{i}]: silent completion truncation (available={avail_for_completion})."
        )

        if p_len > max_prompt_length:
            prompts_truncated += 1
        if eff_p + c_len > max_length:
            chosen_total_truncated += 1
        if eff_p + r_len > max_length:
            rejected_total_truncated += 1

        prompt_lens.append(p_len)
        chosen_lens.append(c_len)
        rejected_lens.append(r_len)

    stats = {
        "split": split_name,
        "checked_rows": n_check,
        "max_prompt_length": max_prompt_length,
        "max_length": max_length,
        "min_completion_budget": min_completion_budget,
        "prompt_len_max": max(prompt_lens) if prompt_lens else 0,
        "prompt_len_avg": round(sum(prompt_lens) / max(len(prompt_lens), 1), 1),
        "chosen_len_max": max(chosen_lens) if chosen_lens else 0,
        "chosen_len_avg": round(sum(chosen_lens) / max(len(chosen_lens), 1), 1),
        "rejected_len_max": max(rejected_lens) if rejected_lens else 0,
        "rejected_len_avg": round(sum(rejected_lens) / max(len(rejected_lens), 1), 1),
        "prompts_over_limit_pct": round(100.0 * prompts_truncated / max(n_check, 1), 2),
        "chosen_over_max_len_pct": round(100.0 * chosen_total_truncated / max(n_check, 1), 2),
        "rejected_over_max_len_pct": round(100.0 * rejected_total_truncated / max(n_check, 1), 2),
    }
    print(
        f"[DPO Length Audit — {split_name}] checked={n_check} | "
        f"prompt avg/max={stats['prompt_len_avg']}/{stats['prompt_len_max']} "
        f"(>{max_prompt_length}: {stats['prompts_over_limit_pct']}%) | "
        f"chosen avg/max={stats['chosen_len_avg']}/{stats['chosen_len_max']} | "
        f"rejected avg/max={stats['rejected_len_avg']}/{stats['rejected_len_max']} | "
        f"guaranteed completion budget >= {min_completion_budget} tokens [OK]"
    )
    return stats


def load_dpo_datasets(
    cfg: Lab4Config,
    tokenizer: Any,
    dry_run: bool = False,
    dry_run_samples: int = 32,
    allow_smaller: bool = False,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load `jondurbin/truthy-dpo-v0.1`, hold out a leak-free unique evaluation split
    FIRST, and construct the DPO training split honoring Lab #4's sample size
    constraints (>= 4,000 and strictly > SFT sample count).

    Important dataset note:
        `jondurbin/truthy-dpo-v0.1` contains 1,016 unique rows on Hugging Face Hub.
        Holding out eval before deterministic balanced oversampling guarantees zero
        train/eval leakage while satisfying the >= 4,000 sample requirement cleanly.
        Pass `allow_smaller=True` to train on unique rows only without oversampling.
    """
    from datasets import load_dataset

    target_train_size = dry_run_samples if dry_run else cfg.dpo.num_samples
    if not dry_run and not allow_smaller:
        assert target_train_size >= 4000, (
            f"Lab #4 requires DPO sample count >= 4,000, got {target_train_size}"
        )
        assert target_train_size > cfg.sft.num_samples, (
            f"Lab #4 requires DPO sample count ({target_train_size}) > "
            f"SFT sample count ({cfg.sft.num_samples})"
        )

    raw_ds = load_dataset(cfg.dpo.dataset_name, split=cfg.dpo.dataset_split)
    raw_ds = raw_ds.filter(
        lambda x: bool((x.get("prompt") or "").strip())
        and bool((x.get("chosen") or "").strip())
        and bool((x.get("rejected") or "").strip())
        and (x.get("chosen") or "").strip() != (x.get("rejected") or "").strip()
    )

    # Deduplicate by normalized (system, prompt) BEFORE splitting so duplicate prompts
    # in the upstream dataset can never leak across train and eval splits.
    seen_prompt_keys = set()
    keep_indices: List[int] = []
    for idx in range(len(raw_ds)):
        row = raw_ds[idx]
        key = ((row.get("system") or "").strip(), (row.get("prompt") or "").strip())
        if key not in seen_prompt_keys:
            seen_prompt_keys.add(key)
            keep_indices.append(idx)
    if len(keep_indices) < len(raw_ds):
        print(
            f"[DPO Dataset] Deduplicated {len(raw_ds) - len(keep_indices)} duplicate prompt rows "
            f"before train/eval split."
        )
        raw_ds = raw_ds.select(keep_indices)

    unique_total = len(raw_ds)

    # 1. Leak-free train/eval split on UNIQUE examples BEFORE any oversampling
    eval_size = max(4, int(round(unique_total * cfg.dpo.eval_split_ratio)))
    if dry_run:
        eval_size = min(eval_size, max(4, dry_run_samples // 4))
    unique_split = raw_ds.train_test_split(test_size=eval_size, seed=cfg.seed)
    unique_train_ds = unique_split["train"]
    unique_eval_ds = unique_split["test"]

    # 2. Sample or deterministically tile unique_train_ds to target_train_size
    oversampled = False
    if allow_smaller and target_train_size > len(unique_train_ds):
        effective_train_size = len(unique_train_ds)
        train_indices = deterministic_oversample_indices(
            len(unique_train_ds), effective_train_size, seed=cfg.seed
        )
    else:
        if target_train_size > len(unique_train_ds):
            oversampled = True
            rep_factor = target_train_size / len(unique_train_ds)
            warnings.warn(
                f"{cfg.dpo.dataset_name} has {unique_total} unique rows "
                f"({len(unique_train_ds)} after holding out {len(unique_eval_ds)} eval rows). "
                f"Using deterministic balanced multi-pass oversampling ({rep_factor:.2f}x) "
                f"to satisfy target_train_size={target_train_size} (>= 4,000) with zero "
                f"train/eval leakage.",
                UserWarning,
                stacklevel=2,
            )
        train_indices = deterministic_oversample_indices(
            len(unique_train_ds), target_train_size, seed=cfg.seed
        )

    train_raw = unique_train_ds.select(train_indices)

    def _format(example: Dict[str, Any]) -> Dict[str, str]:
        return format_dpo_record(
            example=example,
            tokenizer=tokenizer,
            use_dataset_system_prompt=cfg.dpo.use_dataset_system_prompt,
            fallback_system_prompt=cfg.dpo.fallback_system_prompt,
        )

    train_ds = train_raw.map(
        _format,
        remove_columns=train_raw.column_names,
        desc="Formatting DPO train dataset (ChatML)",
    )
    eval_ds = unique_eval_ds.map(
        _format,
        remove_columns=unique_eval_ds.column_names,
        desc="Formatting DPO eval dataset (ChatML)",
    )

    if not dry_run and not allow_smaller:
        assert len(train_ds) >= 4000, f"Expected >= 4000 DPO train rows, got {len(train_ds)}"
        assert len(train_ds) > cfg.sft.num_samples, (
            f"Expected DPO train rows ({len(train_ds)}) > SFT rows ({cfg.sft.num_samples})"
        )

    # Hard zero-overlap assertion AFTER splitting and tiling
    assert_zero_dpo_prompt_overlap(train_ds, eval_ds)

    # Audit tokenized lengths to guarantee zero silent completion truncation
    train_len_stats = audit_dpo_token_lengths(
        train_ds,
        tokenizer=tokenizer,
        max_prompt_length=cfg.dpo.max_prompt_length,
        max_length=cfg.dpo.max_length,
        split_name="train",
    )
    eval_len_stats = audit_dpo_token_lengths(
        eval_ds,
        tokenizer=tokenizer,
        max_prompt_length=cfg.dpo.max_prompt_length,
        max_length=cfg.dpo.max_length,
        split_name="eval",
    )

    meta = {
        "dataset_name": cfg.dpo.dataset_name,
        "unique_source_rows": unique_total,
        "unique_train_rows": len(unique_train_ds),
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds),
        "zero_prompt_overlap_verified": True,
        "oversampled": oversampled,
        "oversample_factor": round(len(train_ds) / max(len(unique_train_ds), 1), 3),
        "seed": cfg.seed,
        "length_audit_train": train_len_stats,
        "length_audit_eval": eval_len_stats,
    }
    print(
        f"[DPO Dataset] Source: {cfg.dpo.dataset_name} ({unique_total} unique rows) | "
        f"Train: {len(train_ds)} rows (oversampled={oversampled}, {meta['oversample_factor']}x) | "
        f"Unique Eval (leak-free): {len(eval_ds)} rows | Seed={cfg.seed}"
    )
    return train_ds, eval_ds, meta
