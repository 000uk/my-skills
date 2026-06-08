"""
formatting.py
─────────────
Convert rows into the format SFTTrainer expects.

Two output modes:
  "full"       — assistant target is the complete teacher output
                 (추출근거 + 페르소나  /  all 4 explicit fields)
  "final_only" — assistant target contains only the final answer field
                 (페르소나  /  User_Info only)

"full" is the default and recommended for training.
"final_only" is kept for serving or ablation experiments.

The formatted row has a "text" field containing the complete
chat-formatted string, ready for SFTTrainer(dataset_text_field="text").

If a tokenizer is provided, apply_chat_template() is used.
Otherwise a simple <<<role>>> ... template is used as fallback.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from training.common.data_io import (
    get_call_type,
    get_messages,
    normalize_assistant_json,
    parse_assistant_output,
)
from training.common.utils import (
    IMPLICIT_KEY_ORDER,
    dumps,
    get_logger,
)

logger = get_logger(__name__)

OutputMode = Literal["full", "final_only"]

# ──────────────────────────────────────────────
# Simple fallback template (no tokenizer needed)
# ──────────────────────────────────────────────

_ROLE_TOKENS = {
    "system":    "<|system|>",
    "user":      "<|user|>",
    "assistant": "<|assistant|>",
}
_END_TOKEN = "<|end|>"


def _simple_format(messages: list[dict], add_generation_prompt: bool = False) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        token = _ROLE_TOKENS.get(role, f"<|{role}|>")
        parts.append(f"{token}\n{content}{_END_TOKEN}\n")
    if add_generation_prompt:
        parts.append(_ROLE_TOKENS["assistant"] + "\n")
    return "".join(parts)


# ──────────────────────────────────────────────
# Target builder per mode
# ──────────────────────────────────────────────

def _build_target(
    parsed: Any,
    call_type: str,
    mode: OutputMode,
) -> str | None:
    """
    Return the JSON string that should go into the assistant turn.
    Returns None if the target cannot be built (caller should skip row).
    """
    if parsed is None:
        return None

    if mode == "full":
        return normalize_assistant_json(parsed, call_type)

    # final_only
    if call_type == "implicit_persona":
        if not isinstance(parsed, dict):
            return None
        val = parsed.get("페르소나")
        if not val:
            return None
        return dumps({"페르소나": val})

    if call_type == "explicit_persona":
        if not isinstance(parsed, list):
            return None
        final_items = []
        for item in parsed:
            if isinstance(item, dict) and item.get("User_Info"):
                final_items.append({"User_Info": item["User_Info"]})
        if not final_items:
            return None
        return dumps(final_items)

    return None


# ──────────────────────────────────────────────
# Main formatter
# ──────────────────────────────────────────────

def format_chat_example(
    row: dict,
    output_mode: OutputMode = "full",
    tokenizer=None,
) -> dict | None:
    """
    Returns a new dict with the following fields:
        sample_id   : str
        call_type   : str
        text        : str   ← full formatted string for SFT
        target_json : str   ← assistant target JSON string (for reference)

    Returns None if the row cannot be formatted (caller skips it).
    """
    call_type = get_call_type(row) or "unknown"
    parsed, err = parse_assistant_output(row)

    target_json = _build_target(parsed, call_type, output_mode)
    if target_json is None:
        logger.debug("Skipping sample_id=%s: cannot build target (mode=%s, err=%s)",
                     row.get("sample_id"), output_mode, err)
        return None

    # Rebuild messages with the (possibly normalised) assistant content
    original_messages = get_messages(row)
    messages: list[dict] = []
    for msg in original_messages:
        if msg.get("role") == "assistant":
            messages.append({"role": "assistant", "content": target_json})
        else:
            messages.append(msg)

    # Format as text
    if tokenizer is not None:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception as e:
            logger.warning("apply_chat_template failed (%s) — using simple template", e)
            text = _simple_format(messages)
    else:
        text = _simple_format(messages)

    # Extract key meta fields for downstream evaluation / error analysis.
    # Keeping salted_id, prompt_version, teacher_model_id lets you later
    # cross-reference predictions with the original teacher and prompt.
    meta = row.get("meta") or {}
    return {
        "sample_id":              row.get("sample_id", ""),
        "call_type":              call_type,
        "text":                   text,
        "target_json":            target_json,
        "messages":               messages,
        # ── meta passthrough ──
        "salted_id":              meta.get("salted_id", ""),
        "prompt_version_git_sha": meta.get("prompt_version_git_sha", ""),
        "teacher_model_id":       meta.get("teacher_model_id", ""),
    }


# ──────────────────────────────────────────────
# Batch formatter
# ──────────────────────────────────────────────

def build_sft_dataset(
    rows: list[dict],
    output_mode: OutputMode = "full",
    tokenizer=None,
) -> list[dict]:
    """
    Format all rows. Returns only rows that could be formatted.
    """
    formatted = []
    skipped = 0
    for row in rows:
        result = format_chat_example(row, output_mode=output_mode, tokenizer=tokenizer)
        if result is None:
            skipped += 1
        else:
            formatted.append(result)

    logger.info(
        "Formatted %d / %d rows  (skipped %d)  mode=%s",
        len(formatted), len(rows), skipped, output_mode,
    )
    return formatted
