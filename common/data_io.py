"""
data_io.py
──────────
Single entry-point for all row-level I/O.

All other modules receive rows from here, so the dict shape
is defined once and shared everywhere.

Row shape after load_jsonl():
{
    "messages": [...],          # original chat messages
    "meta": {
        "call_type": str,
        "salted_id": str,
        "prompt_version_git_sha": str,
        "teacher_model_id": str,
        "input_hash": str,
        "output_hash": str,
    },
    "sample_id": str,           # injected by load_jsonl
    "_raw_assistant": str,      # injected: raw assistant content string
    "_parsed_output": Any,      # injected: parsed JSON or None
    "_parse_error": str|None,   # injected: parse error message or None
    "decision": str,            # added by validation: accepted/noisy/quarantine
    "audit": dict,              # added by validation
}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .utils import (
    contains_placeholder,
    dumps,
    get_logger,
    make_sample_id,
    safe_loads,
)

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Core I/O
# ──────────────────────────────────────────────

def load_jsonl(path: str | Path) -> list[dict]:
    """
    Load a JSONL file.
    Injects sample_id, _raw_assistant, _parsed_output, _parse_error
    into every row so downstream modules don't re-parse.
    """
    path = Path(path)
    rows: list[dict] = []
    skipped = 0

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Line %d: JSON decode error — %s", lineno, e)
                skipped += 1
                continue

            _inject_sample_id(row)
            _inject_parsed_output(row)
            rows.append(row)

    logger.info("Loaded %d rows from %s  (skipped %d malformed lines)", len(rows), path, skipped)
    return rows


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    """Write rows to a JSONL file (UTF-8, ensure_ascii=False)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(dumps(row) + "\n")
    logger.info("Wrote %d rows → %s", len(rows), path)


# ──────────────────────────────────────────────
# Injection helpers  (called inside load_jsonl)
# ──────────────────────────────────────────────

def _inject_sample_id(row: dict) -> None:
    meta = row.get("meta") or {}
    row["sample_id"] = make_sample_id(
        salted_id=meta.get("salted_id", ""),
        call_type=meta.get("call_type", ""),
        prompt_version_git_sha=meta.get("prompt_version_git_sha", ""),
        teacher_model_id=meta.get("teacher_model_id", ""),
        input_hash=meta.get("input_hash", ""),
        output_hash=meta.get("output_hash", ""),
    )


def _inject_parsed_output(row: dict) -> None:
    raw = _extract_assistant_content(row)
    row["_raw_assistant"] = raw or ""
    if raw:
        parsed, err = safe_loads(raw)
    else:
        parsed, err = None, "empty_assistant_content"
    row["_parsed_output"] = parsed
    row["_parse_error"] = err


# ──────────────────────────────────────────────
# Public helpers
# ──────────────────────────────────────────────

def get_call_type(row: dict) -> str | None:
    return (row.get("meta") or {}).get("call_type")


def get_salted_id(row: dict) -> str:
    return str((row.get("meta") or {}).get("salted_id", ""))


def get_messages(row: dict) -> list[dict]:
    return row.get("messages") or []


def get_system_content(row: dict) -> str:
    for msg in get_messages(row):
        if msg.get("role") == "system":
            return msg.get("content") or ""
    return ""


def get_user_content(row: dict) -> str:
    for msg in get_messages(row):
        if msg.get("role") == "user":
            return msg.get("content") or ""
    return ""


def _extract_assistant_content(row: dict) -> str | None:
    for msg in get_messages(row):
        if msg.get("role") == "assistant":
            return msg.get("content")
    return None


def parse_assistant_output(row: dict) -> tuple[Any, str | None]:
    """
    Return (parsed_object, error_string).
    Uses cached values injected at load time.
    """
    return row.get("_parsed_output"), row.get("_parse_error")


def normalize_assistant_json(parsed: Any, call_type: str) -> str:
    """
    Re-serialize parsed output with canonical key order.
    implicit_persona  → object with fixed key order
    explicit_persona  → list of objects with fixed key order
    """
    from .utils import IMPLICIT_KEY_ORDER, EXPLICIT_KEY_ORDER

    if call_type == "implicit_persona" and isinstance(parsed, dict):
        ordered = {k: parsed[k] for k in IMPLICIT_KEY_ORDER if k in parsed}
        ordered.update({k: v for k, v in parsed.items() if k not in IMPLICIT_KEY_ORDER})
        return dumps(ordered)

    if call_type == "explicit_persona" and isinstance(parsed, list):
        reordered = []
        for item in parsed:
            if isinstance(item, dict):
                ordered_item = {k: item[k] for k in EXPLICIT_KEY_ORDER if k in item}
                ordered_item.update({k: v for k, v in item.items()
                                     if k not in EXPLICIT_KEY_ORDER})
                reordered.append(ordered_item)
            else:
                reordered.append(item)
        return dumps(reordered)

    return dumps(parsed)
