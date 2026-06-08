"""
utils.py
────────
Lowest-level helpers shared across all pipeline modules.
Nothing here should import from other src modules.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ──────────────────────────────────────────────
# JSON helpers  (ensure_ascii=False 고정)
# ──────────────────────────────────────────────

def dumps(obj: Any, indent: int | None = None) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent)


def loads(s: str) -> Any:
    return json.loads(s)


def safe_loads(s: str) -> tuple[Any, str | None]:
    """Return (parsed, None) on success, (None, error_msg) on failure."""
    try:
        return json.loads(s), None
    except Exception as e:
        return None, str(e)


# ──────────────────────────────────────────────
# Hashing
# ──────────────────────────────────────────────

def stable_hash(text: str, length: int = 16) -> str:
    """Deterministic short hex digest."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def make_sample_id(
    salted_id: str,
    call_type: str,
    prompt_version_git_sha: str,
    teacher_model_id: str,
    input_hash: str,
    output_hash: str,
) -> str:
    """
    Row-level unique ID from 6 meta fields.
    salted_id alone is user-level and MUST NOT be used as sample ID.
    """
    raw = "|".join([
        salted_id or "",
        call_type or "",
        prompt_version_git_sha or "",
        teacher_model_id or "",
        input_hash or "",
        output_hash or "",
    ])
    return stable_hash(raw, length=32)


# ──────────────────────────────────────────────
# Schema constants
# ──────────────────────────────────────────────

CALL_TYPES = {"implicit_persona", "explicit_persona"}

# Required keys per call_type
IMPLICIT_REQUIRED_KEYS: set[str] = {"추출근거", "페르소나"}
EXPLICIT_REQUIRED_KEYS: set[str] = {"User_Vocabulary", "Reference", "Rationale", "User_Info"}

# Canonical key order for JSON normalisation
IMPLICIT_KEY_ORDER: list[str] = ["추출근거", "페르소나"]
EXPLICIT_KEY_ORDER: list[str] = ["User_Vocabulary", "Reference", "Rationale", "User_Info"]

# ──────────────────────────────────────────────
# Placeholder detection
# ──────────────────────────────────────────────

# Patterns that indicate an unrendered template variable.
# Add more as discovered.
PLACEHOLDER_PATTERNS: list[re.Pattern] = [
    re.compile(r"\{\{.*?\}\}"),                           # {{variable}}
    re.compile(r"\{[A-Z_]{3,}\}"),                        # {SOME_VAR}
    re.compile(r"<placeholder>", re.I),               # <placeholder>
    re.compile(r"\[INSERT", re.I),                        # [INSERT ...]
    re.compile(r"__[A-Z_]+__"),                        # __PLACEHOLDER__
    re.compile(r"PLACEHOLDER", re.I),                  # bare word
    # ── Observed real-world unrendered template strings ──
    re.compile(r"system prompt unavailable", re.I),   # broken system inject
    re.compile(r"prompt unavailable", re.I),          # broken prompt inject
    re.compile(r"install pyyaml", re.I),              # config load error leaked
    re.compile(r"explicit_prompts/prompt_format", re.I),  # raw path leaked
]


def contains_placeholder(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return any(p.search(text) for p in PLACEHOLDER_PATTERNS)


# ──────────────────────────────────────────────
# Over-inference: hard assertion patterns
# ──────────────────────────────────────────────
# Shared by validation.py and error_buckets.py.
# "이 있다" is intentionally EXCLUDED — it also matches legitimate
# conservative phrasing like "관심을 보이는 경향이 있다".
# Add patterns here when new over-assertion forms are discovered.
HARD_ASSERTION_PATTERNS: list[str] = [
    "을 소유", "를 소유",
    "을 가진", "를 가진",
    "반려견을 키운다", "반려묘를 키운다",
    "강아지를 키운다", "고양이를 키운다",
    "반려인이다", "직장인이다", "기혼자이다", "미혼이다",
]


# ──────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ──────────────────────────────────────────────
# Annotation path helpers
# ──────────────────────────────────────────────

def get_by_path(obj: dict, path: str, default=None):
    """
    dot path로 nested dict 값을 읽음.

    예:
        get_by_path(meta, "annotation.phase1b.key_signals")
        get_by_path(meta, "annotation.phase2.key_signals")
    """
    cur = obj
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def get_annotation(meta: dict, phase: str, default=None):
    """
    meta["annotation"][phase] 를 반환.
    phase = "phase1b" | "phase2" | "phase3" 등

    예:
        get_annotation(meta, "phase1b")
    """
    return (meta.get("annotation") or {}).get(phase, default)
