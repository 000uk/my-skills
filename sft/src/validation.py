"""
validation.py
─────────────
All validation logic lives here.

Each row gets two new fields after assign_initial_decision():

    decision : "accepted" | "noisy" | "quarantine"
    audit    : {
        "rules": {rule_name: bool},   # True = passed
        "flags": [str],               # human-readable failure reasons
        "decision": str,              # same as top-level decision
        # ── reserved for future judge integration ──
        "judge_score": None,
        "judge_decision": None,
        "judge_flags": [],
        "multi_judge_scores": [],
        "multi_judge_decision": None,
    }

Adding a new rule:
  1. Write a _check_* function returning (bool, str|None)  → (passed, flag_message)
  2. Add it to the appropriate validate_* function below.
  3. The decision logic in assign_initial_decision() picks up the new flag automatically.
"""
from __future__ import annotations

from typing import Any

from training.common.data_io import (
    get_call_type,
    get_system_content,
    get_user_content,
    parse_assistant_output,
)
from training.common.utils import (
    CALL_TYPES,
    EXPLICIT_REQUIRED_KEYS,
    HARD_ASSERTION_PATTERNS,
    IMPLICIT_REQUIRED_KEYS,
    contains_placeholder,
    get_logger,
)

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Decision thresholds  (easy to tune later)
# ──────────────────────────────────────────────

# Rules whose failure forces quarantine regardless of other rules
QUARANTINE_RULES: set[str] = {
    "no_placeholder_system",
    "no_placeholder_assistant",
    "not_role_confused",
    "call_type_valid",
}

# Rules whose failure forces quarantine for explicit only
EXPLICIT_QUARANTINE_RULES: set[str] = {
    "no_placeholder_system",
    "no_placeholder_assistant",
}


# ──────────────────────────────────────────────
# Low-level check primitives
# Each returns (passed: bool, flag: str | None)
# ──────────────────────────────────────────────

def _check_call_type(row: dict) -> tuple[bool, str | None]:
    ct = get_call_type(row)
    if ct in CALL_TYPES:
        return True, None
    return False, f"unknown_call_type:{ct!r}"


def _check_messages_exist(row: dict) -> tuple[bool, str | None]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, "messages_missing_or_too_short"
    return True, None


def _check_assistant_present(row: dict) -> tuple[bool, str | None]:
    raw = row.get("_raw_assistant", "")
    if not raw or not raw.strip():
        return False, "empty_assistant_content"
    return True, None


def _check_json_parseable(row: dict) -> tuple[bool, str | None]:
    _, err = parse_assistant_output(row)
    if err:
        return False, f"json_parse_error:{err[:120]}"
    return True, None


def _check_no_truncation(row: dict) -> tuple[bool, str | None]:
    raw = row.get("_raw_assistant", "")
    stripped = raw.rstrip()
    # Simple heuristic: truncated JSON doesn't end with } or ]
    if stripped and stripped[-1] not in ("}", "]", '"'):
        return False, "possible_truncation"
    return True, None


def _check_no_placeholder_system(row: dict) -> tuple[bool, str | None]:
    if contains_placeholder(get_system_content(row)):
        return False, "placeholder_in_system_prompt"
    return True, None


def _check_no_placeholder_assistant(row: dict) -> tuple[bool, str | None]:
    if contains_placeholder(row.get("_raw_assistant", "")):
        return False, "placeholder_in_assistant_output"
    return True, None


def _check_not_role_confused(row: dict) -> tuple[bool, str | None]:
    """Assistant content should not start with 'User:' or 'Human:' patterns."""
    raw = (row.get("_raw_assistant") or "").lstrip()
    if raw.lower().startswith(("user:", "human:", "system:")):
        return False, "role_confusion_in_assistant"
    return True, None


def _check_no_prompt_leakage(row: dict) -> tuple[bool, str | None]:
    """Assistant content should not repeat the system instruction verbatim."""
    sys_content = get_system_content(row)
    raw = row.get("_raw_assistant", "")
    if sys_content and len(sys_content) > 40:
        # Check if first 40 chars of system appear in assistant
        snippet = sys_content[:40].strip()
        if snippet and snippet in raw:
            return False, "prompt_leakage_detected"
    return True, None


# ──────────────────────────────────────────────
# Common validation  (both call_types)
# ──────────────────────────────────────────────

def validate_common(row: dict) -> dict[str, Any]:
    """
    Returns a partial audit dict with common rule results.
    """
    checks = [
        ("call_type_valid",           _check_call_type),
        ("messages_exist",            _check_messages_exist),
        ("assistant_present",         _check_assistant_present),
        ("json_parseable",            _check_json_parseable),
        ("no_truncation",             _check_no_truncation),
        ("no_placeholder_system",     _check_no_placeholder_system),
        ("no_placeholder_assistant",  _check_no_placeholder_assistant),
        ("not_role_confused",         _check_not_role_confused),
        ("no_prompt_leakage",         _check_no_prompt_leakage),
    ]
    rules: dict[str, bool] = {}
    flags: list[str] = []
    for name, fn in checks:
        passed, flag = fn(row)
        rules[name] = passed
        if flag:
            flags.append(flag)
    return {"rules": rules, "flags": flags}


# ──────────────────────────────────────────────
# implicit_persona-specific validation
# ──────────────────────────────────────────────

def _check_implicit_is_object(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, dict):
        return False, f"implicit_output_not_object:type={type(parsed).__name__}"
    return True, None


def _check_implicit_required_keys(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, dict):
        return False, "implicit_required_keys:not_a_dict"
    missing = IMPLICIT_REQUIRED_KEYS - set(parsed.keys())
    if missing:
        return False, f"missing_keys:{sorted(missing)}"
    return True, None


def _check_implicit_fields_nonempty(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, dict):
        return False, None
    empty = [k for k in IMPLICIT_REQUIRED_KEYS
             if not str(parsed.get(k, "")).strip()]
    if empty:
        return False, f"empty_fields:{sorted(empty)}"
    return True, None


def _check_implicit_no_hard_assertion(parsed: Any) -> tuple[bool, str | None]:
    """
    Flag persona strings that use definitive assertion language.
    Uses HARD_ASSERTION_PATTERNS from utils.py (shared with error_buckets.py).
    """
    if not isinstance(parsed, dict):
        return True, None
    persona = str(parsed.get("페르소나", ""))
    for p in HARD_ASSERTION_PATTERNS:
        if p in persona:
            return False, f"possible_over_assertion:pattern={p!r}"
    return True, None


def validate_implicit(parsed: Any) -> dict[str, Any]:
    checks = [
        ("implicit_is_object",        lambda p: _check_implicit_is_object(p)),
        ("implicit_required_keys",    lambda p: _check_implicit_required_keys(p)),
        ("implicit_fields_nonempty",  lambda p: _check_implicit_fields_nonempty(p)),
        ("implicit_no_hard_assertion",lambda p: _check_implicit_no_hard_assertion(p)),
    ]
    rules: dict[str, bool] = {}
    flags: list[str] = []
    for name, fn in checks:
        passed, flag = fn(parsed)
        rules[name] = passed
        if flag:
            flags.append(flag)
    return {"rules": rules, "flags": flags}


# ──────────────────────────────────────────────
# explicit_persona-specific validation
# ──────────────────────────────────────────────

def _check_explicit_is_list(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, list):
        return False, f"explicit_output_not_list:type={type(parsed).__name__}"
    return True, None


def _check_explicit_list_nonempty(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, list):
        return False, None
    if len(parsed) == 0:
        return False, "explicit_list_empty"
    return True, None


def _check_explicit_items_are_objects(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, list):
        return False, None
    bad = [i for i, item in enumerate(parsed) if not isinstance(item, dict)]
    if bad:
        return False, f"explicit_items_not_object:indices={bad}"
    return True, None


def _check_explicit_required_keys_all(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, list):
        return False, None
    problems = []
    for i, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        missing = EXPLICIT_REQUIRED_KEYS - set(item.keys())
        if missing:
            problems.append(f"item[{i}]_missing:{sorted(missing)}")
    if problems:
        return False, "; ".join(problems)
    return True, None


def _check_explicit_user_info_nonempty(parsed: Any) -> tuple[bool, str | None]:
    if not isinstance(parsed, list):
        return False, None
    empty_indices = []
    for i, item in enumerate(parsed):
        if isinstance(item, dict) and not str(item.get("User_Info", "")).strip():
            empty_indices.append(i)
    if empty_indices:
        return False, f"empty_User_Info:indices={empty_indices}"
    return True, None


def validate_explicit(parsed: Any) -> dict[str, Any]:
    checks = [
        ("explicit_is_list",              lambda p: _check_explicit_is_list(p)),
        ("explicit_list_nonempty",        lambda p: _check_explicit_list_nonempty(p)),
        ("explicit_items_are_objects",    lambda p: _check_explicit_items_are_objects(p)),
        ("explicit_required_keys",        lambda p: _check_explicit_required_keys_all(p)),
        ("explicit_user_info_nonempty",   lambda p: _check_explicit_user_info_nonempty(p)),
    ]
    rules: dict[str, bool] = {}
    flags: list[str] = []
    for name, fn in checks:
        passed, flag = fn(parsed)
        rules[name] = passed
        if flag:
            flags.append(flag)
    return {"rules": rules, "flags": flags}


# ──────────────────────────────────────────────
# Decision assignment
# ──────────────────────────────────────────────

def _compute_decision(
    common_rules: dict[str, bool],
    common_flags: list[str],
    type_rules: dict[str, bool],
    type_flags: list[str],
    call_type: str,
) -> str:
    all_flags = common_flags + type_flags
    all_rules = {**common_rules, **type_rules}

    # Quarantine conditions (any single failure is enough)
    quarantine_triggers = QUARANTINE_RULES.copy()
    if call_type == "explicit_persona":
        quarantine_triggers |= EXPLICIT_QUARANTINE_RULES

    for rule in quarantine_triggers:
        if rule in all_rules and not all_rules[rule]:
            return "quarantine"

    # Noisy: any remaining rule failure
    if any(not v for v in all_rules.values()):
        return "noisy"

    return "accepted"


def assign_initial_decision(row: dict) -> dict:
    """
    Mutates row in-place:
    - row["decision"]  ← "accepted" | "noisy" | "quarantine"
    - row["audit"]     ← structured audit dict

    The audit dict has reserved slots for judge scores so they can
    be merged later without changing the schema.
    """
    call_type = get_call_type(row) or "unknown"
    parsed, _ = parse_assistant_output(row)

    common_audit = validate_common(row)

    if call_type == "implicit_persona":
        type_audit = validate_implicit(parsed)
    elif call_type == "explicit_persona":
        type_audit = validate_explicit(parsed)
    else:
        type_audit = {"rules": {"call_type_valid": False},
                      "flags": [f"unrecognised_call_type:{call_type}"]}

    decision = _compute_decision(
        common_audit["rules"], common_audit["flags"],
        type_audit["rules"],   type_audit["flags"],
        call_type,
    )

    row["decision"] = decision
    row["audit"] = {
        "rules":  {**common_audit["rules"], **type_audit["rules"]},
        "flags":  common_audit["flags"] + type_audit["flags"],
        "decision": decision,
        # ── reserved: fill these when you attach a judge ──
        "judge_score":           None,
        "judge_decision":        None,
        "judge_flags":           [],
        "multi_judge_scores":    [],
        "multi_judge_decision":  None,
    }
    return row


# ──────────────────────────────────────────────
# Batch helper
# ──────────────────────────────────────────────

def run_validation(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Returns (accepted, noisy, quarantine) lists.
    Mutates rows in-place (adds decision + audit).
    """
    accepted, noisy, quarantine = [], [], []
    for row in rows:
        assign_initial_decision(row)
        bucket = row["decision"]
        if bucket == "accepted":
            accepted.append(row)
        elif bucket == "noisy":
            noisy.append(row)
        else:
            quarantine.append(row)

    logger.info(
        "Validation complete — accepted=%d  noisy=%d  quarantine=%d  total=%d",
        len(accepted), len(noisy), len(quarantine), len(rows),
    )
    return accepted, noisy, quarantine
