"""
splitting.py
────────────
Train / validation / test split.

CRITICAL DESIGN: salted_id(사용자)를 전역 기준으로 먼저 분할합니다.

이전 방식(call_type별 분리 split)의 문제:
  - implicit_persona와 explicit_persona를 각각 독립 split하면
    같은 salted_id(사용자)가 implicit train + explicit test에
    동시에 들어갈 수 있습니다.
  - 이는 사용자 단위 leakage입니다.

현재 방식(전역 split):
  1. 전체 rows에서 unique salted_id 목록을 추출합니다.
  2. salted_id 목록을 전역으로 섞어 train/val/test 그룹에 할당합니다.
  3. 각 row는 자신의 salted_id가 속한 그룹으로 이동합니다.
  4. call_type 분포는 split 후 summary에서 확인합니다.

이 방식은 같은 사용자가 어떤 call_type으로 오든
반드시 동일한 split에 들어가도록 보장합니다.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .data_io import get_call_type, get_salted_id
from .utils import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Global salted_id group split  ← preferred
# ──────────────────────────────────────────────

def group_split_by_salted_id(
    rows: list[dict],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Split at the global salted_id (user) level — across ALL call_types.

    A user's rows always land in the same split regardless of call_type.
    This prevents the implicit-train / explicit-test leakage that occurs
    when call_types are split independently.

    Returns (train_rows, val_rows, test_rows).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    rng = random.Random(seed)

    # 1. Group rows by salted_id globally (all call_types together)
    user_groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        sid = get_salted_id(row)
        user_groups[sid].append(row)

    user_ids = list(user_groups.keys())
    rng.shuffle(user_ids)
    n = len(user_ids)

    n_test  = max(1, round(n * test_ratio))
    n_val   = max(1, round(n * val_ratio))
    n_train = n - n_test - n_val

    if n_train < 1:
        logger.warning(
            "Only %d unique salted_ids — cannot guarantee non-empty splits. "
            "All rows go to train.",
            n,
        )
        return list(rows), [], []

    # 2. Assign user groups to splits
    test_ids  = set(user_ids[:n_test])
    val_ids   = set(user_ids[n_test: n_test + n_val])
    train_ids = set(user_ids[n_test + n_val:])

    train_rows = [r for sid in user_ids[n_test + n_val:] for r in user_groups[sid]]
    val_rows   = [r for sid in user_ids[n_test: n_test + n_val] for r in user_groups[sid]]
    test_rows  = [r for sid in user_ids[:n_test] for r in user_groups[sid]]

    # 3. Log global counts
    logger.info(
        "Global split — users: train=%d  val=%d  test=%d  "
        "| rows: train=%d  val=%d  test=%d",
        len(train_ids), len(val_ids), len(test_ids),
        len(train_rows), len(val_rows), len(test_rows),
    )

    # 4. Log call_type distribution per split (for verification)
    for split_name, split_rows in [("train", train_rows), ("valid", val_rows), ("test", test_rows)]:
        ct_dist = dict(Counter(get_call_type(r) or "unknown" for r in split_rows))
        logger.info("  %-6s call_type dist: %s", split_name, ct_dist)

    logger.info(
        "Split totals — train=%d  valid=%d  test=%d",
        len(train_rows), len(val_rows), len(test_rows),
    )
    _check_leakage(train_rows, val_rows, test_rows)
    return train_rows, val_rows, test_rows


# ──────────────────────────────────────────────
# Fallback: row-level random split
# ──────────────────────────────────────────────

def fallback_random_split(
    rows: list[dict],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Use only when salted_id is absent in most rows.
    No leakage guarantee — use group_split_by_salted_id whenever possible.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, round(n * test_ratio))
    n_val  = max(1, round(n * val_ratio))

    test_rows  = shuffled[:n_test]
    val_rows   = shuffled[n_test: n_test + n_val]
    train_rows = shuffled[n_test + n_val:]

    logger.warning("Used row-level fallback split — no salted_id leakage protection.")
    logger.info("Split totals — train=%d  valid=%d  test=%d",
                len(train_rows), len(val_rows), len(test_rows))
    return train_rows, val_rows, test_rows


# ──────────────────────────────────────────────
# Auto-dispatch
# ──────────────────────────────────────────────

def smart_split(
    rows: list[dict],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Use global salted_id group split if salted_id is present in ≥90% of rows,
    otherwise fall back to random row-level split.
    """
    has_id = sum(1 for r in rows if get_salted_id(r))
    frac = has_id / max(len(rows), 1)
    if frac >= 0.90:
        return group_split_by_salted_id(rows, train_ratio, val_ratio, test_ratio, seed)
    logger.warning(
        "Only %.1f%% of rows have salted_id — using fallback random split.", frac * 100
    )
    return fallback_random_split(rows, train_ratio, val_ratio, test_ratio, seed)


# ──────────────────────────────────────────────
# Leakage check
# ──────────────────────────────────────────────

def _check_leakage(
    train: list[dict],
    val: list[dict],
    test: list[dict],
) -> None:
    train_ids = {get_salted_id(r) for r in train if get_salted_id(r)}
    val_ids   = {get_salted_id(r) for r in val   if get_salted_id(r)}
    test_ids  = {get_salted_id(r) for r in test  if get_salted_id(r)}

    pairs = [
        (train_ids & val_ids,  "train∩val"),
        (train_ids & test_ids, "train∩test"),
        (val_ids   & test_ids, "val∩test"),
    ]
    leaked = False
    for overlap, label in pairs:
        if overlap:
            logger.error(
                "LEAKAGE — %d salted_ids in %s: %s",
                len(overlap), label, sorted(overlap)[:5],
            )
            leaked = True
        else:
            logger.info("Leakage check OK: %s", label)

    if leaked:
        raise RuntimeError(
            "salted_id leakage detected in split — "
            "same user appears in multiple splits. Aborting."
        )


# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────

def build_split_summary(
    train: list[dict],
    val: list[dict],
    test: list[dict],
) -> dict:
    """
    Returns a summary dict for each split.
    call_type_dist shows the distribution AFTER the global split —
    use this to verify that call_types are reasonably distributed.
    """
    def _stats(rows: list[dict]) -> dict:
        ct_counter = Counter(get_call_type(r) or "unknown" for r in rows)
        n_unique_users = len({get_salted_id(r) for r in rows if get_salted_id(r)})
        return {
            "n_rows":         len(rows),
            "n_unique_users": n_unique_users,
            "call_type_dist": dict(ct_counter),
        }

    return {
        "train": _stats(train),
        "valid": _stats(val),
        "test":  _stats(test),
    }
