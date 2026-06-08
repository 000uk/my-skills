"""
rewards.py
──────────
GRPO용 reward 함수 모음.

모든 함수 시그니처:
    fn(completions, prompts, batch_metadata, **kwargs) -> list[float]

batch_metadata[i] 구조 (train_grpo.py에서 전달):
    {
        "call_type": "implicit_persona" | "explicit_persona",
        "salted_id": "...",
        "annotation": {
            "phase1b": {"key_signals": [...], ...},  # source_path로 접근
            "phase2":  {...},
            ...
        }
    }

어떤 phase 데이터를 쓸지는 config의 source_path로 결정:
    reward.signal_coverage.source_path: "annotation.phase1b.key_signals"
    → phase2로 바꾸려면 config만 수정:
    reward.signal_coverage.source_path: "annotation.phase2.key_signals"

핵심 원칙:
- 모든 reward는 completion을 직접 평가
- annotation score 자체는 group-relative advantage에서 상쇄됨 →
  annotation은 completion 검사용 reference/constraint/evidence로만 사용
- implicit_persona 출력: dict
- explicit_persona 출력: list of dicts
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.utils import (
    EXPLICIT_REQUIRED_KEYS,
    HARD_ASSERTION_PATTERNS,
    IMPLICIT_REQUIRED_KEYS,
    contains_placeholder,
    get_by_path,
)


# ──────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────

def _parse_json(text: str):
    """JSON 블록 추출 후 파싱. 실패 시 None."""
    clean = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]+?)```", clean)
    if m:
        clean = m.group(1).strip()
    try:
        return json.loads(clean)
    except (json.JSONDecodeError, ValueError):
        return None


def _get_call_type(meta: dict) -> str:
    return (meta or {}).get("call_type", "implicit_persona")


def _signal_to_text(sig) -> str:
    """key_signals 원소가 dict이든 str이든 텍스트로 변환."""
    if isinstance(sig, str):
        return sig
    if isinstance(sig, dict):
        for key in ("value", "text", "signal", "keyword", "name"):
            val = sig.get(key)
            if val:
                return str(val)
    return ""


# ──────────────────────────────────────────────
# 1. Format reward — implicit: dict / explicit: list of dicts
# ──────────────────────────────────────────────

def reward_format(
    completions: list[str],
    prompts: list[str],
    batch_metadata: list[dict],
    **kwargs,
) -> list[float]:
    """
    JSON 파싱 가능 여부 + required key 포함 비율.
    - implicit_persona: dict, IMPLICIT_REQUIRED_KEYS
    - explicit_persona: list of dicts, EXPLICIT_REQUIRED_KEYS
    """
    scores = []
    for text, meta in zip(completions, batch_metadata):
        call_type = _get_call_type(meta)
        obj = _parse_json(text)

        if obj is None:
            scores.append(0.0)
            continue

        if call_type == "explicit_persona":
            if not isinstance(obj, list) or not obj:
                scores.append(0.0)
                continue
            valid_items = sum(
                1 for item in obj
                if isinstance(item, dict)
                and all(k in item for k in EXPLICIT_REQUIRED_KEYS)
            )
            scores.append(valid_items / len(obj))

        else:  # implicit_persona
            if not isinstance(obj, dict):
                scores.append(0.2)
                continue
            keys_present = sum(1 for k in IMPLICIT_REQUIRED_KEYS if k in obj)
            key_score = keys_present / len(IMPLICIT_REQUIRED_KEYS) if IMPLICIT_REQUIRED_KEYS else 1.0
            scores.append(0.4 + 0.6 * key_score)

    return scores


# ──────────────────────────────────────────────
# 2. Length reward
# ──────────────────────────────────────────────

def reward_length(
    completions: list[str],
    prompts: list[str],
    batch_metadata: list[dict],
    min_length: int = 50,
    max_length: int = 800,
    **kwargs,
) -> list[float]:
    scores = []
    for text in completions:
        n = len(text.strip())
        if n < min_length:
            scores.append(n / min_length * 0.5)
        elif n > max_length:
            scores.append(max(0.0, max_length / n))
        else:
            scores.append(1.0)
    return scores


# ──────────────────────────────────────────────
# 3. Consistency reward
# ──────────────────────────────────────────────

def reward_consistency(
    completions: list[str],
    prompts: list[str],
    batch_metadata: list[dict],
    **kwargs,
) -> list[float]:
    """hard assertion / placeholder 페널티, 빈 필드 감점."""
    scores = []
    for text, meta in zip(completions, batch_metadata):
        call_type = _get_call_type(meta)
        score = 1.0

        if contains_placeholder(text):
            score -= 0.5

        for pattern in HARD_ASSERTION_PATTERNS:
            if pattern in text:
                score -= 0.3
                break

        obj = _parse_json(text)
        if obj is not None:
            if call_type == "explicit_persona":
                items = obj if isinstance(obj, list) else [obj]
                for item in items:
                    if isinstance(item, dict):
                        empty = sum(1 for k in EXPLICIT_REQUIRED_KEYS
                                    if not str(item.get(k, "")).strip())
                        score -= 0.15 * empty
            else:
                if isinstance(obj, dict):
                    empty = sum(1 for k in IMPLICIT_REQUIRED_KEYS
                                if not str(obj.get(k, "")).strip())
                    score -= 0.2 * empty

        scores.append(max(0.0, min(1.0, score)))

    return scores


# ──────────────────────────────────────────────
# 4. Signal coverage — source_path로 어떤 phase든 접근
# ──────────────────────────────────────────────

def reward_signal_coverage(
    completions: list[str],
    prompts: list[str],
    batch_metadata: list[dict],
    source_path: str = "annotation.phase1b.key_signals",
    **kwargs,
) -> list[float]:
    """
    source_path의 key_signals가 completion에 반영됐는지.

    config 예:
        reward.signal_coverage.source_path: "annotation.phase1b.key_signals"
        reward.signal_coverage.source_path: "annotation.phase2.key_signals"
    """
    scores = []
    for completion, prompt, meta in zip(completions, prompts, batch_metadata):
        key_signals = get_by_path(meta or {}, source_path, default=[])

        if not key_signals:
            # source_path가 틀렸거나 annotation이 없는 경우
            # 조용한 fallback 대신 0.0으로 명시 → 사용자가 config 오류를 인지할 수 있음
            scores.append(0.0)
            continue

        comp_lower = completion.lower()

        # dict/str 모두 처리
        signal_texts = [_signal_to_text(sig).lower() for sig in key_signals]
        signal_texts = [s for s in signal_texts if s]

        if not signal_texts:
            scores.append(0.0)
            continue

        covered = sum(1 for s in signal_texts if s in comp_lower)
        scores.append(covered / len(signal_texts))

    return scores


# ──────────────────────────────────────────────
# Composite reward
# ──────────────────────────────────────────────

def compute_rewards(
    completions: list[str],
    prompts: list[str],
    batch_metadata: list[dict],
    reward_cfg: dict,
) -> list[float]:
    n     = len(completions)
    total = [0.0] * n

    rule_cfg = reward_cfg.get("rule_based", {})
    if rule_cfg.get("enabled", True):
        fmt_w   = rule_cfg.get("format_weight", 0.4)
        len_w   = rule_cfg.get("length_weight", 0.2)
        cons_w  = rule_cfg.get("consistency_weight", 0.2)
        sig_w   = rule_cfg.get("signal_coverage_weight", 0.2)
        min_len = rule_cfg.get("min_length", 50)
        max_len = rule_cfg.get("max_length", 800)

        # signal_coverage source_path는 config에서 결정
        sig_cfg     = reward_cfg.get("signal_coverage", {})
        source_path = sig_cfg.get("source_path", "annotation.phase1b.key_signals")

        fmt  = reward_format(completions, prompts, batch_metadata)
        leng = reward_length(completions, prompts, batch_metadata, min_len, max_len)
        cons = reward_consistency(completions, prompts, batch_metadata)
        sig  = reward_signal_coverage(completions, prompts, batch_metadata, source_path=source_path)

        for i in range(n):
            total[i] += (
                fmt[i]  * fmt_w  +
                leng[i] * len_w  +
                cons[i] * cons_w +
                sig[i]  * sig_w
            )

    return total
