#!/usr/bin/env python
"""
Phase 1: Dataset loading and lightweight filtering.

Usage:
    python scripts/run_phase1_filter.py --input data/raw.jsonl --out_dir artifacts
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.data_io import get_call_type, load_jsonl, write_jsonl
from training.common.utils import ensure_dir, get_logger
from training.sft.src.validation import run_validation

logger = get_logger("phase1")


def _top_flags(rows, n=20):
    counter: Counter = Counter()
    for row in rows:
        for flag in (row.get("audit") or {}).get("flags", []):
            counter[flag] += 1
    return dict(counter.most_common(n))


def main():
    parser = argparse.ArgumentParser(description="Phase 1: filter raw JSONL")
    parser.add_argument("--input",   required=True, help="Path to raw JSONL file")
    parser.add_argument("--out_dir", default="artifacts", help="Output directory")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)

    logger.info("Loading %s", args.input)
    rows = load_jsonl(args.input)
    logger.info("Total rows loaded: %d", len(rows))

    accepted, noisy, quarantine = run_validation(rows)

    write_jsonl(accepted,   out_dir / "accepted.jsonl")
    write_jsonl(noisy,      out_dir / "noisy.jsonl")
    write_jsonl(quarantine, out_dir / "quarantine.jsonl")

    def bucket_dist(bucket_rows):
        return dict(Counter(get_call_type(r) or "unknown" for r in bucket_rows))

    summary = {
        "total":           len(rows),
        "accepted":        len(accepted),
        "noisy":           len(noisy),
        "quarantine":      len(quarantine),
        "accepted_dist":   bucket_dist(accepted),
        "noisy_dist":      bucket_dist(noisy),
        "quarantine_dist": bucket_dist(quarantine),
        "top_flags":       _top_flags(accepted + noisy + quarantine, n=20),
    }
    summary_path = out_dir / "audit_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("Audit summary → %s", summary_path)

    print("\n── Phase 1 complete ──────────────────────────")
    print(f"  total      : {summary['total']}")
    print(f"  accepted   : {summary['accepted']}  {summary['accepted_dist']}")
    print(f"  noisy      : {summary['noisy']}  {summary['noisy_dist']}")
    print(f"  quarantine : {summary['quarantine']}  {summary['quarantine_dist']}")
    print(f"  summary    : {summary_path}")


if __name__ == "__main__":
    main()
