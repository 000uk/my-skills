#!/usr/bin/env python
"""
Phase 2: Train / validation / test split.

Usage:
    python scripts/run_phase2_split.py --input artifacts/accepted.jsonl --out_dir artifacts
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.data_io import load_jsonl, write_jsonl
from training.common.splitting import build_split_summary, smart_split
from training.common.utils import ensure_dir, get_logger

logger = get_logger("phase2")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: train/valid/test split")
    parser.add_argument("--input",       required=True, help="Accepted JSONL file")
    parser.add_argument("--out_dir",     default="artifacts")
    parser.add_argument("--train_ratio", type=float, default=0.80)
    parser.add_argument("--val_ratio",   type=float, default=0.10)
    parser.add_argument("--test_ratio",  type=float, default=0.10)
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)

    logger.info("Loading %s", args.input)
    rows = load_jsonl(args.input)

    train, val, test = smart_split(
        rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val,   out_dir / "valid.jsonl")
    write_jsonl(test,  out_dir / "test.jsonl")

    summary = build_split_summary(train, val, test)
    summary_path = out_dir / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n── Phase 2 complete ──────────────────────────")
    for split_name, stats in summary.items():
        print(f"  {split_name:6s} : {stats['n_rows']} rows  "
              f"({stats['n_unique_users']} users)  {stats['call_type_dist']}")
    print(f"  summary : {summary_path}")


if __name__ == "__main__":
    main()
