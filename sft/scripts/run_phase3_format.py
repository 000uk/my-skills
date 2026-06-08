#!/usr/bin/env python
"""
Phase 3: SFT formatting.

Usage:
    python scripts/run_phase3_format.py \
        --train  artifacts/train.jsonl \
        --valid  artifacts/valid.jsonl \
        --test   artifacts/test.jsonl  \
        --out_dir artifacts              \
        [--output_mode full|final_only]  \
        [--model_name_or_path <hf-id>]
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.common.data_io import load_jsonl, write_jsonl
from training.common.utils import ensure_dir, get_logger
from training.sft.src.formatting import build_sft_dataset

logger = get_logger("phase3")


def format_and_save(jsonl_path, output_path, output_mode, tokenizer=None):
    rows = load_jsonl(jsonl_path)
    formatted = build_sft_dataset(rows, output_mode=output_mode, tokenizer=tokenizer)
    write_jsonl(formatted, output_path)
    logger.info("  %s → %d rows → %s", jsonl_path, len(formatted), output_path)


def main():
    parser = argparse.ArgumentParser(description="Phase 3: SFT formatting")
    parser.add_argument("--train",   required=True)
    parser.add_argument("--valid",   required=True)
    parser.add_argument("--test",    required=True)
    parser.add_argument("--out_dir", default="artifacts")
    parser.add_argument("--output_mode", choices=["full", "final_only"], default="full")
    parser.add_argument("--model_name_or_path", default=None)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)

    tokenizer = None
    if args.model_name_or_path:
        from transformers import AutoTokenizer
        logger.info("Loading tokenizer from %s", args.model_name_or_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)

    print(f"\n── Phase 3: output_mode={args.output_mode} ─────────────────")
    format_and_save(args.train, out_dir / "sft_train.jsonl", args.output_mode, tokenizer)
    format_and_save(args.valid, out_dir / "sft_valid.jsonl", args.output_mode, tokenizer)
    format_and_save(args.test,  out_dir / "sft_test.jsonl",  args.output_mode, tokenizer)
    print(f"  Saved to {out_dir}/sft_{{train,valid,test}}.jsonl")


if __name__ == "__main__":
    main()
