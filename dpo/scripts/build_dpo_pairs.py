#!/usr/bin/env python
"""
Step 1: (chosen, rejected) 쌍 생성.

python scripts/build_dpo_pairs.py \
    --input outputs/kd/kd_accepted.jsonl \
    --output-dir artifacts \
    --model outputs/sft_27b
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Build DPO pairs")
    parser.add_argument("--input",          required=True)
    parser.add_argument("--output-dir",     default="artifacts")
    parser.add_argument("--model",          required=True, help="SFT checkpoint")
    parser.add_argument("--train-ratio",    type=float, default=0.95)
    parser.add_argument("--max-records",    type=int, default=0, help="0=all")
    parser.add_argument("--batch-size",     type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--seed",           type=int, default=42)
    args = parser.parse_args()

    from training.dpo.src.build_dpo_pairs import build_pairs
    build_pairs(
        input_path=args.input,
        output_dir=args.output_dir,
        model_path=args.model,
        train_ratio=args.train_ratio,
        max_records=args.max_records,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
    )


if __name__ == "__main__":
    main()
