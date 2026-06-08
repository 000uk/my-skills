#!/usr/bin/env python
"""
GRPO 학습.

단일 GPU:
    python scripts/run_grpo.py --config configs/grpo_config_27b.yaml

멀티 GPU (권장):
    torchrun --nproc_per_node=2 scripts/run_grpo.py \
        --config configs/grpo_config_27b.yaml \
        --deepspeed ../sft/configs/deepspeed_zero2.json
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main():
    parser = argparse.ArgumentParser(description="GRPO training")
    parser.add_argument("--config",    required=True)
    parser.add_argument("--deepspeed", default=None)
    args = parser.parse_args()

    from training.grpo.src.train_grpo import train
    train(args.config, deepspeed_config=args.deepspeed)


if __name__ == "__main__":
    main()
