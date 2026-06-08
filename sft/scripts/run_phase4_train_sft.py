#!/usr/bin/env python
"""
Phase 4: SFT training.

단일 GPU:
    python scripts/run_phase4_train_sft.py --config configs/sft_config_27b.yaml

멀티 GPU (권장 — A100 × 2):
    torchrun --nproc_per_node=2 scripts/run_phase4_train_sft.py \
        --config configs/sft_config_27b.yaml \
        --deepspeed configs/deepspeed_zero2.json
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Phase 4: SFT training")
    parser.add_argument("--config", required=True, help="Path to sft_config yaml")
    parser.add_argument("--deepspeed", default=None, help="Path to deepspeed config json")
    args = parser.parse_args()

    from training.sft.src.train_sft import train
    train(args.config, deepspeed_config=args.deepspeed)


if __name__ == "__main__":
    main()
