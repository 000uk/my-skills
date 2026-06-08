"""
train_grpo.py
─────────────
GRPO (Group Relative Policy Optimization) 학습.

on-policy: 매 스텝 student가 G개 response 생성 → reward 계산 → 업데이트.

단일 GPU:
    python scripts/run_grpo.py --config configs/grpo_config_27b.yaml

멀티 GPU:
    torchrun --nproc_per_node=2 scripts/run_grpo.py \
        --config configs/grpo_config_27b.yaml \
        --deepspeed ../sft/configs/deepspeed_zero2.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

# training/ 루트를 path에 추가해 common 패키지 접근
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from training.common.data_io import get_messages
from training.common.utils import get_logger

logger = get_logger(__name__)


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompt_jsonl(path: str) -> list[dict]:
    """prompt 필드만 있으면 됨. annotation 있으면 reward에 자동 활용."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(row: dict, tokenizer) -> str:
    """messages에서 assistant 제외한 prompt 생성."""
    messages = row.get("messages", [])
    prompt_msgs = [m for m in messages if m.get("role") != "assistant"]
    if not prompt_msgs:
        # 이미 포맷된 경우
        return row.get("prompt", "")
    return tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )


def train(config_path: str | Path, deepspeed_config: str | None = None) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from .rewards import compute_rewards

    cfg = load_config(config_path)

    model_name   = cfg["model_name_or_path"]
    train_path   = cfg["data"]["train"]
    valid_path   = cfg["data"]["valid"]
    output_dir   = cfg["training"]["output_dir"]
    grpo_cfg     = cfg.get("grpo", {})
    reward_cfg   = cfg.get("reward", {})
    lora_cfg     = cfg.get("lora", {})
    lora_enabled = lora_cfg.get("enabled", True)
    use_bf16     = cfg["training"].get("bf16", True)
    grad_ckpt    = cfg["training"].get("gradient_checkpointing", True)
    t            = cfg["training"]

    # ── Tokenizer ──────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ── Model ──────────────────────────────────
    use_deepspeed = deepspeed_config is not None or os.environ.get("ACCELERATE_USE_DEEPSPEED")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map=None if use_deepspeed else "auto",
        trust_remote_code=True,
    )

    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # ── LoRA ───────────────────────────────────
    if lora_enabled:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get("r", 32),
            lora_alpha=lora_cfg.get("lora_alpha", 64),
            target_modules=lora_cfg.get("target_modules", [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            bias=lora_cfg.get("bias", "none"),
            inference_mode=False,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # ── Dataset ────────────────────────────────
    print(f"Loading train: {train_path}")
    train_rows = load_prompt_jsonl(train_path)
    print(f"Loading valid: {valid_path}")
    valid_rows = load_prompt_jsonl(valid_path)
    print(f"Train: {len(train_rows):,}  Valid: {len(valid_rows):,}")

    def make_dataset(rows):
        prompts = []
        metadata = []
        for row in rows:
            prompt = build_prompt(row, tokenizer)
            prompts.append(prompt)
            # annotation 전체를 넘김 → reward에서 source_path로 어떤 phase든 접근 가능
            meta = dict(row.get("meta") or {})
            meta["annotation"] = row.get("annotation") or {}
            metadata.append(meta)
        return Dataset.from_dict({"prompt": prompts, "metadata": metadata})

    train_dataset = make_dataset(train_rows)
    valid_dataset = make_dataset(valid_rows)

    # ── Reward function ────────────────────────
    # GRPOTrainer가 호출하는 reward_fn 시그니처:
    #   fn(completions, prompts=..., **kwargs) -> list[float]
    def reward_fn(completions: list[str], prompts: list[str], metadata: list[dict], **kwargs):
        return compute_rewards(
            completions=completions,
            prompts=prompts,
            batch_metadata=metadata,
            reward_cfg=reward_cfg,
        )

    # ── GRPOConfig ─────────────────────────────
    grpo_training_args = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=t.get("num_train_epochs", 1),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 16),
        gradient_checkpointing=grad_ckpt,
        learning_rate=float(t.get("learning_rate", 1e-5)),
        bf16=use_bf16,
        save_strategy=t.get("save_strategy", "steps"),
        save_steps=t.get("save_steps", 100),
        save_total_limit=t.get("save_total_limit", 3),
        warmup_ratio=float(t.get("warmup_ratio", 0.03)),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        logging_steps=t.get("logging_steps", 10),
        dataloader_num_workers=t.get("dataloader_num_workers", 2),
        report_to=t.get("report_to", "none"),
        run_name=t.get("run_name", "grpo_27b"),
        deepspeed=deepspeed_config,
        # GRPO 전용
        num_generations=grpo_cfg.get("num_generations", 8),
        beta=grpo_cfg.get("beta", 0.01),
        max_prompt_length=cfg["data"].get("max_prompt_length", 1024),
        max_completion_length=cfg["data"].get("max_completion_length", 512),
        temperature=grpo_cfg.get("temperature", 0.7),
        top_p=grpo_cfg.get("top_p", 0.9),
    )

    # ── GRPOTrainer ────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        args=grpo_training_args,
        reward_funcs=reward_fn,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
    )

    last_checkpoint = _find_last_checkpoint(output_dir)
    if last_checkpoint:
        print(f"Resuming from: {last_checkpoint}")

    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")


def _find_last_checkpoint(output_dir: str) -> str | None:
    p = Path(output_dir)
    if not p.exists():
        return None
    checkpoints = sorted(p.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]))
    return str(checkpoints[-1]) if checkpoints else None
