"""
train_dpo.py
────────────
DPO (Direct Preference Optimization) 학습.

전제: SFT 완료된 체크포인트 + (prompt, chosen, rejected) 쌍 데이터

단일 GPU:
    python scripts/run_dpo.py --config configs/dpo_config_27b.yaml

멀티 GPU:
    torchrun --nproc_per_node=2 scripts/run_dpo.py \
        --config configs/dpo_config_27b.yaml \
        --deepspeed ../sft/configs/deepspeed_zero2.json
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dpo_jsonl(path: str) -> list[dict]:
    """(prompt, chosen, rejected) JSONL 로드."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def train(config_path: str | Path, deepspeed_config: str | None = None) -> None:
    import os
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import DPOTrainer, DPOConfig

    cfg = load_config(config_path)

    model_name  = cfg["model_name_or_path"]
    train_path  = cfg["data"]["train"]
    valid_path  = cfg["data"]["valid"]
    output_dir  = cfg["training"]["output_dir"]
    dpo_cfg     = cfg.get("dpo", {})
    lora_cfg    = cfg.get("lora", {})
    lora_enabled = lora_cfg.get("enabled", True)
    use_bf16    = cfg["training"].get("bf16", True)
    grad_ckpt   = cfg["training"].get("gradient_checkpointing", True)
    t           = cfg["training"]

    # ── Tokenizer ──────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # DPO는 left padding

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
    train_rows = load_dpo_jsonl(train_path)
    print(f"Loading valid: {valid_path}")
    valid_rows = load_dpo_jsonl(valid_path)
    print(f"Train: {len(train_rows):,}  Valid: {len(valid_rows):,}")

    train_dataset = Dataset.from_list(train_rows)
    valid_dataset = Dataset.from_list(valid_rows)

    # ── DPOConfig ──────────────────────────────
    dpo_training_args = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=t.get("num_train_epochs", 1),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=t.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 16),
        gradient_checkpointing=grad_ckpt,
        learning_rate=float(t.get("learning_rate", 5e-5)),
        bf16=use_bf16,
        evaluation_strategy=t.get("evaluation_strategy", "steps"),
        eval_steps=t.get("eval_steps", 200),
        save_strategy=t.get("save_strategy", "steps"),
        save_steps=t.get("save_steps", 200),
        save_total_limit=t.get("save_total_limit", 3),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        warmup_ratio=float(t.get("warmup_ratio", 0.03)),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        logging_steps=t.get("logging_steps", 50),
        dataloader_num_workers=t.get("dataloader_num_workers", 4),
        report_to=t.get("report_to", "none"),
        run_name=t.get("run_name", "dpo_27b"),
        deepspeed=deepspeed_config,
        # DPO 전용
        beta=dpo_cfg.get("beta", 0.1),
        loss_type=dpo_cfg.get("loss_type", "sigmoid"),
        label_smoothing=dpo_cfg.get("label_smoothing", 0.0),
        max_length=cfg["data"].get("max_length", 2048),
        max_prompt_length=cfg["data"].get("max_prompt_length", 1024),
    )

    # ── DPOTrainer ─────────────────────────────
    # ref_model=None → model의 frozen copy를 자동 생성
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_training_args,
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
