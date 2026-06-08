"""
train_sft.py
────────────
Phase 4: SFT training.

단일 GPU:
    python scripts/run_phase4_train_sft.py --config configs/sft_config.yaml

멀티 GPU (DeepSpeed ZeRO-2, 권장):
    torchrun --nproc_per_node=2 scripts/run_phase4_train_sft.py \
        --config configs/sft_config_27b.yaml \
        --deepspeed configs/deepspeed_zero2.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

def load_config(config_path: str | Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

def load_sft_jsonl(path: str) -> list[str]:
    """Pre-formatted SFT JSONL → list of 'text' strings."""
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "text" in obj:
                texts.append(obj["text"])
    return texts


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def train(config_path: str | Path, deepspeed_config: str | None = None) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

    cfg = load_config(config_path)

    model_name   = cfg["model_name_or_path"]
    train_path   = cfg["data"]["train"]
    valid_path   = cfg["data"]["valid"]
    max_seq_len  = cfg["data"].get("max_seq_length", 2048)
    output_dir   = cfg["training"]["output_dir"]
    lora_cfg     = cfg.get("lora", {})
    lora_enabled = lora_cfg.get("enabled", True)
    use_4bit     = cfg.get("quantization", {}).get("load_in_4bit", False)
    use_bf16     = cfg["training"].get("bf16", True)
    use_fp16     = cfg["training"].get("fp16", False)
    grad_ckpt    = cfg["training"].get("gradient_checkpointing", False)

    # ── Tokenizer ──────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Model ──────────────────────────────────
    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    # DeepSpeed 사용 시 device_map 없이 로드 (torchrun이 관리)
    use_deepspeed = deepspeed_config is not None or os.environ.get("ACCELERATE_USE_DEEPSPEED")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map=None if use_deepspeed else "auto",
        torch_dtype=torch.bfloat16 if (use_bf16 and not use_4bit) else None,
        trust_remote_code=True,
    )

    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()  # gradient checkpointing + LoRA 호환

    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)

    # ── LoRA ───────────────────────────────────
    if lora_enabled:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get("r", 64),
            lora_alpha=lora_cfg.get("lora_alpha", 128),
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

    # ── Datasets ───────────────────────────────
    print(f"Loading train: {train_path}")
    train_texts = load_sft_jsonl(train_path)
    print(f"Loading valid: {valid_path}")
    valid_texts = load_sft_jsonl(valid_path)
    print(f"Train: {len(train_texts):,}  Valid: {len(valid_texts):,}")

    train_dataset = Dataset.from_dict({"text": train_texts})
    valid_dataset = Dataset.from_dict({"text": valid_texts})

    # ── Completion-only collator ────────────────
    response_template = cfg.get("response_template", "<|im_start|>assistant\n")
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    # ── TrainingArguments ──────────────────────
    t = cfg["training"]
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=t.get("num_train_epochs", 3),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=t.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 16),
        gradient_checkpointing=grad_ckpt,
        learning_rate=float(t.get("learning_rate", 1e-4)),
        bf16=use_bf16,
        fp16=use_fp16,
        evaluation_strategy=t.get("evaluation_strategy", "steps"),
        eval_steps=t.get("eval_steps", 500),
        save_strategy=t.get("save_strategy", "steps"),
        save_steps=t.get("save_steps", 500),
        save_total_limit=t.get("save_total_limit", 3),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        metric_for_best_model=t.get("metric_for_best_model", "eval_loss"),
        greater_is_better=t.get("greater_is_better", False),
        warmup_ratio=float(t.get("warmup_ratio", 0.03)),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        logging_steps=t.get("logging_steps", 50),
        dataloader_num_workers=t.get("dataloader_num_workers", 4),
        dataloader_pin_memory=t.get("dataloader_pin_memory", True),
        report_to=t.get("report_to", "none"),
        run_name=t.get("run_name", "sft_27b"),
        deepspeed=deepspeed_config,
        # resume 지원
        resume_from_checkpoint=t.get("resume_from_checkpoint", None),
    )

    # ── SFTTrainer ─────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        dataset_text_field="text",
        data_collator=collator,
        max_seq_length=max_seq_len,
        packing=cfg.get("packing", False),
    )

    # resume 자동 감지
    last_checkpoint = _find_last_checkpoint(output_dir)
    if last_checkpoint:
        print(f"Resuming from checkpoint: {last_checkpoint}")

    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")


def _find_last_checkpoint(output_dir: str) -> str | None:
    """output_dir에서 가장 최근 checkpoint-* 폴더를 반환."""
    p = Path(output_dir)
    if not p.exists():
        return None
    checkpoints = sorted(p.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]))
    return str(checkpoints[-1]) if checkpoints else None
