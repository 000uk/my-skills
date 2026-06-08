"""
build_dpo_pairs.py
──────────────────
SFT 완료된 student로 rejected response를 생성하고
(prompt, chosen, rejected) 쌍을 만든다.

입력: harness KD export JSONL (annotation 포함)
출력: dpo_train.jsonl, dpo_valid.jsonl

각 row 형식:
{
    "prompt":   "<|im_start|>system\n...<|im_start|>user\n...\n",
    "chosen":   "{teacher response (plain text, eos 이전)}",
    "rejected": "{student response (plain text, eos 이전)}"
}
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# training/ 루트를 path에 추가해 common 패키지 접근
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from training.common.data_io import get_messages
from training.common.utils import get_logger, ensure_dir

logger = get_logger(__name__)


def get_teacher_response(row: dict) -> str | None:
    for msg in reversed(get_messages(row)):
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return None


def build_prompt(messages: list[dict], tokenizer) -> str:
    prompt_msgs = [m for m in messages if m.get("role") != "assistant"]
    return tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_rejected(
    prompts: list[str],
    model,
    tokenizer,
    max_new_tokens: int = 512,
    max_prompt_length: int = 1024,
    batch_size: int = 4,
) -> list[str]:
    import torch

    responses = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i: i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j, out in enumerate(output_ids):
            prompt_len = inputs["input_ids"].shape[1]
            response_ids = out[prompt_len:]
            text = tokenizer.decode(response_ids, skip_special_tokens=False)
            responses.append(text)

        if (i // batch_size) % 10 == 0:
            logger.info(f"generated {min(i + batch_size, len(prompts))}/{len(prompts)}")

    return responses


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_pairs(
    input_path: str,
    output_dir: str,
    model_path: str,
    train_ratio: float = 0.95,
    max_records: int = 0,
    seed: int = 42,
    batch_size: int = 4,
    max_new_tokens: int = 512,
    max_prompt_length: int = 1024,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    out_dir = ensure_dir(output_dir)

    rows = load_rows(input_path)
    if max_records > 0:
        rows = rows[:max_records]
    logger.info(f"Loaded {len(rows):,} rows")

    logger.info(f"Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    prompts, teacher_responses = [], []
    for row in rows:
        messages = get_messages(row)
        teacher_resp = get_teacher_response(row)
        if not teacher_resp:
            continue
        prompts.append(build_prompt(messages, tokenizer))
        teacher_responses.append(teacher_resp)

    logger.info(f"Valid rows: {len(prompts):,}")
    logger.info("Generating rejected responses...")
    rejected_responses = generate_rejected(
        prompts, model, tokenizer,
        max_new_tokens=max_new_tokens,
        max_prompt_length=max_prompt_length,
        batch_size=batch_size,
    )

    # chat template은 tokenizer에서 읽어서 하드코딩 제거
    # apply_chat_template으로 만든 prompt는 이미 assistant turn 없이 끝남
    # → chosen/rejected는 그 뒤에 붙는 assistant 텍스트만
    pairs = []
    for prompt, chosen_text, rejected_text in zip(prompts, teacher_responses, rejected_responses):
        # tokenizer.eos_token 이후 내용 제거
        eos = tokenizer.eos_token or ""
        chosen_clean  = chosen_text.split(eos)[0].strip() if eos else chosen_text.strip()
        rejected_clean = rejected_text.split(eos)[0].strip() if eos else rejected_text.strip()
        pairs.append({"prompt": prompt, "chosen": chosen_clean, "rejected": rejected_clean})

    random.shuffle(pairs)
    n_train = int(len(pairs) * train_ratio)
    train_pairs, valid_pairs = pairs[:n_train], pairs[n_train:]

    def write_jsonl(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "dpo_train.jsonl", train_pairs)
    write_jsonl(out_dir / "dpo_valid.jsonl", valid_pairs)

    logger.info(f"train: {len(train_pairs):,} → {out_dir}/dpo_train.jsonl")
    logger.info(f"valid: {len(valid_pairs):,} → {out_dir}/dpo_valid.jsonl")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build DPO pairs")
    parser.add_argument("--input",          required=True)
    parser.add_argument("--output-dir",     default="artifacts")
    parser.add_argument("--model",          required=True)
    parser.add_argument("--train-ratio",    type=float, default=0.95)
    parser.add_argument("--max-records",    type=int,   default=0)
    parser.add_argument("--batch-size",     type=int,   default=4)
    parser.add_argument("--max-new-tokens", type=int,   default=512)
    parser.add_argument("--seed",           type=int,   default=42)
    args = parser.parse_args()

    build_pairs(
        input_path=args.input,
        output_dir=args.output_dir,
        model_path=args.model,
        train_ratio=args.train_ratio,
        max_records=args.max_records,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
