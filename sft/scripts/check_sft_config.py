#!/usr/bin/env python
"""
check_sft_config.py
───────────────────
Phase 4 실행 전 sanity check.
training이 시작된 뒤 30분 후에 에러가 나는 것을 막기 위한 스크립트입니다.

Checks:
  [1] Config structure       — 필수 키 존재 여부
  [2] Tokenizer load         — model_name_or_path에서 tokenizer 로드
  [3] Chat template          — apply_chat_template 실제 출력 확인
  [4] response_template      — formatted text 안에 실제로 존재하는지
  [5] LoRA target_modules    — 모델 아키텍처 안에 실제로 존재하는지
  [6] Train data preview     — sft_train.jsonl 샘플 3개 출력

Fatal:  check 실패 시 학습이 잘못됨 → 즉시 중단
Warning: 학습은 돌지만 결과가 이상할 수 있음 → 확인 권장

Usage:
    # 전체 check (model architecture 포함, 느릴 수 있음)
    python scripts/check_sft_config.py --config configs/sft_config.yaml

    # model architecture check 생략 (tokenizer만 로드, 빠름)
    python scripts/check_sft_config.py --config configs/sft_config.yaml --skip_model_check

    # 다른 config 파일 지정
    python scripts/check_sft_config.py --config configs/my_config.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` is importable
# regardless of the working directory the script is invoked from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import yaml

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

PASS  = "✓"
FAIL  = "✗"
WARN  = "⚠"
ARROW = "→"

FATAL_ERRORS:   list[str] = []
WARNINGS:       list[str] = []


def ok(msg: str) -> None:
    print(f"  {PASS}  {msg}")


def fatal(msg: str) -> None:
    print(f"  {FAIL}  {msg}")
    FATAL_ERRORS.append(msg)


def warn(msg: str) -> None:
    print(f"  {WARN}  {msg}")
    WARNINGS.append(msg)


def section(n: int, total: int, title: str) -> None:
    print(f"\n[{n}/{total}] {title}")
    print("     " + "─" * 50)


def hr() -> None:
    print("═" * 60)


# ──────────────────────────────────────────────
# Check 1 — Config structure
# ──────────────────────────────────────────────

REQUIRED_TOP_KEYS = ["model_name_or_path", "data", "training"]
REQUIRED_DATA_KEYS = ["train", "valid"]
REQUIRED_TRAINING_KEYS = ["output_dir", "num_train_epochs", "learning_rate"]


def check_config_structure(cfg: dict, config_path: str) -> None:
    ok(f"Loaded: {config_path}")

    for k in REQUIRED_TOP_KEYS:
        if k not in cfg:
            fatal(f"Missing top-level key: '{k}'")
        else:
            ok(f"Key present: {k} = {str(cfg[k])[:60]!r}")

    data_cfg = cfg.get("data", {})
    for k in REQUIRED_DATA_KEYS:
        if k not in data_cfg:
            fatal(f"Missing data.{k}")
        else:
            p = Path(data_cfg[k])
            if p.exists():
                n = sum(1 for _ in p.open(encoding="utf-8"))
                ok(f"data.{k} = {data_cfg[k]}  ({n} lines)")
            else:
                warn(f"data.{k} file not found: {data_cfg[k]}  (run Phase 3 first?)")

    train_cfg = cfg.get("training", {})
    for k in REQUIRED_TRAINING_KEYS:
        if k not in train_cfg:
            fatal(f"Missing training.{k}")

    lora_cfg = cfg.get("lora", {})
    if lora_cfg.get("enabled", False):
        if "target_modules" not in lora_cfg or not lora_cfg["target_modules"]:
            fatal("lora.enabled=true but lora.target_modules is empty")
        else:
            ok(f"lora.target_modules = {lora_cfg['target_modules']}")

    resp = cfg.get("response_template")
    if not resp:
        fatal("response_template is missing or empty")
    else:
        ok(f"response_template = {resp!r}")


# ──────────────────────────────────────────────
# Check 2 — Tokenizer load
# ──────────────────────────────────────────────

def check_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        fatal("transformers not installed — run: pip install transformers")
        return None

    ok(f"Loading tokenizer from: {model_name}")
    try:
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as e:
        fatal(f"Tokenizer load failed: {e}")
        return None

    ok(f"vocab_size = {tok.vocab_size:,}")
    ok(f"model_max_length = {getattr(tok, 'model_max_length', 'N/A')}")
    ok(f"pad_token = {tok.pad_token!r}  |  eos_token = {tok.eos_token!r}")

    if tok.chat_template is None:
        warn("tokenizer.chat_template is None — apply_chat_template may fail or use default")
    else:
        ok("chat_template is present")
    return tok


# ──────────────────────────────────────────────
# Check 3 — Chat template output
# ──────────────────────────────────────────────

SAMPLE_MESSAGES = [
    {"role": "system",    "content": "You are a helpful assistant."},
    {"role": "user",      "content": "Hello, what can you do?"},
    {"role": "assistant", "content": '{"key": "value"}'},
]


def check_chat_template(tok, response_template: str) -> str | None:
    if tok is None:
        fatal("Skipping — tokenizer not loaded")
        return None

    # Full conversation (system + user + assistant)
    try:
        full_text = tok.apply_chat_template(
            SAMPLE_MESSAGES,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as e:
        fatal(f"apply_chat_template (full) failed: {e}")
        return None

    ok("apply_chat_template succeeded")

    # Prompt-only (system + user, no assistant) — used at inference time
    try:
        prompt_text = tok.apply_chat_template(
            SAMPLE_MESSAGES[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        ok("apply_chat_template (prompt-only, add_generation_prompt=True) succeeded")
    except Exception as e:
        warn(f"apply_chat_template (prompt-only) failed: {e}")

    # Print formatted output for visual inspection
    print()
    print("     ── Formatted chat output (visual check) ──")
    for line in full_text.split("\n"):
        print(f"     │ {line}")
    print()

    return full_text


# ──────────────────────────────────────────────
# Check 4 — response_template presence
# ──────────────────────────────────────────────

def check_response_template(formatted_text: str | None, response_template: str) -> None:
    if formatted_text is None:
        fatal("Skipping — no formatted text available")
        return

    if response_template in formatted_text:
        idx = formatted_text.index(response_template)
        ok(f"Found at position {idx}  →  ...{formatted_text[max(0,idx-20):idx+len(response_template)+20]!r}...")
    else:
        fatal(
            f"response_template {response_template!r} NOT found in formatted text.\n"
            f"       DataCollatorForCompletionOnlyLM will fail to locate the assistant turn.\n"
            f"       The loss will be computed on ALL tokens (including prompt) — wrong.\n\n"
            f"       How to fix:\n"
            f"         1. Print the formatted text above and find the exact string\n"
            f"            that appears just before the assistant's reply.\n"
            f"         2. Update response_template in sft_config.yaml to that exact string.\n\n"
            f"       Common values per model family:\n"
            f"         Qwen2.5   : '<|im_start|>assistant\\n'\n"
            f"         Llama-3   : '<|start_header_id|>assistant<|end_header_id|>\\n\\n'\n"
            f"         Mistral   : '[/INST]'\n"
            f"         Gemma-2   : '<start_of_turn>model\\n'\n"
            f"         Phi-3     : '<|assistant|>\\n'\n"
        )


# ──────────────────────────────────────────────
# Check 5 — LoRA target_modules
# ──────────────────────────────────────────────

def check_target_modules(model_name: str, target_modules: list[str]) -> None:
    """
    Load the model onto 'meta' device (no weights, architecture only).
    This lets us inspect named_modules() without allocating GPU/CPU memory.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as e:
        warn(f"torch/transformers not available — skipping architecture check: {e}")
        return

    ok(f"Loading model architecture on meta device: {model_name}")
    ok("(this checks layer names without loading actual weights — should be fast)")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="meta",
            trust_remote_code=True,
        )
    except Exception as e:
        warn(f"Meta-device model load failed: {e}")
        warn("target_modules check skipped — verify manually with model.named_modules()")
        return

    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}

    print()
    found_all = True
    for tgt in target_modules:
        if tgt in module_names:
            ok(f"target_module found : {tgt!r}")
        else:
            fatal(f"target_module NOT found: {tgt!r}")
            found_all = False

    if not found_all:
        # Show available leaf module names to help the user pick the right ones
        leaf_names = sorted({
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if not list(mod.children())  # leaf only
        })
        print()
        print("     Available leaf module names (pick your target_modules from these):")
        # Highlight attention-related ones
        attn_related = [n for n in leaf_names
                        if any(k in n.lower() for k in
                               ["proj", "attn", "attention", "query", "key", "value",
                                "qkv", "fc", "dense", "gate"])]
        for n in attn_related:
            print(f"       {n}")
        print(f"     (total leaf modules: {len(leaf_names)} — showing attention-related only)")


# ──────────────────────────────────────────────
# Check 6 — Train data preview
# ──────────────────────────────────────────────

def check_train_data_preview(
    train_path: str,
    tok,
    response_template: str,
    max_seq_length: int,
    n_preview: int = 3,
) -> None:
    path = Path(train_path)
    if not path.exists():
        warn(f"File not found: {train_path}  (run Phase 3 first?)")
        return

    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            if len(rows) >= n_preview:
                break

    total_lines = sum(1 for _ in path.open(encoding="utf-8") if _.strip())
    ok(f"Total rows in {train_path}: {total_lines}")

    if total_lines < 50:
        warn(f"Only {total_lines} training rows — very small. Results may be unreliable.")

    print()
    for i, row in enumerate(rows):
        print(f"     ── Sample {i+1} ──────────────────────────")
        call_type  = (row.get("meta") or {}).get("call_type", row.get("call_type", "?"))
        sample_id  = row.get("sample_id", "?")
        text       = row.get("text", "")
        target     = row.get("target_json", "")

        print(f"     call_type  : {call_type}")
        print(f"     sample_id  : {sample_id}")

        # Show where response_template appears in this specific sample
        if text and response_template in text:
            rt_idx = text.index(response_template)
            after  = text[rt_idx:rt_idx + len(response_template) + 80]
            print(f"     resp_tmpl  : found at pos {rt_idx}")
            print(f"     after tmpl : {after!r}")
        elif text:
            warn(f"response_template not found in sample {i+1}")

        # Token length check
        if tok is not None and text:
            try:
                n_tokens = len(tok.encode(text, add_special_tokens=False))
                flag = WARN + " exceeds max_seq_length" if n_tokens > max_seq_length else PASS
                print(f"     token_len  : {n_tokens}  {flag}")
            except Exception:
                pass

        # Target preview
        if target:
            print(f"     target[:120]: {target[:120]!r}")
        print()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

TOTAL_CHECKS = 6


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 SFT config sanity check")
    parser.add_argument("--config", default="configs/sft_config.yaml",
                        help="Path to sft_config.yaml")
    parser.add_argument("--skip_model_check", action="store_true",
                        help="Skip model architecture check (target_modules). "
                             "Use this when you want a fast tokenizer-only check.")
    args = parser.parse_args()

    hr()
    print("  SFT Config Sanity Check")
    print(f"  Config: {args.config}")
    hr()

    # ── Load config ──────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"\n{FAIL}  Config file not found: {args.config}")
        sys.exit(1)
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name      = cfg.get("model_name_or_path", "")
    response_tmpl   = cfg.get("response_template", "")
    train_path      = cfg.get("data", {}).get("train", "")
    max_seq_length  = cfg.get("data", {}).get("max_seq_length", 2048)
    lora_enabled    = cfg.get("lora", {}).get("enabled", False)
    target_modules  = cfg.get("lora", {}).get("target_modules", [])

    # ── Check 1 ──────────────────────────────────
    section(1, TOTAL_CHECKS, "Config structure")
    check_config_structure(cfg, args.config)

    # ── Check 2 ──────────────────────────────────
    section(2, TOTAL_CHECKS, "Tokenizer load")
    tok = check_tokenizer(model_name)

    # ── Check 3 ──────────────────────────────────
    section(3, TOTAL_CHECKS, "Chat template output")
    formatted_text = check_chat_template(tok, response_tmpl)

    # ── Check 4 ──────────────────────────────────
    section(4, TOTAL_CHECKS, "response_template in formatted text")
    check_response_template(formatted_text, response_tmpl)

    # ── Check 5 ──────────────────────────────────
    section(5, TOTAL_CHECKS, "LoRA target_modules in model architecture")
    if args.skip_model_check:
        warn("Skipped (--skip_model_check). Verify target_modules manually.")
    elif not lora_enabled:
        ok("LoRA disabled — skipping target_modules check")
    elif not target_modules:
        fatal("lora.target_modules is empty")
    else:
        check_target_modules(model_name, target_modules)

    # ── Check 6 ──────────────────────────────────
    section(6, TOTAL_CHECKS, "Train data preview")
    check_train_data_preview(train_path, tok, response_tmpl, max_seq_length)

    # ── Summary ──────────────────────────────────
    print()
    hr()
    if FATAL_ERRORS:
        print(f"  {FAIL}  {len(FATAL_ERRORS)} FATAL error(s) — fix before running Phase 4\n")
        for i, msg in enumerate(FATAL_ERRORS, 1):
            first_line = msg.split("\n")[0]
            print(f"  {i}. {first_line}")
        if WARNINGS:
            print(f"\n  {WARN}  {len(WARNINGS)} warning(s):")
            for w in WARNINGS:
                print(f"     - {w}")
        hr()
        sys.exit(1)
    elif WARNINGS:
        print(f"  {PASS}  No fatal errors.\n")
        print(f"  {WARN}  {len(WARNINGS)} warning(s) — review before proceeding:\n")
        for w in WARNINGS:
            print(f"     - {w}")
        print()
        print("  Safe to run Phase 4 (warnings are non-blocking).")
    else:
        print(f"  {PASS}  All checks passed. Safe to run Phase 4.")
    hr()


if __name__ == "__main__":
    main()
