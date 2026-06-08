# training/sft/

Qwen2.5-27B-Instruct LoRA SFT 학습 파이프라인.

## 전체 흐름

```
Phase 1  필터링    scripts/run_phase1_filter.py
Phase 2  분할      scripts/run_phase2_split.py
Phase 3  포맷팅    scripts/run_phase3_format.py
Phase 4  학습      scripts/run_phase4_train_sft.py   ← 핵심
```

## 빠른 시작 (A100 80GB × 2)

### 1. 의존성 설치

```bash
pip install -r training/sft/requirements-sft.txt
```

### 2. 모델 미리 다운로드 (54GB, 시간 걸림)

```bash
huggingface-cli download Qwen/Qwen2.5-27B-Instruct
```

### 3. 데이터 준비

```bash
python scripts/run_phase1_filter.py --input data/raw.jsonl --out_dir artifacts
python scripts/run_phase2_split.py  --input artifacts/accepted.jsonl --out_dir artifacts
python scripts/run_phase3_format.py \
    --train artifacts/train.jsonl \
    --valid artifacts/valid.jsonl \
    --test  artifacts/test.jsonl  \
    --out_dir artifacts \
    --model_name_or_path Qwen/Qwen2.5-27B-Instruct
```

### 4. 학습 실행

```bash
# A100 × 2, DeepSpeed ZeRO-2 (권장)
torchrun --nproc_per_node=2 scripts/run_phase4_train_sft.py \
    --config configs/sft_config_27b.yaml \
    --deepspeed configs/deepspeed_zero2.json

# 단일 GPU (테스트용)
python scripts/run_phase4_train_sft.py --config configs/sft_config_27b.yaml
```

### 5. 학습 중단 후 재개

체크포인트는 `outputs/sft_27b/checkpoint-*/`에 자동 저장됩니다.
재실행하면 마지막 체크포인트에서 자동으로 resume합니다.

---

## 설정 파일

| 파일 | 용도 |
|------|------|
| `configs/sft_config_27b.yaml` | 27B 학습 설정 (A100 × 2) |
| `configs/sft_config.yaml` | 소형 모델 테스트용 |
| `configs/deepspeed_zero2.json` | DeepSpeed ZeRO-2 설정 |

## 주요 하이퍼파라미터 (27B 기준)

| 항목 | 값 | 이유 |
|------|----|------|
| LoRA r | 64 | 27B 모델 크기에 맞춤 |
| lora_alpha | 128 | r × 2 |
| target_modules | q/k/v/o/gate/up/down | 전체 projection |
| batch per GPU | 1 | 27B bf16 VRAM 한계 |
| gradient_accumulation | 16 | effective batch = 32 |
| learning_rate | 1e-4 | 27B는 작게 |
| save_steps | 500 | 100만 건 epoch 단위는 너무 늦음 |

## VRAM 사용 예상

| 구성 | GPU당 VRAM |
|------|------------|
| 27B bf16 + LoRA (ZeRO-2) | ~65GB |
| 27B bf16 + LoRA (단일 GPU) | OOM |
| 27B 4bit + QLoRA | ~35GB |

A100 80GB × 2 → LoRA bf16 + ZeRO-2 권장.
