# training/dpo/

DPO (Direct Preference Optimization) 학습 파이프라인.
전제: `training/sft/` 완료.

## 흐름

```
Step 1  쌍 생성   scripts/build_dpo_pairs.py   (SFT student로 rejected 생성)
Step 2  DPO 학습  scripts/run_dpo.py
```

## 실행

```bash
# Step 1: rejected 생성 (SFT student 필요)
python scripts/build_dpo_pairs.py \
    --input outputs/kd/kd_accepted.jsonl \
    --output-dir artifacts \
    --model outputs/sft_27b

# Step 2: DPO 학습
torchrun --nproc_per_node=2 scripts/run_dpo.py \
    --config configs/dpo_config_27b.yaml \
    --deepspeed ../sft/configs/deepspeed_zero2.json
```

## 데이터 형식

`build_dpo_pairs.py`가 생성하는 형식:

```json
{
  "prompt":   "<|im_start|>system\n...<|im_start|>user\n...<|im_start|>assistant\n",
  "chosen":   "teacher가 생성한 response (plain text, eos 이전)",
  "rejected": "student가 생성한 response (plain text, eos 이전)"
}
```

`chosen`/`rejected`는 assistant role template 없는 plain completion입니다.
TRL `DPOTrainer`는 `prompt` + `chosen`/`rejected` completion 쌍을 그대로 받습니다.

## 주요 하이퍼파라미터

| 항목 | 값 | 이유 |
|------|----|------|
| `beta` | 0.1 | KL penalty. 클수록 SFT에 가까이 유지 |
| `epochs` | 1 | DPO는 1~2 epoch으로 충분 |
| `lr` | 5e-5 | SFT보다 낮게 |
