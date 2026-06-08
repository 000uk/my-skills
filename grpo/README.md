# training/grpo/

GRPO (Group Relative Policy Optimization) 학습 파이프라인.
전제: `training/sft/` 완료 (DPO 이후 적용 권장).

## 흐름

```
매 스텝: prompt → student가 G개 생성 → reward 계산 → 업데이트
```

## 실행

```bash
torchrun --nproc_per_node=2 scripts/run_grpo.py \
    --config configs/grpo_config_27b.yaml \
    --deepspeed ../sft/configs/deepspeed_zero2.json
```

## 데이터 형식

**GRPO 입력은 SFT formatting된 `sft_train.jsonl`이 아닌 annotation이 살아 있는 원본 JSONL을 써야 합니다.**
`sft_train.jsonl`에는 `annotation`이 없어서 `source_path` reward가 동작하지 않습니다.

```json
{
  "messages": [...],
  "meta": {"call_type": "implicit_persona", "salted_id": "..."},
  "annotation": {
    "phase1b": {"key_signals": [...], ...},
    "phase2":  {"key_signals": [...], ...}
  }
}
```

권장 입력:
- `outputs/phase1b/evidence_records.jsonl` (harness Phase 1b 출력)
- `outputs/phase2/kd_accepted.jsonl` (harness Phase 2 출력)

어떤 phase의 key_signals를 reward에 쓸지는 config에서 결정:

```yaml
reward:
  signal_coverage:
    source_path: "annotation.phase1b.key_signals"   # phase2로 바꾸려면 여기만 수정
```

`source_path`가 틀리거나 annotation이 없으면 reward가 0.0으로 처리됩니다 (조용한 fallback 없음).

## Reward 구성

모든 reward는 **completion을 직접 평가**합니다.
phase1b metadata 점수는 같은 prompt 내 모든 completion에 동일해서
group-relative advantage에서 상쇄되므로 reward로는 쓰지 않습니다.

| reward | 설명 | 가중치 |
|--------|------|--------|
| `format` | JSON 파싱 + required key 포함 비율 (implicit: dict / explicit: list of dicts) | 0.4 |
| `length` | 적정 길이 (50~800자) | 0.2 |
| `consistency` | hard assertion / placeholder 페널티, 빈 필드 감점 | 0.2 |
| `signal_coverage` | prompt key signal이 completion에 반영됐는지 | 0.2 |

## 주요 하이퍼파라미터

| 항목 | 값 | 이유 |
|------|----|------|
| `num_generations` (G) | 8 | 그룹 크기. 클수록 안정적, 메모리 증가 |
| `beta` | 0.01 | GRPO는 PPO보다 작게 |
| `lr` | 1e-5 | on-policy는 더 낮게 |
