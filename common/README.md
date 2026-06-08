# training/common/

sft / dpo / grpo 전체에서 공유하는 공통 모듈.

## 파일별 역할

| 파일 | 역할 |
|------|------|
| `utils.py` | logging, hashing, schema 상수, placeholder 감지 |
| `data_io.py` | JSONL 로드, row 파싱, sample_id 주입 |
| `splitting.py` | salted_id 기준 train/valid/test 분할 |

## 사용법

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # training/ 루트

from training.common.data_io import get_messages, get_call_type
from training.common.utils import get_logger, stable_hash
from training.common.splitting import group_split_by_salted_id
```

## 주의

- `common/`은 `sft/`, `dpo/`, `grpo/`에 의존하지 않는다
- `harness/`에도 의존하지 않는다 (독립 패키지)
- schema 상수 (`CALL_TYPES`, `IMPLICIT_KEY_ORDER` 등)의 source of truth
