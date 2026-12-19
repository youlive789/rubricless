# rubricless

**Rubric-free LLM evaluation from production feedback logs.**

사람이 쓴 루브릭 대신 운영 로그의 피드백 신호(정정, 에스컬레이션, 수락, 편집량)를 기준으로 후보 모델·프롬프트를 오프라인에서 비교합니다. 후보나 보상 정의가 바뀌어도 평가기를 다시 학습하지 않고, 모든 실행은 버전 해시로 재현됩니다.

> 상태: 0.0.1, 설계·프로토타입 단계. API는 바뀔 수 있습니다.

## 빠른 시작

```bash
pip install -e ".[dev]"
rubricless demo          # API 키 없이 합성 분류 시나리오 실행
rubricless schema        # 로그 스키마 v1 (JSON Schema)
pytest
```

## 작동 방식

후보 출력 1건마다 보상을 이 순서로 정합니다.

1. 하드 제약 위반 → 실패
2. 기존 출력과 일치 → 로그에 관측된 보상 그대로
3. 사람이 정정한 정답 있음 → 정답과 비교
4. 나머지 → 추정기(KNN, LLM in-context judge, …)로 예측

그 뒤 소량 정답 셋으로 평가기를 검증하고, 결과를 `runs/<run_id>.json` 매니페스트로 남깁니다.

```python
from rubricless import Candidate, Evaluator, KNNEstimator, RewardDef, RunRegistry

reward = RewardDef({"accepted": 1, "override": -1, "escalated": -2})
ev = Evaluator(labels=["billing", "technical", "account", "other"],
               estimator=KNNEstimator(), registry=RunRegistry("runs"))
manifest = ev.run(candidates, logs, reward, n_sample=400, gold_set=gold_set)
```

실제 API를 쓰려면 `pip install -e ".[anthropic]"` 후 `AnthropicClient`를 후보나 `LLMInContextEstimator`에 넘기면 됩니다.

## 문서

- [docs/design.md](docs/design.md): 문제 정의, 설계 원칙, 아키텍처, 로그 스키마, 로드맵

## 라이선스

미정 (Apache-2.0 검토 중).
