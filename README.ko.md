<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="rubricless" width="340">
  </picture>
</p>

<p align="center">
  <strong>운영 피드백으로 하는, 세부 루브릭 없는 LLM 평가.</strong><br>
  시작은 짧은 파일 하나로, 그 뒤로는 사용자의 정정·에스컬레이션·편집이 "좋은 출력"을 정의합니다.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Status: alpha">
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>한국어</b>
</p>

---

## 왜 만들었나

대부분의 LLM 평가는 루브릭에서 시작합니다. 누군가 세부 기준을 쓰고, eval 셋에 라벨을 붙이고, 새 모델을 그 기준으로 채점하죠. 현실에서는 이렇게 됩니다.

- **루브릭이 규칙 기반 코드가 됩니다.** 예외 케이스마다 기준이 하나씩 늘어납니다.
- **eval 셋이 금방 낡습니다.** 실제 트래픽은 몇 주 만에 eval 셋과 달라집니다.
- **"좋은 출력"의 기준이 계속 바뀝니다.** 비즈니스가 바뀔 때마다 루브릭을 다시 쓰고 다시 라벨링해야 합니다.

rubricless는 기준을 다른 곳으로 옮깁니다. **시스템이 이미 모으고 있는 피드백**, 즉 사람이 출력을 고치거나, 상위로 넘기거나, 초안을 다시 쓰거나, 그대로 수락한 기록입니다. 후보 프롬프트와 모델을 이 로그로 오프라인에서 비교하고, 후보나 보상 정의가 바뀌어도 평가기를 다시 학습하지 않습니다.

피드백이 아직 없는 초기에는 에이전트마다 짧은 파일 하나를 쓰고, 거기서 만든 eval 셋으로 후보를 거릅니다.

| | 정답이 있는 일 (분류, 추출) | 정답이 없는 일 (초안, 상담 답변) |
| --- | --- | --- |
| **출시 전** | `generate` → `score` | `generate` → `score` → `compare` |
| **운영 중** | `label` 100건 → `score --gold`, 로그와 함께 `Evaluator`. 프롬프트를 조금 바꿨을 때는 `audit` | 실제 질문으로 `score` → `compare`. 두 버전을 나눠 내보냈다면 `ab` |

이 접근은 off-policy evaluation(OPE), 특히 [PFN-OPE](https://arxiv.org/abs/2610.10848)의 문제 설정에서 출발했고, 소량의 정답 셋을 계속 갱신하며 추정치를 보정합니다.

## 작동 방식

<p align="center">
  <img src="docs/assets/architecture.ko.svg" alt="rubricless 아키텍처" width="860">
</p>

판정 라우터는 후보 출력 1건마다 정해진 순서로 보상을 매깁니다.

| 단계 | 조건 | 보상 |
| --- | --- | --- |
| 1. 제약 | 하드 규칙 위반 (예: 없는 라벨) | 실패 |
| 2. 일치 | 로그에 남은 출력과 같음 | 관측된 보상 그대로 |
| 3. 정답 | 사람이 로그 출력을 정정함 | 맞으면 정답 출력이 로그에서 받는 보상, 틀리면 틀린 로그 출력이 받은 보상 |
| 4. 추정 | 나머지 전부 | 교체 가능한 추정기로 예측 |

모델이 필요한 건 4단계뿐이고, 그것도 후보가 운영 출력과 갈리는 구간에만 씁니다. 후보는 같은 레코드에서 운영 모델과의 짝지은 차이(`delta_ci95`)로 비교하고, A/A 테스트로 운영 모델과 품질이 같은 후보가 더 좋아 보이지 않는지 확인합니다. 이 차이에는 추정기 편향이 남아 있으므로, `gold_labels`(무작위로 뽑은 로그 레코드의 정답)를 넣어 편향을 보정한 `ppi` Δ를 구합니다. 이 구간에는 추정기 오차가 포함되며, 배포 판단에는 이 값만 써야 합니다(매니페스트의 `decision`). 여러 모델을 무작위로 섞어 내보내고 확률을 `propensity`에 남긴 로그라면 정답 없이도 편향을 보정합니다([시험](docs/experiments/mixed-policies-banking77.md)). 소량의 정답 셋으로는 추정기가 후보 순위를 제대로 매기는지도 확인합니다. 모든 실행은 매니페스트로 저장되고, `run_id`는 모든 입력(로그 내용, 보상 정의, 추정기, 제약, 후보, 샘플링, 코드 버전)의 해시입니다. 결과는 해시에 넣지 않으며, 같은 `run_id`에 다른 결과를 저장하려 하면 레지스트리가 거부합니다.

사람이 정하는 것은 **신호 가중치 몇 줄**과 **최소한의 하드 제약**, 초기에 쓰는 **짧은 루브릭 파일**뿐입니다.

## 빠른 시작

```bash
git clone https://github.com/youlive789/rubricless && cd rubricless
pip install -e ".[dev]"

rubricless demo        # API 키 없이 도는 합성 분류 시나리오
rubricless schema      # 로그 스키마 출력 (JSON Schema)
pytest
```

데모는 합성 고객 문의 로그 1,500건으로 후보 3개를 비교한 뒤, 보상 정의를 바꿔서 아무것도 재학습하지 않고 다시 순위를 매깁니다.

## 새 에이전트를 시작할 때

운영 로그가 없는 초기에는 **짧은 루브릭 파일 하나**에서 시작합니다. 세부 채점표가 아니라, 하는 일과 라벨(글쓰기면 지켜야 할 큰 원칙 3~5개)만 적습니다.

```yaml
# router.yaml
agent: 쇼핑몰 문의 분류
description: 온라인 쇼핑몰 고객 문의를 담당 부서로 보낸다.
output:                      # 정해진 라벨. 자유롭게 쓰는 글이면 `output: text`와 `principles:`
  배송: 배송 상태, 지연, 주소 변경. 반품 상품의 수거는 환불
  환불: 환불, 반품, 교환. 반품 수거 일정도 포함
  기타: 그 밖의 문의
```

```bash
pip install -e ".[yaml]"
rubricless generate router.yaml --client anthropic:MODEL                       # eval 셋: router.eval.jsonl
rubricless score router.yaml router.eval.jsonl ollama:qwen3:8b ollama:qwen3:8b@v2.txt
rubricless label router.yaml logs.jsonl                                        # 출시 후: 실제 입력 100건에 사람이 정답을 붙임
rubricless score router.yaml logs.jsonl ollama:qwen3:8b --gold runs/gold-ID.json
```

**[시작 가이드](docs/guide.ko.md)** 에 루브릭 쓰는 법, 초안을 LLM에게 맡기는 프롬프트, 만든 셋을 확인하고 후보를 고르는 순서가 있습니다.

| 명령 | 하는 일 | 알아둘 점 |
| --- | --- | --- |
| `generate` | 루브릭 파일에서 초기 eval 셋을 만든다. 분류면 문의(절반은 일부러 어렵게)와 정답 라벨, 글쓰기면 질문만 | 뚜렷하게 나쁜 후보를 거르는 용도. [시험](docs/experiments/golden-set-banking77.md)에서 정확도 숫자는 실제와 최대 16%p 달랐다 |
| `score` | 후보를 돌려 가장 나은 것보다 뚜렷하게 나쁜 후보를 표시한다. `--misses`를 붙이면 틀린 문의를 보여준다. 글쓰기면 답을 모아 `compare`로 넘긴다. `run:명령@버전`이면 문서 검색이나 도구까지 포함한 에이전트 자체를 평가한다 | 정확도(%)는 실제 입력일 때만 보여준다. 글쓰기의 답 파일에는 입력도 들어간다 |
| `label` | 실제 입력의 무작위 표본에 사람이 정답을 붙인다. 골든셋이면서 아래 `gold_labels`로도 쓴다 | 로그에 있던 답은 보여주지 않는다. 글은 저장하지 않는다 |
| `audit` | 운영 로그에서 후보와 운영 모델의 답이 갈린 건에만 정답을 받아 바꿔도 되는지 판정한다 | 두 답은 보여주지 않는다. 후보가 여러 개면 한 번에 모두 적는다 |
| `compare` | 두 후보의 답을 가린 채 보여주고 "어느 쪽이 나은가"만 묻는다 | 언제 멈춰도 결과가 유효하다. 70:30이면 승패가 난 쌍이 60개쯤, 60:40이면 280개쯤 필요하다 |
| `ab` | 두 버전을 무작위로 나눠 내보낸 로그에서 채택·수정·폐기를 비교한다 | 언제 봐도 유효하다. 차례로 내보냈거나 비율이 다르면 판정하지 않는다. 점수 차이 0.1에 약 1,000건 필요하다([모의 시험](docs/experiments/ab-simulation.md)) |
| `drift` | 정한 날짜 이후 운영이 달라졌는지 알린다. 피드백 점수, 사람이 고치거나 버린 비율, 라벨별 비율을 본다 | 매일 돌려도 거짓 경보가 쌓이지 않는다. 무엇이 달라졌는지만 알려 주고 원인은 알려 주지 않는다. 작은 변화는 수천 건이 있어야 보인다 |
| `diff` | 저장된 두 실행을 비교한다 | 입력이 무엇이 달랐는지 먼저 보여준다. 실행 번호는 `rubricless runs`로 본다 |

글쓰기(초안, 상담 답변)는 위의 라우터로 후보를 구분할 수 없으므로 `compare`로 사람이 정합니다. 직접 만든 답 파일도 쓸 수 있습니다. 한 줄에 `id`, `input`, `output`을 담은 JSON 하나씩이면 됩니다.

## 사용법: 운영 로그로 비교하기

로그는 있는 자리에서 읽습니다. 형식이 다르면 `adapt`로 바꾸고, 아래 `logs` 자리에 그대로 넣습니다: `JSONLSource("raw.jsonl", adapt=lambda r: {"id": r["no"], ...})`. S3나 사내 저장소는 `LogSource` 규격(`describe`, `read`, `fetch`)의 작은 클래스를 쓰면 됩니다.

```python
from rubricless import (Candidate, Evaluator, KNNEstimator, LogRecord,
                        RewardDef, RunRegistry, format_report)

# 1. 표준 스키마로 된 로그
logs = [
    LogRecord(id="t-1", input="카드 이중결제 환불 요청", output="billing",
              policy_version="prod-v3", signals={"accepted": True},
              signal_status="final", timestamp="2026-12-01T09:00:00"),
    LogRecord(id="t-2", input="비밀번호 재설정 후 로그인 불가", output="billing",
              policy_version="prod-v3",
              signals={"override": True, "corrected_output": "account"},
              signal_status="final", timestamp="2026-12-01T09:05:00"),
    # ...
]

# 2. "좋은 출력"의 정의: 루브릭이 아니라 신호 가중치 몇 줄
reward = RewardDef({"accepted": 1, "override": -1, "escalated": -2})

# 3. 비교할 후보 (아무 LLM 클라이언트나 일반 함수)
candidates = [
    Candidate("prompt-v4", system_prompt="문의를 분류하세요.", client=my_client),
    Candidate("prompt-v5", system_prompt="문의를 분류하세요. 다음을 고려해서 ...", client=my_client),
]

ev = Evaluator(labels=["billing", "technical", "account", "other"],
               estimator=KNNEstimator(), registry=RunRegistry("runs"))
manifest = ev.run(candidates, logs, reward, n_sample=400, gold_set=gold_set,
                  gold_labels={"t-2": "account"})   # 로그에서 무작위로, 맞은 건·틀린 건 각 10건 이상
print(format_report(manifest))
```

실제 모델을 쓰려면 추가 패키지를 설치하고 클라이언트를 넘기면 됩니다.

```bash
pip install -e ".[anthropic]"   # 또는 ".[openai]"
```

```python
from rubricless import AnthropicClient, LLMInContextEstimator

client = AnthropicClient("<model-id>")
estimator = LLMInContextEstimator(client)   # 답을 읽지 못하면 KNN 값을 쓰고 경고
```

### 프롬프트를 조금 바꿨을 때

분류에서는 새 후보와 운영 모델의 답이 같으면 정답을 몰라도 우열이 달라지지 않습니다. `audit`은 **답이 갈린 로그에만** 정답을 물어 "바꿔도 된다"(PASS)나 "나빠졌다"(FAIL)를 판정합니다. 결론이 나면 바로 멈춥니다. 허용 폭은 결과를 보기 전에 루브릭 파일에 적습니다.

```yaml
gate:
  max_worse: 0.05            # 오답률이 5%p 넘게 늘면 안 된다 (기본 0.02)
  costs:                     # 선택: 정답이 환불인데 배송으로 보내면 실수 3번으로 친다
    환불: {배송: 3}
```

```bash
rubricless audit router.yaml logs.jsonl ollama:qwen3:8b@v2.txt          # 화면에서 정답을 단다
rubricless audit router.yaml logs.jsonl ollama:qwen3:8b@v2.txt --check  # CI용: 통과하지 못하면 종료 코드 1
```

[로컬 LLM 시험](docs/experiments/disagreement-audit-replay.md)(Qwen3 후보 30개 조합, 가상 피드백)에서 틀린 판정은 없었습니다. 프롬프트만 바꾼 8B는 답이 10%만 달라서 로그 약 390건 중 39건에만 정답을 달고 통과했습니다. 후보끼리 차이가 크면 아끼는 것이 별로 없고, 3%p쯤 나쁜 후보는 로그 1,500건으로도 결론이 나지 않을 때가 많았습니다. 실제 운영 로그로는 아직 시험하지 않았습니다.

## 로그 스키마

스키마는 이 프로젝트의 공개 계약입니다. 아래 필드를 남기는 서비스라면 어디든 평가할 수 있습니다.

| 필드 | 필수 | 설명 |
| --- | --- | --- |
| `id`, `input`, `output` | 필수 | 기록된 상호작용 |
| `policy_version` | 필수 | `output`을 낸 모델·프롬프트 버전 |
| `signals` | 필수 | 피드백. 예: `accepted`, `override` + `corrected_output`, `escalated`, `edit_distance`(0~1, 답에서 고친 비율. 0이면 그대로 보냄) |
| `signal_status` | 필수 | `final`, `pending`(피드백이 아직 올 수 있음), `none`(피드백 없이 확정 — 성공이 **아님**) |
| `timestamp` | 필수 | 발생 시각 |
| `selection_reason` | 권장 | 이 모델이 요청을 처리하게 된 이유 (교란 보정용) |
| `actor_id`, `ui_version` | 권장 | 누가 어느 화면에서 피드백을 남겼는지 |
| `propensity` | 선택 | 로깅 정책이 이 출력을 고를 확률. 교란 보정에 필요 |
| `confidence`, `trace` | 선택 | 모델 confidence, 에이전트의 단계별 기록 |

전체 명세: [docs/design.md](docs/design.md#4-데이터-계약-로그-스키마-v1-11)

## 추정기

추정기는 하나의 인터페이스 뒤에 있는 플러그인입니다.

```python
class Estimator(Protocol):
    name: str
    def predict(self, x: str, y: str, ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float: ...
```

| 추정기 | 상태 | 설명 |
| --- | --- | --- |
| `KNNEstimator` | 사용 가능 | 오프라인 기준선. 가까운 입력 중 같은 출력을 낸 로그의 보상. 단독으로는 편향이 있어 PPI와 함께 사용 |
| `LLMInContextEstimator` | 사용 가능 | 로그 예시를 컨텍스트로 넣고 새 보상 예측. 데이터셋 하나에서 Claude Haiku로는 KNN보다 맞은 답을 잘 가렸고 Qwen3 4B로는 아니었다([시험](docs/experiments/llm-estimator-banking77.md)). 정답 100건을 달면 보정한 구간이 KNN보다 좁아지지 않아 KNN으로 충분하다([시험](docs/experiments/few-labels.md)). `anthropic`, `openai` 클라이언트는 실제 API로 돌려 보지 않았다 |
| 피드백 유도 judge | 보류 | 사람의 선택에서 기준을 추출. [실험](docs/experiments/helpsteer2-concept.md)에서 단순한 방법보다 낫다는 증거가 없었음 |
| PFN-OPE | 막힘 | 사전학습된 amortized OPE 추정기. 공개된 코드나 체크포인트를 찾지 못했다 (2026년 12월) |

## 로드맵

| 단계 | 범위 | 다음 단계 게이트 |
| --- | --- | --- |
| **0. 기반** ✅ | 패키지 구조, 로그 스키마 v1, 테스트 | 데모 회귀 테스트 통과 |
| **1. 분류 MVP** (진행 중) | PPI 보정 ✅, 초기 단계 명령(`generate`, `score`, `label`, `compare`) ✅, 교체 판정(`audit`)과 게이트 ✅, `rubricless diff` ✅, 드리프트 경보(`drift`) ✅, 실제 로그 검증 | 실제 태스크 1개에서 후보 5개 이상으로 순위 일치 τ ≥ 0.6, A/A 테스트 통과 |
| **2. 두 번째 태스크** | 로그 소스 플러그인 ✅, 글쓰기의 운영 비교(`ab`) ✅ | **엔진 수정 없이** 새 태스크 연결 |
| **3. 공개와 확장** | PyPI v0.1, 에이전트 결정 지점 ✅, PFN-OPE | — |

미해결 설계 과제는 [docs/design.md 8장](docs/design.md#8-미해결-설계-과제)에서 관리합니다.

## 관련 연구

- [Amortized Off-Policy Evaluation for LLMs (PFN-OPE)](https://arxiv.org/abs/2610.10848)
- [Off-Policy Evaluation from Logged Human Feedback](https://arxiv.org/abs/2406.10030)
- [AutoEval Done Right: Using Synthetic Data for Model Evaluation (PPI)](https://arxiv.org/abs/2403.07008)
- [Pay Only for Disagreement (DISCERN)](https://arxiv.org/abs/2609.17560): `audit`의 방법
- [The Partial Testimony of Logs: Evaluation under Confounded Model Choice](https://arxiv.org/abs/2605.01311)

더 많은 목록은 [docs/design.md 7장](docs/design.md#7-관련-연구)에 있습니다.

## 기여하기

아직 초기 단계라 코드만큼 설계 피드백도 환영합니다. PR 전에 확인해 주세요.

- [docs/design.md](docs/design.md)를 먼저 읽어 주세요. 특히 설계 원칙과 판정 순서.
- 코어는 가볍게 유지합니다(표준 라이브러리 + pydantic). SDK는 선택 설치로 넣습니다.
- `test_demo_regression_gate`를 포함해 `pytest`가 통과해야 합니다.
- 실제 운영 로그는 절대 커밋하지 않습니다. 합성 데이터나 공개 데이터만 씁니다.

## 라이선스

[Apache-2.0](LICENSE). 코어 라이브러리와 예정된 플랫폼 모두 같은 라이선스를 씁니다.
