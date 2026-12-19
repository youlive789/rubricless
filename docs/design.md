# rubricless 설계 문서

> 원본: claude.ai의 "Rubric-free eval 오픈소스 설계 문서"(2026-12-18)를 저장소용 마크다운으로 옮긴 것. 이 파일이 기준 문서다.

## 1. 개요와 문제 정의

rubricless는 사람이 세부 평가 기준(루브릭)을 쓰지 않고, **운영 로그의 피드백 신호**에서 기준을 얻는 LLM 평가 라이브러리다. 후보 모델·프롬프트를 배포 전에 오프라인으로 비교하고, 모든 결과를 버전으로 재현할 수 있게 한다.

기존 방식의 문제

- PO가 정한 평가 기준이 사실상 규칙 기반 코드 수준으로 세밀했다.
- 그 기준으로 만든 eval 셋은 트래픽과 비즈니스 요구가 바뀌며 빠르게 쓸모없어졌다.
- 기준을 고칠 때마다 사람이 다시 쓰고 다시 라벨링해야 했다.

현실에서 동시에 일어나는 세 가지

1. eval 셋이 운영 분포를 대표하지 못한다.
2. 비교할 후보가 많아 매번 라벨링할 수 없다.
3. 좋은 출력의 기준이 사람 판단에 기대고, 시간에 따라 바뀐다.

핵심 아이디어: 기준을 없애는 게 아니라 **기준이 사는 곳을 옮긴다.** 기준은 로그에 쌓인 실제 결과(정정, 에스컬레이션, 수락, 편집량)에 있다. 평가기는 로그를 컨텍스트로 읽고 후보 출력의 보상을 예측하며, 후보나 보상 정의가 바뀌어도 재학습하지 않는다. 출발점은 off-policy evaluation(OPE), 특히 PFN-OPE 논문의 문제 설정이다.

## 2. 설계 원칙

1. **기준은 데이터에서 온다.** 사람이 정하는 것은 신호 가중치(보상 정의)와 최소 하드 제약뿐.
2. **재학습 없는 평가.** 보상 정의가 바뀌면 컨텍스트의 보상 값만 바뀐다.
3. **추정은 필요한 곳에만.** 관측 보상을 쓸 수 있는 건은 추정하지 않는다.
4. **평가기도 틀린다.** 소량 정답 셋으로 편향을 보정(PPI)하고 평가기 오차를 추적한다. 평가기 편향은 A/A 테스트(현재 모델과 품질이 같은 후보가 더 좋아 보이지 않는가)로 측정한다.
5. **모든 실행은 재현 가능.** run_id = (로그 구간 내용, 보상 정의, 평가기, 제약, 후보, 라벨, 샘플링, 부트스트랩, 정답 셋, 코드 버전)의 해시. 결과는 해시에 넣지 않는다. 같은 run_id에 다른 결과가 나오면 재현 실패로 보고 저장을 거부한다.
6. **부품은 교체 가능.** 어댑터, 보상 정의, 추정기는 플러그인. 엔진은 태스크를 모른다.
7. **API만으로 시작.** 코어 의존성은 Pydantic뿐. LLM SDK, 임베딩, PFN은 선택 설치.

## 3. 아키텍처

```mermaid
flowchart TD
    L[운영 로그<br/>입력·출력·신호·선택 이유] --> E
    C[후보 레지스트리<br/>프롬프트 × 모델] --> E
    R[보상 정의<br/>가중치·버전] --> E
    subgraph E[평가 엔진]
        CF[교란 보정*] --> J[판정 라우터<br/>제약 → 일치 → 정정 → 추정]
        J --> K[KNN]
        J --> I[LLM ICL judge]
        J --> F[피드백 유도 judge*]
        J --> P[PFN-OPE*]
    end
    E --> Q[라벨링 큐] --> G[정답 셋] --> PPI[PPI 보정*]
    E --> PPI
    PPI --> GT[배포 게이트] --> RG[실행 레지스트리] --> D[대시보드]
```

`*` = 관련 연구를 반영해 추가된 부분. 아직 구현되지 않음(§8).

사람이 손대는 곳은 보상 정의와 라벨링 큐 처리 두 곳뿐이다.

## 4. 데이터 계약: 로그 스키마 v1 (1.1)

구현: `src/rubricless/schema.py` (`rubricless schema`로 JSON Schema 출력)

| 필드 | 필수 | 설명 |
| --- | --- | --- |
| `id` | 필수 | 로그 건 고유 ID |
| `input` | 필수 | 입력 원문 |
| `output` | 필수 | 당시 배포 모델의 출력 |
| `policy_version` | 필수 | 당시 모델·프롬프트 버전 |
| `signals` | 필수 | 피드백 신호 딕셔너리 |
| `signal_status` | 필수 | `final`(신호 확정) / `pending`(아직 올 수 있음) / `none`(신호 없이 확정) |
| `timestamp` | 필수 | 생성 시각 |
| `selection_reason` | 권장 | 이 모델이 선택된 이유. 교란 보정에 필요 |
| `actor_id` | 권장 | 처리자 익명 ID. 사람별 편향 보정 |
| `ui_version` | 권장 | 피드백을 받은 화면 버전 |
| `propensity` | 선택 | 로깅 정책이 이 출력을 고를 확률 (0, 1]. 교란 보정에 필요 (1.1에서 추가) |
| `confidence` | 선택 | 모델 confidence 또는 logprob |
| `trace` | 선택 | 에이전트 결정 지점별 하위 로그 |

검증 규칙: `none`이면 signals가 비어야 하고, `final`이면 하나 이상 있어야 하며, `override=True`면 `corrected_output`이 필요하다. `pending` 레코드는 평가 샘플과 추정 컨텍스트에서 제외한다.

신호 (강한 것부터)

| 신호 | 태스크 | 의미 |
| --- | --- | --- |
| `override` + `corrected_output` | 분류, 생성 | 사람이 고친 결과. 사실상 정답 |
| `edit_distance` | 생성 | 보내기 전 고친 정도 (0~1) |
| `outcome` | 전체 | 후속 결과 |
| `escalated` | 전체 | 상위 담당/타 팀 이관 |
| `regenerated` / `discarded` | 생성 | 재생성 / 버림 |
| `accepted` | 전체 | 그대로 수락 |
| `dwell` | 전체 | 머문 시간. 약하지만 양이 많음 |

규칙: 신호 없음은 성공이 아니다. `none`의 보상은 보상 정의의 `none` 가중치로 명시한다(기본 0). 신호를 처리자 KPI로 쓰지 않는다. 스키마 변경은 버전을 올리고 어댑터에서 흡수한다.

## 5. 컴포넌트와 인터페이스

| 컴포넌트 | 모듈 | 역할 | 상태 |
| --- | --- | --- | --- |
| `LogRecord` | `schema.py` | 데이터 계약 | 구현 |
| `RewardDef` | `reward.py` | 신호 가중치 → 보상, 버전 해시 | 구현 |
| `HardConstraint` | `constraints.py` | `(input, output) -> 위반 사유 or None` | 구현 |
| `Candidate` | `candidate.py` | 프롬프트 × 모델, 버전 해시 | 구현 |
| `JudgmentRouter` | `router.py` | 판정 순서, `match_fn` 교체 가능 | 구현 |
| `Estimator` | `estimators/` | 불일치 구간 보상 예측 (Protocol) | KNN, LLM ICL |
| `Evaluator` | `evaluator.py` | 샘플링, 캐시, 요약, 라벨링 큐, 매니페스트 | 구현 |
| `rank_agreement` | `calibration.py` | Kendall τ 순위 일치 | 구현 (PPI 예정) |
| `RunRegistry` | `registry.py` | 매니페스트 저장·로드·목록 | 구현 |
| `SignalAdapter` | — | 서비스 로그 → `LogRecord` | 미구현 |
| `ConfoundingCorrector` | — | 선택 이유로 재가중 | 미구현 |
| `Gate` | — | 통과/보류/추가 라벨 | 미구현 |

판정 순서

1. 하드 제약 위반 → 실패 보상 (`constraint`)
2. `match_fn(output, logged_output)` → 로그의 관측 보상 (`exact`)
3. `corrected_output` 있음 → 정답과 비교 (`gold`). 맞으면 정답 출력이 로그에서 실제로 받는 보상(추정기 예측), 틀리면 이 레코드에서 틀린 로그 출력이 받은 관측 보상. "정답이면 항상 수락"처럼 가정한 최대 보상을 쓰면 운영 모델과 다르게 답하기만 해도 점수가 오른다
4. 나머지 → 추정기 (`estimated`)

추정기 규격

```python
class Estimator(Protocol):
    name: str  # 버전 포함
    def predict(self, x: str, y: str,
                ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float: ...
```

추정기는 정정된 이웃도 증거로 쓴다: 이웃이 `y`가 아닌 정답으로 정정됐다면 그곳에서 `y`는 틀린 출력이고 그 레코드의 관측 보상을 받는다. 이게 없으면 틀린 출력은 그 출력이 우연히 맞았던 먼 입력만 보고 낙관적으로 추정된다.

게이트 규칙 (예정). 기준은 후보별 독립 구간이 아니라 같은 레코드에서 잰 **짝지은 차이** Δ = 후보 보상 − 로그 보상(`delta_ci95`, 구현됨)이다. 운영 모델은 전부 관측 보상(`exact`)을 받고 추정 편향은 도전자에게만 들어가므로, 독립 구간을 비교하면 안 된다.

- PPI 보정한 Δ 하한 > 0 → 통과
- 구간이 0을 포함 → 라벨링 큐에서 추가 라벨 후 재실행
- Δ 상한 < 0 → 보류
- PPI 전에는 자동 통과 없음. 데모에서 A/A 잔여 편향은 +0.02~0.04 (`test_aa_same_quality_candidate_is_not_better_than_logged_policy`)
- `estimated` 비중이 높을수록 Δ는 추정기 품질에 좌우된다. 매니페스트의 `kinds`를 함께 본다

교란과 지지 범위(overlap). 운영 정책이 하나이고 결정적이면, 로그에는 다른 출력이 받았을 보상이 없다. `selection_reason` 재가중이나 IPS는 여러 정책이 알려진 확률로 섞여 배포됐을 때(`propensity` 기록)만 가능하다. 그 전까지 교란 보정은 하지 않고, 소량 탐색 트래픽이나 섀도 로깅을 권장한다. 사람의 피드백은 운영 출력을 보고 남긴 것이라 그 출력에 끌린다(anchoring)는 점도 한계로 둔다.

## 6. 태스크 유형별 적용

| 유형 | 주 판정 | 핵심 신호 | 추정기 | 난점 |
| --- | --- | --- | --- | --- |
| 분류·라우팅·추출 | exact, gold | override + 정정 | KNN, LLM ICL | 조용한 오류 |
| 자유 생성 | estimated | 편집 거리, 최종본, 재생성 | 피드백 유도 judge, PFN-OPE | 일치 기준, judge 편향 |
| 에이전트 | 결정 지점별 exact/gold + 궤적 estimated | 작업 결과, 결정 지점 정정 | 결정 지점: 분류용 / 궤적: 재생 기반 | 환경 상호작용, 원인 귀속 |
| 피드백 거의 없음 | gold | 소량 라벨 | 없음 (PPI 축소 모드) | 신호 부재 |

에이전트: 궤적을 결정 지점(도구 선택, 분기, 사람 이관, 종료)으로 쪼개 분류처럼 평가한다. 궤적 전체는 샌드박스 재생 → 섀도 모드 → 소량 카나리 순으로 올린다.

생성: 사람이 쓴 루브릭 대신 "고쳐 쓴 출력 vs 그대로 쓴 출력"의 차이에서 기준을 추출해 judge에 넣는다. 추출 기준은 데이터 스냅샷 버전과 함께 저장하고, 데이터가 바뀌면 다시 추출한다.

생성의 한계: 출력이 로그와 일치하는 일이 거의 없어 대부분 `estimated`가 된다. 이때 평가는 사실상 LLM judge와 그 judge가 쓰는 기준에 달려 있고, 루브릭 생성 진영(§7)과 가까워진다. 차이는 기준이 로그 데이터에서 추출되고 버전으로 남는다는 점뿐이다. 또 `gold` 판정이 `match_fn`의 참/거짓이라 생성에는 맞지 않는다. 정정본과의 연속 유사도를 보상으로 쓰려면 라우터 규격 변경이 필요하고, 이는 2단계 게이트("엔진 코드 수정 없이")보다 먼저 1단계 안에서 끝내야 한다.

## 7. 관련 연구

| 계층 | 연구 | 시사점 |
| --- | --- | --- |
| 추정 | [PFN-OPE: Amortized Off-Policy Evaluation for LLMs](https://arxiv.org/abs/2610.10848) | 사전학습 평가기로 정책·보상 변화에 재학습 없이 대응 |
| 추정 | [Off-Policy Evaluation from Logged Human Feedback](https://arxiv.org/abs/2406.10030v1) | 다른 모델 응답의 피드백으로 새 모델 평가 |
| 추정 | [OTROPE](https://arxiv.org/pdf/2609.36264) | logprob 없는 블랙박스 LLM용 |
| 교란 보정 | [The Partial Testimony of Logs](https://arxiv.org/abs/2605.01311) | 모델 선택이 교란되면 로그 비교가 편향됨 |
| 보정 | [AutoEval Done Right (PPI)](https://arxiv.org/html/2403.07008) | 소량 사람 라벨로 AI 라벨 편향 보정 |
| 보정 | [Auto-Evaluation with Few Labels](https://arxiv.org/abs/2411.12665) | 라벨이 아주 적을 때의 대안 |
| 신호 | [User Feedback in Human-LLM Dialogues](https://aclanthology.org/2025.emnlp-main.133) | 암묵 피드백은 유용하지만 소음이 큼 |
| 신호 | [RLUF](https://arxiv.org/pdf/2505.14946v1) | 운영 이진 피드백으로 보상 모델 학습 |
| 에이전트 | [Diffusion World Models for OPE of LLM Agents](https://arxiv.org/pdf/2606.05558) | 월드 모델 롤아웃으로 궤적 분포 차이 대응 |
| 루브릭 생성 | [GenRubric](https://arxiv.org/pdf/2608.29856), [Rubricon](https://arxiv.org/pdf/2610.38220), [Auto-Rubric](https://arxiv.org/html/2510.17314v1) | 대안 진영. 피드백 유도 judge 설계 참고 |

PFN-OPE 초록만 직접 확인했고 나머지는 검색 요약 기준이다. 구현 전 본문 확인 필요.

## 8. 미해결 설계 과제

로드맵 1단계부터 Claude Code에서 진행한다. 순서대로:

- [x] 패키지 구조 분리, 판정 라우터 분리 (0단계)
- [x] 로그 스키마 v1 (Pydantic + JSON Schema) (0단계)
- [ ] 라이선스 확정 (Apache-2.0 제안, MIT 대안) + LICENSE 파일
- [ ] CI (GitHub Actions: pytest, ruff)
- [ ] **PPI 보정기**: 추정치 + 정답 셋 → 편향 보정 평균과 신뢰구간. 라벨이 적을 때 회귀 기반 대안 검토
- [ ] **게이트 규칙**: 설정 파일(YAML vs Python 콜백 결정 필요)
- [ ] **실행 비교 CLI**: `rubricless diff run-A run-B`
- [ ] 실제 API로 `LLMInContextEstimator` 검증
- [ ] `SignalAdapter` 규격 + 예제 어댑터 1개
- [ ] 교란 보정: `propensity`가 있는 로그에서만 재가중 (결정적 단일 정책이면 불가, §5)
- [ ] 라우터 `gold` 단계를 연속 유사도로 확장 (생성 대비, 2단계 전에)
- [ ] 시간 분할 평가: 추정 컨텍스트에서 미래 로그 제외 (드리프트 검증용)
- [ ] 생성 태스크: 임베딩 `match_fn`, `edit_distance` 보상, 최종본을 gold로
- [ ] 피드백 유도 루브릭 judge
- [ ] 에이전트 결정 지점 어댑터 (`trace`를 중첩으로 둘지 별도 테이블로 둘지 결정 필요)
- [ ] 평가기 메타 평가 + 드리프트 경보
- [ ] 비용 관리: 샘플 크기 자동 조절, 2단 추정기, 비동기 배치
- [ ] 라벨링 도구: 최소 UI vs Label Studio 연동
- [ ] PFN-OPE 플러그인 (코드·체크포인트 공개 여부 확인)
- [ ] 공개 벤치마크: HelpSteer2 등으로 보상 변화 시나리오

## 9. 로드맵

| 단계 | 내용 | 다음 단계로 가는 게이트 |
| --- | --- | --- |
| 0. 정리 | 패키지 분리, 스키마 v1, 라이선스·CI·테스트 | 데모 회귀 테스트 통과 (`test_demo_regression_gate`) |
| 1. 분류 MVP | PPI 보정, 게이트, run diff CLI, 실제 API·로그 검증 | 실제 로그 1개 태스크에서 후보 5개 이상으로 τ ≥ 0.6, 그리고 A/A 테스트 통과 (같은 품질 후보의 PPI Δ 구간이 0 포함) |
| 2. 두 번째 태스크 | 어댑터만으로 연결, 생성 지원, 피드백 유도 judge | **엔진 코드 수정 없이 연결** |
| 3. 공개와 확장 | v0.1 공개, 공개 벤치마크, 에이전트·PFN-OPE | — |

공개하지 않는 것: 실제 운영 로그와 정답 셋, 특정 회사의 신호명이나 가중치. 예제·테스트는 합성 데이터나 공개 데이터셋만 쓴다.
