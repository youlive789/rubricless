<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="rubricless" width="340">
  </picture>
</p>

<p align="center">
  <strong>LLM evaluation from production feedback, without a detailed rubric.</strong><br>
  Start from one short file; from then on your users' corrections, escalations and edits define "good".
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Status: alpha">
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0">
</p>

<p align="center">
  <b>English</b> · <a href="README.ko.md">한국어</a>
</p>

---

## Why

Most LLM evaluation starts with a rubric: someone writes detailed criteria, labels an eval set, and scores new models against it. In practice:

- **Rubrics turn into rule-based code.** Every edge case becomes another criterion.
- **Eval sets go stale.** Real traffic drifts away from them within weeks.
- **"Good" keeps changing.** Each business change means rewriting the rubric and relabeling.

rubricless moves the criteria somewhere else: into the **feedback your system already collects** — a person overriding an output, escalating a ticket, rewriting a draft, or accepting it as is. Candidate prompts and models are compared offline against these logs, and the evaluator is never refitted when candidates or the reward definition change.

Before there is any feedback, you write one short file per agent and screen candidates on an eval set made from it.

| | One right answer (classification, extraction) | No single right answer (drafts, support replies) |
| --- | --- | --- |
| **Before launch** | `generate` → `score` | `generate` → `score` → `compare` |
| **In production** | `label` 100 inputs → `score --gold`, and `Evaluator` with the logs; `audit` after a small prompt change | `score` → `compare` on real messages; `ab` when both versions are served |

The approach builds on off-policy evaluation (OPE), in particular the setting of [PFN-OPE](https://arxiv.org/abs/2610.10848), and corrects its estimates with a small, continuously refreshed gold set.

## How it works

<p align="center">
  <img src="docs/assets/architecture.en.svg" alt="rubricless architecture" width="860">
</p>

For every candidate output, the judgment router assigns a reward in a fixed order:

| Step | When | Reward |
| --- | --- | --- |
| 1. Constraint | a hard rule is violated (e.g. invalid label) | failure |
| 2. Exact | the output matches what was logged | the observed reward, as-is |
| 3. Gold | a person corrected the logged output | correct: what the correct output earns in the logs; wrong: what the logged wrong output earned |
| 4. Estimate | anything else | predicted by a pluggable estimator |

Only step 4 needs a model, and only on the slice where candidates disagree with production. Each candidate is compared with production as a paired difference on the same records (`delta_ci95`), and an A/A test checks that a candidate as good as production does not look better. That raw difference carries estimator bias, so pass `gold_labels` (correct outputs for a random draw of logged records) to get the bias-corrected `ppi` delta, whose interval includes estimator error; release decisions should use only this one (`decision` in the manifest). If several models were served at random and `propensity` was logged, the bias is corrected without any gold label ([test](docs/experiments/mixed-policies-banking77.md), Korean). A small gold set also checks whether the estimator ranks candidates correctly. Every run is saved as a manifest whose `run_id` is a hash of all its inputs (log contents, reward definition, estimator, constraints, candidates, sampling, code version); results are not hashed, and the registry refuses to save different results under the same `run_id`.

The only things a person defines are **a few signal weights**, **a minimal set of hard constraints** and, at the start, **one short rubric file**.

## Quickstart

```bash
git clone https://github.com/youlive789/rubricless && cd rubricless
pip install -e ".[dev]"

rubricless demo        # synthetic classification scenario, no API key needed
rubricless schema      # print the log schema (JSON Schema)
pytest
```

The demo compares three candidates on 1,500 synthetic support-ticket logs, then switches the reward definition and re-ranks them without refitting anything.

## Starting a new agent

With no production logs yet, start from **one short rubric file**. It is not a detailed scoring sheet: only what the agent does and its labels (for free text, three to five principles that must hold).

```yaml
# router.yaml
agent: support ticket router
description: Sends messages from online shop customers to the right team.
output:                      # fixed labels; for free-form replies write `output: text` and `principles:`
  shipping: delivery status, delays, address changes. Pickup of returned goods is refund
  refund: refunds, returns, exchanges, including pickup of returned goods
  other: anything else
```

```bash
pip install -e ".[yaml]"
rubricless generate router.yaml --client anthropic:MODEL                       # eval set: router.eval.jsonl
rubricless score router.yaml router.eval.jsonl ollama:qwen3:8b ollama:qwen3:8b@v2.txt
rubricless label router.yaml logs.jsonl                                        # after launch: a person labels 100 real inputs
rubricless score router.yaml logs.jsonl ollama:qwen3:8b --gold runs/gold-ID.json
```

The **[getting started guide](docs/guide.en.md)** covers how to write the rubric, a prompt that lets an LLM draft it, how to check the generated set, and how to choose a candidate.

| Command | What it does | Good to know |
| --- | --- | --- |
| `generate` | makes a first eval set from the rubric file: messages with labels (half of them hard on purpose), or messages only for free text | for dropping clearly worse candidates; in [our test](docs/experiments/golden-set-banking77.md) its accuracy numbers were off by up to 16 points |
| `score` | runs candidates and marks those clearly worse than the best one; `--misses` lists what they got wrong; for free text it collects answers for `compare`; `run:COMMAND@VERSION` tests your own agent, with its retrieval and tools | shows percentages only for real inputs; free-text answer files include the inputs |
| `label` | a person labels a random draw of real inputs; the result is a golden set and the `gold_labels` used below | never shows the logged output, never saves texts |
| `audit` | on production logs, asks for a label only where a candidate and production differ, and says whether you may switch | shows neither answer; name all candidates in one command |
| `compare` | shows two candidates' answers blind and asks only "which is better?" | valid whenever you stop; about 60 decided pairs settle 70:30, about 280 settle 60:40 |
| `ab` | compares how often people keep, edit or drop the output of two versions served at random | valid whenever you look; gives no verdict if the split was not random or not as declared; a score gap of 0.1 needs about 1,000 records ([simulation](docs/experiments/ab-simulation.md), Korean) |
| `drift` | says when production changed since a date: the feedback score, how often people correct or drop the output, or how often each label is given | may run every day without piling up false alarms; says what moved, not why; small changes need thousands of logs |
| `diff` | compares two saved runs | shows which inputs changed first; `rubricless runs` lists the ids |

The router above cannot tell candidates apart on free text (drafts, support replies), so a person decides with `compare`. It also takes your own answer files: one JSON object per line with `id`, `input` and `output`.

## Usage: comparing on production logs

Logs are read where they are. If yours look different, convert them with `adapt` and pass the source in place of `logs`: `JSONLSource("raw.jsonl", adapt=lambda r: {"id": r["no"], ...})`. For S3 or an internal store, write a small class with the `LogSource` methods (`describe`, `read`, `fetch`).

```python
from rubricless import (Candidate, Evaluator, KNNEstimator, LogRecord,
                        RewardDef, RunRegistry, format_report)

# 1. Logs in the standard schema
logs = [
    LogRecord(id="t-1", input="Refund for a double card charge", output="billing",
              policy_version="prod-v3", signals={"accepted": True},
              signal_status="final", timestamp="2026-12-01T09:00:00"),
    LogRecord(id="t-2", input="Can't log in after password reset", output="billing",
              policy_version="prod-v3",
              signals={"override": True, "corrected_output": "account"},
              signal_status="final", timestamp="2026-12-01T09:05:00"),
    # ...
]

# 2. What "good" means: a few signal weights, not a rubric
reward = RewardDef({"accepted": 1, "override": -1, "escalated": -2})

# 3. Candidates to compare (any LLM client, or a plain function)
candidates = [
    Candidate("prompt-v4", system_prompt="Classify the ticket.", client=my_client),
    Candidate("prompt-v5", system_prompt="Classify the ticket. Think about ...", client=my_client),
]

ev = Evaluator(labels=["billing", "technical", "account", "other"],
               estimator=KNNEstimator(), registry=RunRegistry("runs"))
manifest = ev.run(candidates, logs, reward, n_sample=400, gold_set=gold_set,
                  gold_labels={"t-2": "account"})   # random draw of logs; 10+ right and 10+ wrong
print(format_report(manifest))
```

To use a real model, install an extra and pass a client:

```bash
pip install -e ".[anthropic]"   # or ".[openai]"
```

```python
from rubricless import AnthropicClient, LLMInContextEstimator

client = AnthropicClient("<model-id>")
estimator = LLMInContextEstimator(client)   # KNN and a warning when a reply cannot be read
```

### After a small prompt change

In classification, a log where the new candidate and production give the same answer cannot make either one better, whatever the right label is. `audit` asks for a label **only where the answers differ** and ends in PASS (you can switch) or FAIL (it got worse). It stops as soon as the answer is known. Write the tolerance into the rubric file before you see any result.

```yaml
gate:
  max_worse: 0.05            # at most 5 points more errors (default 0.02)
  costs:                     # optional: sending a refund to shipping counts as three mistakes
    refund: {shipping: 3}
```

```bash
rubricless audit router.yaml logs.jsonl ollama:qwen3:8b@v2.txt          # label in the browser
rubricless audit router.yaml logs.jsonl ollama:qwen3:8b@v2.txt --check  # for CI: exit code 1 unless it passes
```

In [our test on local LLMs](docs/experiments/disagreement-audit-replay.md) (Korean; 30 pairs of Qwen3 candidates, simulated feedback) no verdict was wrong. Changing only the prompt of the 8B model changed 10% of its answers, and it passed after about 39 labels over about 390 logs. `audit` saves little when candidates differ a lot, and a candidate about 3 points worse often stayed undecided after 1,500 logs. It has not been tested on real production logs.

## Log schema

The schema is the project's public contract. Any service that writes these fields can be evaluated.

| Field | Required | Description |
| --- | --- | --- |
| `id`, `input`, `output` | yes | the logged interaction |
| `policy_version` | yes | model and prompt version that produced `output` |
| `signals` | yes | feedback, e.g. `accepted`, `override` + `corrected_output`, `escalated`, `edit_distance` (0 to 1, the share of the output that was changed; 0 means sent as it was) |
| `signal_status` | yes | `final`, `pending` (feedback may still arrive) or `none` (settled with no feedback — **not** a success) |
| `timestamp` | yes | when it happened |
| `selection_reason` | recommended | why this model served the request (for confounding correction) |
| `actor_id`, `ui_version` | recommended | who gave feedback, on which screen |
| `propensity` | optional | probability the logging policy chose this output; required for confounding correction |
| `confidence`, `trace` | optional | model confidence; per-step records for agents |

Full specification: [docs/design.md](docs/design.md#4-데이터-계약-로그-스키마-v1-11).

## Estimators

Estimators are plugins behind one interface:

```python
class Estimator(Protocol):
    name: str
    def predict(self, x: str, y: str, ctx: Sequence[LogRecord], rewards: Sequence[float]) -> float: ...
```

| Estimator | Status | Notes |
| --- | --- | --- |
| `KNNEstimator` | available | offline baseline; nearest inputs that logged the same output. Biased on its own; use with PPI |
| `LLMInContextEstimator` | available | logged examples in context, predicts the new reward. Told right from wrong answers better than KNN with Claude Haiku on one dataset, but not with Qwen3 4B ([test](docs/experiments/llm-estimator-banking77.md), Korean). With 100 gold labels it did not narrow the corrected interval, so KNN is enough there ([test](docs/experiments/few-labels.md), Korean); the `anthropic` and `openai` clients have not been run against the real APIs |
| Feedback-derived judge | on hold | extracts criteria from people's choices; [our experiments](docs/experiments/helpsteer2-concept.md) gave no evidence that it beats simple methods |
| PFN-OPE | blocked | pretrained amortized OPE estimator; no public code or checkpoint found (December 2026) |

## Roadmap

| Phase | Scope | Gate to the next phase |
| --- | --- | --- |
| **0. Foundation** ✅ | package layout, log schema v1, tests | demo regression test passes |
| **1. Classification MVP** (in progress) | PPI calibration ✅, early-stage commands (`generate`, `score`, `label`, `compare`) ✅, switch decision (`audit`) with a gate ✅, `rubricless diff` ✅, drift alert (`drift`) ✅, validation on real logs | rank agreement τ ≥ 0.6 on one real task with ≥ 5 candidates, and the A/A test passes |
| **2. Second task** | log source plugins ✅, production comparison for free text (`ab`) ✅ | a new task plugs in **without engine changes** |
| **3. Release & extend** | v0.1 on PyPI, decision points of agents ✅, PFN-OPE | — |

Open design questions are tracked in [docs/design.md §8](docs/design.md#8-미해결-설계-과제).

## Related work

- [Amortized Off-Policy Evaluation for LLMs (PFN-OPE)](https://arxiv.org/abs/2610.10848)
- [Off-Policy Evaluation from Logged Human Feedback](https://arxiv.org/abs/2406.10030)
- [AutoEval Done Right: Using Synthetic Data for Model Evaluation (PPI)](https://arxiv.org/abs/2403.07008)
- [Pay Only for Disagreement (DISCERN)](https://arxiv.org/abs/2609.17560): the method behind `audit`
- [The Partial Testimony of Logs: Evaluation under Confounded Model Choice](https://arxiv.org/abs/2605.01311)

More in [docs/design.md §7](docs/design.md#7-관련-연구).

## Contributing

The project is at an early stage, and design feedback is as welcome as code. Before a pull request:

- Read [docs/design.md](docs/design.md) — especially the design principles and the judgment order.
- Keep the core dependency-light (stdlib + pydantic); SDKs go into optional extras.
- Keep `pytest` green, including `test_demo_regression_gate`.
- Never commit real production logs. Use synthetic or public data.

## License

[Apache-2.0](LICENSE). The core library and the planned platform use the same license.
