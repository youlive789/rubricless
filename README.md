<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="rubricless" width="340">
  </picture>
</p>

<p align="center">
  <strong>Rubric-free LLM evaluation from production feedback.</strong><br>
  Let your users' corrections, escalations and edits define "good" — not a rubric that goes stale.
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

Only step 4 needs a model, and only on the slice where candidates disagree with production. Each candidate is compared with production as a paired difference on the same records (`delta_ci95`), and an A/A test checks that a candidate as good as production does not look better. That raw difference carries estimator bias, so pass `gold_labels` (correct outputs for a random draw of logged records) to get the bias-corrected `ppi` delta, whose interval includes estimator error; release decisions should use only this one. A small gold set also checks whether the estimator ranks candidates correctly. Every run is saved as a manifest whose `run_id` is a hash of all its inputs (log contents, reward definition, estimator, constraints, candidates, sampling, code version); results are not hashed, and the registry refuses to save different results under the same `run_id`.

The only things a person defines are **a few signal weights** and **a minimal set of hard constraints**.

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

Describe the agent in one short file:

```yaml
agent: support ticket router
description: Sends online shop messages to the right team.
output:                      # fixed labels; write `output: text` for free-form replies
  shipping: where is it, delays, address changes
  refund: refunds, returns, exchanges
  other: anything else
```

```bash
pip install -e ".[yaml]"
rubricless generate router.yaml --client anthropic:MODEL   # writes router.eval.jsonl
rubricless label router.yaml logs.jsonl                    # a person labels 100 real inputs, one per screen
```

`generate` writes messages for every label, before any real input exists. In [our banking77 test](docs/experiments/golden-set-banking77.md) such a set put clearly different candidates in the right order, but it could not separate close ones and its accuracy numbers were off by up to 16 points: use it to drop clearly worse candidates, not as a score. Use a writer model that is not itself a candidate. For `output: text` it writes the messages only, half of them situations that strain the optional `principles`; judge the candidates' answers with `compare` below. The client can also be `openai:`, `ollama:` or `claude-code:` (your own Claude Code login, for personal use).

`label` draws real inputs at random and never shows the logged output, because people follow an answer they can see. The result is a golden set and also the `gold_labels` used below. Labels are saved with record ids but no texts.

`score` runs candidates on either kind of set. A candidate is a model, or a model with your own system prompt in a file:

```bash
rubricless score router.yaml router.eval.jsonl ollama:qwen3:8b anthropic:MODEL@prompt-v5.txt
rubricless score router.yaml logs.jsonl anthropic:MODEL@prompt-v5.txt --gold runs/gold-ID.json   # real inputs, next to the logged output
```

It marks the candidates that are clearly worse than the best one and says "not told apart" for the rest. In a check with 100 labeled banking77 messages, candidates about 20 points behind were caught in 81–95% of draws and ones within 4 points were wrongly marked in at most 1%. Percentages are shown only for real inputs. For free text it saves each candidate's answers and prints the `compare` command to run next. Answers are kept, so a rerun asks only for what is missing; for free text those files include the inputs.

## No logs yet, or no single right answer?

Before launch there is no feedback to learn from, and for free-form text (drafts, support replies) the router above cannot tell candidates apart. `rubricless compare` lets a person decide instead: it shows two candidates' answers side by side without saying which is which, and asks one question, "which is better?"

```bash
rubricless compare prompt-v4.jsonl prompt-v5.jsonl            # opens a page on this computer only
rubricless compare prompt-v4.jsonl prompt-v5.jsonl --report   # result so far
```

Each file has one JSON object per line with `id`, `input` and `output`; records are matched on `id`. Choices are saved as you go, with record ids but no texts, so you can stop and resume. The interval stays valid whenever you stop, and the report says "not known yet" rather than naming a winner too early. Expect roughly 60 decided pairs to settle a 70:30 preference and about 280 for 60:40. An output that is not an answer at all can be marked as such: it counts as a loss and is reported separately.

## Usage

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
estimator = LLMInContextEstimator(client)   # falls back to KNN on parse errors
```

## Log schema

The schema is the project's public contract. Any service that writes these fields can be evaluated.

| Field | Required | Description |
| --- | --- | --- |
| `id`, `input`, `output` | yes | the logged interaction |
| `policy_version` | yes | model and prompt version that produced `output` |
| `signals` | yes | feedback, e.g. `accepted`, `override` + `corrected_output`, `escalated`, `edit_distance` |
| `signal_status` | yes | `final`, `pending` (feedback may still arrive) or `none` (settled with no feedback — **not** a success) |
| `timestamp` | yes | when it happened |
| `selection_reason` | recommended | why this model served the request (for confounding correction) |
| `actor_id`, `ui_version` | recommended | who gave feedback, on which screen |
| `propensity` | optional | probability the logging policy chose this output; required for confounding correction |
| `confidence`, `trace` | optional | model confidence; per-step records for agents |

Full specification: [docs/design.md](docs/design.md#4-데이터-계약-로그-스키마-v1).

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
| `LLMInContextEstimator` | available, not yet validated on real APIs | logged examples in context, predicts the new reward |
| Feedback-derived judge | planned | extracts criteria from edited vs. accepted outputs |
| PFN-OPE | planned | pretrained amortized OPE estimator |

## Roadmap

| Phase | Scope | Gate to the next phase |
| --- | --- | --- |
| **0. Foundation** ✅ | package layout, log schema v1, tests | demo regression test passes |
| **1. Classification MVP** | PPI calibration, release gate, `rubricless diff`, real API validation | rank agreement τ ≥ 0.6 on one real task with ≥ 5 candidates, and the A/A test passes |
| **2. Second task** | signal adapters, generation tasks, feedback-derived judge | a new task plugs in **without engine changes** |
| **3. Release & extend** | v0.1 on PyPI, public benchmark, agents, PFN-OPE | — |

Open design questions are tracked in [docs/design.md §8](docs/design.md#8-미해결-설계-과제).

## Related work

- [Amortized Off-Policy Evaluation for LLMs (PFN-OPE)](https://arxiv.org/abs/2610.10848)
- [Off-Policy Evaluation from Logged Human Feedback](https://arxiv.org/abs/2406.10030)
- [AutoEval Done Right: Using Synthetic Data for Model Evaluation (PPI)](https://arxiv.org/abs/2403.07008)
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
