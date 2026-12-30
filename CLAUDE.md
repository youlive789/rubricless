# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this is

rubricless: LLM evaluation without a detailed rubric. Criteria come from production feedback signals in logs; before launch, one short rubric file per agent (`docs/guide.en.md`) makes the first eval set. Read `docs/design.md` before any design change — it is the source of truth (Korean). Roadmap and open tasks: `docs/design.md` §8–9.

## Commands

```bash
pip install -e ".[dev]"     # core dep: pydantic only
pytest                      # pythonpath=src is set in pyproject
ruff check                  # CI runs both, on Python 3.10 and 3.13
rubricless demo --no-save     # synthetic end-to-end run
rubricless schema             # JSON Schema of LogRecord v1
rubricless generate agent.yaml --client PROVIDER:MODEL   # first eval set from the agent file
rubricless label agent.yaml inputs.jsonl   # a person labels a random draw of real inputs
rubricless score agent.yaml set.jsonl PROVIDER:MODEL[@prompt.txt] ... [--gold gold.json]
rubricless audit agent.yaml logs.jsonl PROVIDER:MODEL[@prompt.txt] ... [--check]   # may it replace production?
rubricless ab agent.yaml logs.jsonl OLD NEW [--share 0.5]   # two versions served side by side
rubricless drift agent.yaml logs.jsonl [--since DATE] [--check]   # has production changed?
rubricless compare a.jsonl b.jsonl   # blind comparison page (id, input, output)
```

## Architecture (src/rubricless)

- `schema.py` — `LogRecord` v1, the public data contract. Changing it is a versioned change (`SCHEMA_VERSION`).
- `reward.py` — `RewardDef`: signal weights → scalar reward; `version` is a hash.
- `router.py` — `JudgmentRouter`: constraint → exact (`match_fn`) → gold (`corrected_output`) → estimated. Order is a design principle; do not reorder.
- `estimators/` — plugins implementing the `Estimator` Protocol (`base.py`). New estimators go here; the engine must not need changes.
- `sources.py` — `LogSource` (how to read logs where they are), `JSONLSource`, `DecisionSource` (`logs.jsonl#name`: one kind of decision out of agent traces), `open_source`. The source is recorded in the manifest but not hashed into `run_id`. Error messages must not repeat log texts.
- `evaluator.py` — sampling, prediction cache, bootstrap CI, label queue, manifest.
- `calibration.py` — Kendall tau rank agreement; `ppi_delta`, the bias-corrected delta the gate must use; `decide` turns its interval into pass/fail/undecided. `dr_delta` does the same without gold labels, only for logs with `propensity` < 1 and overlap ≥ 0.9.
- `registry.py` — manifests; `run_id` hashes inputs only (not results). Saving different results under an existing `run_id` raises.
- `audit.py` — `DisagreementAudit`: classification only. Labels only where candidate and production disagree; anytime-valid SAFE(ε)/REGRESSION via empirical-Bernstein confidence sequences (DISCERN). No estimator. `label_from_signals` uses corrections as free labels; `accepted` stays off by default (15% rubber-stamping made an equal candidate a regression in 200/200 streams; a safe two-pass rule cost more labels, see section 9 of the record). An addition to PPI, not a replacement: it saves labels only when answers mostly agree. Its labels are not a random draw, so never use them as `gold_labels`. Check with `benchmarks/banking77/audit_replay.py` and `audit_llm.py` (needs saved predictions).
- `gate.py` — `rubricless audit`: runs candidates on a draw of the logs and asks for labels only where they differ from production, using `audit.py`. Settings are in the agent file's `gate:`. The page must never receive either answer. Candidates in one call share `alpha`.
- `ab.py` — `rubricless ab`: kept/edited/dropped for two versions served at random. No verdict when the assignment does not fit the declared shares; do not weaken that check. Repeat `benchmarks/ab/simulate.py` after changing it.
- `drift.py` — `rubricless drift`: feedback score, share of corrected or dropped outputs, and label shares since a date against before, by a Bayes factor that may be checked daily. Repeat `benchmarks/drift/simulate.py` after changing `moved`. The two feedback values get a quarter of `ALPHA` each, the labels share the rest.
- `compare.py` — `rubricless compare`: a person picks between two candidates blind. Separate from the engine; the interval must stay valid under optional stopping (`test_interval_holds_when_looking_after_every_pick`). Answers files never contain texts.
- `agent.py` — `AgentSpec`, the one file per agent (YAML via the optional `yaml` extra, or JSON). Read answers with `spec.read`, never `parse_label` directly: with `multiple: true` an answer is a set of labels in one written form.
- `generate.py` — `rubricless generate`: messages per label (half `ordinary`, half `hard`), or questions only for free text. After changing its prompts, repeat the banking77 ordering check (`docs/experiments/golden-set-banking77.md`). For screening candidates, never an accuracy score.
- `label.py` — `rubricless label`: gold labels from a person on a random draw. The page must never receive the logged output; files never contain texts.
- `score.py` — `rubricless score`: candidates on a generated or gold set. "Worse" needs the corrected paired test (`test_equal_candidates_are_rarely_called_worse`); never print accuracy for generated inputs. Free-text answer files include inputs, because `compare` needs them. `run:COMMAND@VERSION` candidates (`ProgramClient`) are the user's own agent; their answers are kept per version name.
- `web.py` — the local page server shared by `compare` and `label`.
- `demo.py` — synthetic scenario used by the CLI and the regression test.

## Invariants

- Core stays dependency-light: stdlib + pydantic. LLM SDKs, embeddings, PFN are optional extras, imported lazily.
- `pending` records are excluded from samples and estimator context. `none` status is not success.
- Estimators are never refitted when candidates or reward definitions change.
- Every result must be reproducible from its manifest: any new knob that changes results must go into the manifest (and thus `run_id`).
- `tests/test_evaluator.py::test_demo_regression_gate` is the phase 0 → 1 gate. Keep it green.
- `test_aa_same_quality_candidate_is_not_better_than_logged_policy` guards estimator bias: a candidate as accurate as production must not beat it on the PPI delta. Do not loosen it to make a change pass.
- Gold and estimated rewards come from logged data, never from assumed success values (that biased every challenger upward).
- Behaviour changes in estimators or the router must bump `__version__` or the estimator `name`; `run_id` does not hash code, so the registry will otherwise refuse the new results.
- PPI `gold_labels` must be a random draw of settled logs, never labels from the label queue.
- Check estimator changes on both the demo and `benchmarks/banking77/coverage.py`; a KNN rule tuned on the demo alone failed badly with 77 labels.
- `benchmarks/fewlabels/run.py` repeats the classification checks on Korean data with 8 labels and on multi-label data; use it as the second dataset for changes to `audit`, PPI, `generate` or `drift`.
- No real production logs or company-specific signal names in the repo.
- Platform (`docs/design.md` §10): decided on 2026-12-29 not to build it. If it is ever revived, it is a separate package. Production logs and input texts never go into its DB: a runner in the user's environment reads them through `LogSource` plugins (for runs and for labeling text), and the platform stores only source descriptors, record ids and hashes.

## Docs

- `docs/guide.ko.md` and `docs/guide.en.md` (writing the rubric file, then generate → score/compare → label) are kept in sync too; the README only summarises them.
- `README.md` (English) and `README.ko.md` (Korean) are kept in sync: change both together.
- Architecture images are generated: edit `docs/assets/make_architecture.py`, then run it to rewrite `architecture.{en,ko}.svg`. Dashed boxes mean "not built" (planned or on hold); update them as features land.

## Notes

- Ported from a single-file prototype (`rfe.py`). One intentional change: KNN tie-breaking no longer prefers higher rewards (it was a bias), so demo scores differ slightly from the prototype; rankings are unchanged.
- The Anthropic/OpenAI clients have not been run against real APIs yet. `OllamaClient` and `ClaudeCodeClient` have. `LLMInContextEstimator` beat KNN with Haiku on banking77 but not with Qwen3 4B (`docs/experiments/llm-estimator-banking77.md`); check `fell_back` before calling a result an LLM result.
- License: Apache-2.0, for the core and the platform alike.
