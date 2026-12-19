"""Evaluator: runs candidates over a log sample and produces a versioned manifest."""
from __future__ import annotations

import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from . import __version__
from .calibration import GoldSet, gold_accuracy, rank_agreement
from .candidate import Candidate, parse_label
from .constraints import HardConstraint
from .estimators.base import Estimator
from .registry import RunRegistry, make_run_id
from .reward import RewardDef
from .router import KINDS, Judgment, JudgmentRouter, MatchFn, exact_match
from .schema import SCHEMA_VERSION, LogRecord
from .utils import stable_hash


@dataclass
class CandidateResult:
    name: str
    version: str
    value: float
    ci95: tuple[float, float]
    delta: float                     # paired vs the logged policy on the same records
    delta_ci95: tuple[float, float]
    kinds: dict[str, int]
    judgments: list[Judgment] = field(repr=False, default_factory=list)


class Evaluator:
    def __init__(self, labels: Optional[list[str]], estimator: Estimator,
                 constraints: Optional[list[HardConstraint]] = None,
                 match_fn: MatchFn = exact_match,
                 cache_path: Optional[str] = None,
                 registry: Optional[RunRegistry] = None,
                 n_bootstrap: int = 300):
        self.labels = labels
        self.estimator = estimator
        self.constraints = constraints
        self.match_fn = match_fn
        self.cache_path = cache_path
        self.registry = registry
        self.n_bootstrap = n_bootstrap
        self._cache: dict[str, str] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                self._cache = json.load(f)

    # -- predictions, cached per (candidate version, input) -----------------
    def predict(self, cand: Candidate, text: str) -> str:
        key = f"{cand.version}:{stable_hash(text)}"
        if key not in self._cache:
            raw = cand.raw_predict(text, self.labels)
            self._cache[key] = parse_label(raw, self.labels) if self.labels else raw
        return self._cache[key]

    def _save_cache(self) -> None:
        if self.cache_path:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False)

    # -- main entry ----------------------------------------------------------
    def run(self, candidates: Sequence[Candidate], logs: Sequence[LogRecord],
            reward_def: RewardDef, n_sample: int = 200, seed: int = 0,
            gold_set: Optional[GoldSet] = None) -> dict:
        if not candidates:
            raise ValueError("no candidates")
        eligible = [r for r in logs if r.signal_status != "pending"]
        if len(eligible) < 2:
            raise ValueError("need at least two logs with settled feedback")

        rng = random.Random(seed)
        sample = rng.sample(eligible, min(n_sample, len(eligible)))
        rewards = [reward_def.score(r.signals) for r in eligible]
        index = {r.id: i for i, r in enumerate(eligible)}
        logged = [rewards[index[r.id]] for r in sample]
        router = JudgmentRouter(reward_def, self.estimator, self.constraints, self.match_fn)

        results: list[CandidateResult] = []
        for cand in candidates:
            judgments = []
            for rec in sample:
                i = index[rec.id]
                # ponytail: context includes later logs; add a time split when drift matters
                ctx = eligible[:i] + eligible[i + 1:]
                ctx_rw = rewards[:i] + rewards[i + 1:]
                judgments.append(router.judge(rec, self.predict(cand, rec.input), ctx, ctx_rw))
            results.append(self._summarize(cand, judgments, logged, rng))
        self._save_cache()

        to_label = self._label_queue(sample, results)
        calibration = None
        if gold_set:
            acc = {c.name: gold_accuracy(lambda x, c=c: self.predict(c, x), gold_set)
                   for c in candidates}
            calibration = rank_agreement({r.name: r.value for r in results}, acc)
            calibration["gold_n"] = len(gold_set)
            self._save_cache()

        manifest = {
            "run_id": None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rubricless_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "log_window": {"n_total": len(logs), "n_eligible": len(eligible),
                           "hash": stable_hash([r.model_dump(mode="json") for r in logs])},
            "reward_def": reward_def.to_dict(),
            "estimator": self.estimator.name,
            "constraints": [c.__name__ for c in (router.constraints or [])],
            "match_fn": self.match_fn.__name__,
            "candidates": {c.name: c.version for c in candidates},
            "labels": self.labels,
            "n_sample": len(sample),
            "seed": seed,
            "n_bootstrap": self.n_bootstrap,
            "gold_set_hash": stable_hash(list(gold_set)) if gold_set else None,
            "results": {r.name: {"value": round(r.value, 4),
                                 "ci95": [round(x, 4) for x in r.ci95],
                                 "delta": round(r.delta, 4),
                                 "delta_ci95": [round(x, 4) for x in r.delta_ci95],
                                 "kinds": r.kinds} for r in results},
            "calibration": calibration,
            "to_label_count": len(to_label),
        }
        manifest["run_id"] = make_run_id(manifest)
        if self.registry is not None:
            self.registry.save(manifest, to_label)
        return manifest

    # -- helpers ------------------------------------------------------------
    def _summarize(self, cand: Candidate, judgments: list[Judgment],
                   logged: list[float], rng: random.Random) -> CandidateResult:
        """Bootstrap CI of the value and of the paired difference vs the logged reward.

        The gate must use delta_ci95: separate CIs ignore that candidate and logged
        policy are scored on the same records. Estimator error is not in either CI
        (PPI, planned).
        """
        vals = [j.reward for j in judgments]
        diffs = [v - l for v, l in zip(vals, logged)]
        n = len(vals)
        resamples = [rng.choices(range(n), k=n) for _ in range(self.n_bootstrap)]

        def ci(xs: list[float]) -> tuple[float, float]:
            boots = sorted(statistics.fmean(xs[i] for i in ix) for ix in resamples)
            return boots[int(0.025 * self.n_bootstrap)], boots[int(0.975 * self.n_bootstrap) - 1]

        kinds = {k: 0 for k in KINDS}
        for j in judgments:
            kinds[j.kind] += 1
        return CandidateResult(cand.name, cand.version, statistics.fmean(vals), ci(vals),
                               statistics.fmean(diffs), ci(diffs), kinds, judgments)

    @staticmethod
    def _label_queue(sample: Sequence[LogRecord],
                     results: Sequence[CandidateResult]) -> list[dict]:
        """Records where candidates disagree and at least one relied on estimation."""
        by_id = {r.id: r for r in sample}
        outputs: dict[str, dict[str, str]] = {}
        estimated: set[str] = set()
        for res in results:
            for j in res.judgments:
                outputs.setdefault(j.record_id, {})[res.name] = j.output
                if j.kind == "estimated":
                    estimated.add(j.record_id)
        return [{"id": rid, "input": by_id[rid].input, "outputs": outs}
                for rid, outs in outputs.items()
                if len(set(outs.values())) > 1 and rid in estimated]


def format_report(m: dict) -> str:
    lines = [
        f"=== {m['run_id']}  reward={m['reward_def']['version']} ({m['reward_def']['note']})"
        f"  estimator={m['estimator']}",
        f"logs={m['log_window']['n_total']} eligible={m['log_window']['n_eligible']}"
        f" (hash {m['log_window']['hash']})  sample={m['n_sample']}",
        f"{'candidate':<14}{'value':>8}  {'95% CI':<18}{'Δ logged':>9}  {'Δ 95% CI':<18}"
        f"{'exact':>6}{'gold':>6}{'est':>6}{'bad':>5}",
    ]
    for name, r in sorted(m["results"].items(), key=lambda kv: -kv[1]["value"]):
        k = r["kinds"]
        lines.append(
            f"{name:<14}{r['value']:>+8.3f}  [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  "
            f"{r['delta']:>+9.3f}  [{r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f}]  "
            f"{k['exact']:>6}{k['gold']:>6}{k['estimated']:>6}{k['constraint']:>5}")
    c = m.get("calibration")
    if c:
        lines.append(f"gold acc: {c['gold_accuracy']}  tau={c['rank_agreement_kendall_tau']}"
                     f"  trusted={c['trusted']}")
    lines.append(f"label queue: {m['to_label_count']}")
    return "\n".join(lines)
