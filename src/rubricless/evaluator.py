"""Evaluator: runs candidates over a log sample and produces a versioned manifest."""
from __future__ import annotations

import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional, Sequence, Union

from . import __version__
from .audit import cost_matrix
from .calibration import GoldSet, LabeledDelta, ServedDelta, decide, dr_delta, gold_accuracy, ppi_delta, rank_agreement
from .candidate import Candidate, parse_label
from .constraints import HardConstraint
from .estimators.base import Estimator
from .registry import RunRegistry, make_run_id
from .reward import RewardDef
from .router import KINDS, Judgment, JudgmentRouter, MatchFn, exact_match
from .schema import SCHEMA_VERSION, LogRecord
from .sources import LogSource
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
    ppi: Optional[dict] = None       # bias-corrected delta; needs gold_labels
    dr: Optional[dict] = None        # bias-corrected delta; needs logs of several policies with propensity

WORKERS = 4  # calls to one candidate at the same time


class Evaluator:
    def __init__(self, labels: Optional[list[str]], estimator: Estimator,
                 constraints: Optional[list[HardConstraint]] = None,
                 match_fn: MatchFn = exact_match,
                 cache_path: Optional[str] = None,
                 registry: Optional[RunRegistry] = None,
                 n_bootstrap: int = 300,
                 costs: Optional[dict[str, dict[str, float]]] = None):
        """costs: right label -> wrong answer -> how bad, as in the agent file's `gate.costs`. Used by PPI only."""
        self.labels = labels
        self.estimator = estimator
        self.constraints = constraints
        self.match_fn = match_fn
        self.cache_path = cache_path
        self.registry = registry
        self.n_bootstrap = n_bootstrap
        self.costs = costs or {}
        self._cost = cost_matrix({(out, right): c for right, row in self.costs.items() for out, c in row.items()})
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
    def run(self, candidates: Sequence[Candidate], logs: Union[Sequence[LogRecord], LogSource],
            reward_def: RewardDef, n_sample: int = 200, seed: int = 0,
            gold_set: Optional[GoldSet] = None,
            gold_labels: Optional[dict[str, str]] = None,
            split_at: Optional[datetime] = None) -> dict:
        """gold_labels: {record id: correct output} for a RANDOM draw of settled logs.

        Do not pass labels from the label queue: it only holds disagreements, and PPI
        would be biased. Labeled records outside the sample are judged as well.

        split_at: judge only records from this time on, with only earlier records as context.
        Without it the estimator also sees logs from after the record, which hides drift.
        Labels from before the split are left out.
        """
        if not candidates:
            raise ValueError("no candidates")
        source = logs.describe() if isinstance(logs, LogSource) else None
        logs = list(logs.read() if isinstance(logs, LogSource) else logs)
        eligible = [r for r in logs if r.signal_status != "pending"]
        if len(eligible) < 2:
            raise ValueError("need at least two logs with settled feedback")
        judged = eligible if split_at is None else [r for r in eligible if r.timestamp >= split_at]
        if not judged or (split_at is not None and len(judged) == len(eligible)):
            raise ValueError("split_at needs settled logs on both sides")
        past = None if split_at is None else [i for i, r in enumerate(eligible) if r.timestamp < split_at]

        rng = random.Random(seed)
        sample = rng.sample(judged, min(n_sample, len(judged)))
        rewards = [reward_def.score(r.signals) for r in eligible]
        index = {r.id: i for i, r in enumerate(eligible)}
        logged = [rewards[index[r.id]] for r in sample]
        gold_labels = gold_labels or {}
        unknown = [i for i in gold_labels if i not in index]
        if unknown:
            raise ValueError(f"gold_labels has {len(unknown)} ids that are not settled logs, "
                             f"e.g. {unknown[0]!r}")
        if split_at is not None:
            gold_labels = {i: y for i, y in gold_labels.items() if eligible[index[i]].timestamp >= split_at}
        in_sample = {r.id for r in sample}
        extra = [eligible[index[i]] for i in sorted(gold_labels) if i not in in_sample]
        router = JudgmentRouter(reward_def, self.estimator, self.constraints, self.match_fn)

        results: list[CandidateResult] = []
        # one policy that always gives the same output (propensity 1) tells nothing about other outputs
        mixed = all(r.propensity for r in sample) and any(r.propensity < 1 for r in sample)
        for cand in candidates:
            if cand.client is not None:  # a plain function may not be safe to call from several threads
                try:
                    with ThreadPoolExecutor(WORKERS) as pool:
                        list(pool.map(lambda x: self.predict(cand, x), dict.fromkeys(r.input for r in [*sample, *extra])))
                finally:
                    self._save_cache()  # paid calls survive an error
            judgments, served = [], []
            for rec in [*sample, *extra]:
                i = index[rec.id]
                ctx = eligible[:i] + eligible[i + 1:] if past is None else [eligible[j] for j in past]
                ctx_rw = rewards[:i] + rewards[i + 1:] if past is None else [rewards[j] for j in past]
                j = router.judge(rec, self.predict(cand, rec.input), ctx, ctx_rw)
                judgments.append(j)
                if mixed and len(served) < len(sample):
                    same = j.kind != "constraint" and self.match_fn(j.output, rec.output)
                    guess = j.reward if j.kind in ("constraint", "estimated") else self.estimator.predict(rec.input, j.output, ctx, ctx_rw)
                    served.append(ServedDelta(guess, rewards[i], 1 / rec.propensity if same else 0.0, j.kind == "constraint"))
            res = self._summarize(cand, judgments[:len(sample)], logged, rng)
            if gold_labels:
                # own generator: adding labels must not change the uncorrected numbers
                res.ppi = self._ppi(judgments, eligible, rewards, index, gold_labels,
                                    random.Random(seed))
            if mixed:
                res.dr = dr_delta(served, self.n_bootstrap, random.Random(seed))
            results.append(res)
        self._save_cache()

        to_label = self._label_queue(sample, results)
        calibration = None
        if gold_set:
            acc = {c.name: gold_accuracy(lambda x, c=c: self.predict(c, x), gold_set)
                   for c in candidates}
            calibration = rank_agreement({r.name: r.value for r in results}, acc)
            calibration["gold_n"] = len(gold_set)
            # tau sees the order only; the size of the raw delta can still be far off
            off = [r.name for r in results if r.ppi and not r.ppi["ci95"][0] <= r.delta <= r.ppi["ci95"][1]]
            calibration["delta_off"] = off
            calibration["trusted"] = calibration["trusted"] and not off
            self._save_cache()

        manifest = {
            "run_id": None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rubricless_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "log_window": {"n_total": len(logs), "n_eligible": len(eligible),
                           "hash": stable_hash([r.model_dump(mode="json") for r in logs]),
                           "source": source, "split_at": split_at.isoformat() if split_at else None},
            "reward_def": reward_def.to_dict(),
            "estimator": self.estimator.name,
            "constraints": [c.__name__ for c in (router.constraints or [])],
            "match_fn": self.match_fn.__name__,
            "candidates": {c.name: c.version for c in candidates},
            "labels": self.labels,
            "n_sample": len(sample),
            "seed": seed,
            "n_bootstrap": self.n_bootstrap,
            "costs": self.costs,
            "gold_set_hash": stable_hash(list(gold_set)) if gold_set else None,
            "gold_labels": {"n": len(gold_labels), "hash": stable_hash(gold_labels)}
            if gold_labels else None,
            "results": {r.name: {"value": round(r.value, 4),
                                 "ci95": [round(x, 4) for x in r.ci95],
                                 "delta": round(r.delta, 4),
                                 "delta_ci95": [round(x, 4) for x in r.delta_ci95],
                                 "ppi": r.ppi,
                                 "dr": r.dr,
                                 "decision": decide(r.ppi, r.dr),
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

        Compare with delta_ci95, not two ci95: separate CIs ignore that candidate and logged
        policy are scored on the same records. Estimator error is not in either CI;
        only the PPI interval includes it.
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

    def _ppi(self, judgments: Sequence[Judgment], eligible: Sequence[LogRecord],
             rewards: Sequence[float], index: dict[str, int],
             gold_labels: dict[str, str], rng: random.Random) -> dict:
        unlabeled, labeled = [], []
        for j in judgments:
            i = index[j.record_id]
            diff = j.reward - rewards[i]
            if j.record_id not in gold_labels:
                unlabeled.append(diff)
                continue
            gold = gold_labels[j.record_id]
            labeled.append(LabeledDelta(
                diff, rewards[i], self.match_fn(eligible[i].output, gold),
                self.match_fn(j.output, gold), j.reward if j.kind == "constraint" else None,
                self._cost(eligible[i].output, gold), self._cost(j.output, gold)))
        return ppi_delta(unlabeled, labeled, self.n_bootstrap, rng)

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
    for name, r in m["results"].items():
        if r["ppi"]:
            p = r["ppi"]
            lines.append(f"PPI {name:<14} Δ {p['delta']:+.3f}  [{p['ci95'][0]:+.3f}, "
                         f"{p['ci95'][1]:+.3f}]  λ={p['lambda']}  -> {r['decision']}")
    c = m.get("calibration")
    if c:
        lines.append(f"gold acc: {c['gold_accuracy']}  tau={c['rank_agreement_kendall_tau']}"
                     f"  trusted={c['trusted']}" + (f"  (delta size off: {', '.join(c['delta_off'])})" if c.get("delta_off") else ""))
    lines.append(f"label queue: {m['to_label_count']}")
    return "\n".join(lines)
