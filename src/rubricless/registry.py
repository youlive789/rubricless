"""Run registry: every run is a manifest whose id is a hash of its versions.

run_id hashes the inputs only (log window, reward def, estimator, constraints,
candidates, sampling, code version). Same inputs with different results is a
reproducibility failure, and save() refuses it instead of overwriting.
The log source is recorded but not hashed: the same logs read from another place are
the same run. If one source gives different logs later, save() warns.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Iterable, Optional

from .utils import stable_hash

_OUTPUTS = ("run_id", "created_at", "results", "calibration", "to_label_count")


def make_run_id(manifest: dict) -> str:
    inputs = {k: v for k, v in manifest.items() if k not in _OUTPUTS}
    if isinstance(inputs.get("log_window"), dict):
        inputs["log_window"] = {k: v for k, v in inputs["log_window"].items() if k != "source"}
    return "run-" + stable_hash(inputs)


class RunRegistry:
    def __init__(self, root: str | Path = "runs"):
        self.root = Path(root)

    def save(self, manifest: dict, to_label: Optional[Iterable[dict]] = None) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{manifest['run_id']}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if any(json.dumps(old.get(k), sort_keys=True) != json.dumps(manifest.get(k), sort_keys=True)
                   for k in ("results", "calibration")):
                raise ValueError(f"{manifest['run_id']}: same inputs, different results "
                                 "(non-deterministic estimator or candidate?)")
        window = manifest.get("log_window") or {}
        # each command hashes the part of the logs it reads, so only runs of one kind can be compared; `ab` reads two versions only
        if window.get("source") and manifest.get("kind") != "ab":
            # ponytail: reads every manifest; keep an index if a folder ever holds thousands
            for run_id in self.list():
                run = self.load(run_id)
                old = run.get("log_window") or {}
                if run.get("kind") == manifest.get("kind") and old.get("source") == window["source"] and old["hash"] != window["hash"]:
                    warnings.warn(f"{run_id} read different logs from the same source: late feedback or edited "
                                  "data; that run can no longer be reproduced", stacklevel=2)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if to_label is not None:
            queue = self.root / f"{manifest['run_id']}.to_label.jsonl"
            with queue.open("w", encoding="utf-8") as f:
                for row in to_label:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def load(self, run_id: str) -> dict:
        return json.loads((self.root / f"{run_id}.json").read_text(encoding="utf-8"))

    def list(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.stem for p in self.root.glob("run-*.json"))
