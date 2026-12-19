"""Run registry: every run is a manifest whose id is a hash of its versions.

run_id hashes the inputs only (log window, reward def, estimator, constraints,
candidates, sampling, code version). Same inputs with different results is a
reproducibility failure, and save() refuses it instead of overwriting.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from .utils import stable_hash

_OUTPUTS = ("run_id", "created_at", "results", "calibration", "to_label_count")


def make_run_id(manifest: dict) -> str:
    return "run-" + stable_hash({k: v for k, v in manifest.items() if k not in _OUTPUTS})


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
