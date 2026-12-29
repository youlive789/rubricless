"""`rubricless diff`: what changed between two runs, inputs first, then results."""
from __future__ import annotations

_SKIP = ("run_id", "created_at", "results", "calibration", "to_label_count")


def _flat(x: object, path: str = "") -> dict[str, object]:
    if isinstance(x, dict) and x:
        return {k: v for key, value in x.items() for k, v in _flat(value, f"{path}.{key}" if path else str(key)).items()}
    return {path: x}


def _changes(a: dict, b: dict) -> list[str]:
    a, b = _flat(a), _flat(b)
    short = lambda v: "(none)" if v is None else str(v) if len(str(v)) <= 60 else str(v)[:57] + "..."
    return [f"  {k}: {short(a.get(k))} -> {short(b.get(k))}" for k in sorted({*a, *b}) if a.get(k) != b.get(k)]


def format_diff(a: dict, b: dict) -> str:
    inputs = _changes(*({k: v for k, v in m.items() if k not in _SKIP} for m in (a, b)))
    lines = [f"{a['run_id']} -> {b['run_id']}", "inputs:" if inputs else "inputs: the same"] + inputs
    if len({m["log_window"]["hash"] for m in (a, b)}) > 1:
        lines.append("  the logs differ, so part of any change in the results comes from the logs")
    lines.append("results:")
    for name in dict.fromkeys([*a["results"], *b["results"]]):
        old, new = a["results"].get(name), b["results"].get(name)
        if old is None or new is None:
            lines.append(f"  {name}: only in {(a if new is None else b)['run_id']}")
            continue
        if a["candidates"].get(name) != b["candidates"].get(name):
            name += " (its prompt or model changed)"
        changed = [c.strip() for c in _changes(old, new)]
        lines += [f"  {name}: " + ("the same" if not changed else "")] + [f"    {c}" for c in changed]
    return "\n".join(lines)
