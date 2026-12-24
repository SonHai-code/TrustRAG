"""Pass / fail against thresholds.yaml. The result is a list of checks the report prints, one per gate."""
import json
from pathlib import Path

import yaml

from trustrag_eval.aggregate import metric


def load_thresholds(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_baseline(path: str | Path | None) -> dict | None:
    if path and Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return None


def evaluate(agg: dict, spec: dict, tier: str = "full", baseline: dict | None = None) -> list[dict]:
    checks = []
    for g in spec.get("gates", []):
        if tier not in g.get("tiers", ["full"]):
            continue
        m = metric(agg, g["metric"], g.get("subset", "all"), g.get("category", ""))
        c = {"name": g["name"], "metric": g["metric"], "category": g.get("category", ""), "status": "pass", "value": None,
             "ci": None, "n": 0, "rule": "", "note": ""}
        if m is None or m["mean"] is None:
            c.update(status="skipped", note="no data for this metric (judge off, contexts not exposed, or no such items)")
            checks.append(c)
            continue
        c.update(value=m["mean"], ci=m["ci"], n=m["n"])
        mode = g.get("mode", "ci")
        if "drop" in g:
            base = _base_value(baseline, g)
            c["rule"] = f"mean ≥ baseline − {g['drop']}"
            if base is None:
                c.update(status="skipped", note="no baseline saved yet (run with --save-baseline)")
            elif m["mean"] < base - g["drop"]:
                c.update(status="fail", note=f"baseline {base:.3f} → {m['mean']:.3f}")
            else:
                c["note"] = f"baseline {base:.3f}"
        elif "min" in g:
            lo = (m["ci"][1] if (mode == "ci" and m["ci"]) else m["mean"])
            c["rule"] = f"{'upper CI' if mode == 'ci' else 'mean'} ≥ {g['min']}"
            c["status"] = "pass" if lo >= g["min"] else "fail"
        elif "max" in g:
            hi = (m["ci"][0] if (mode == "ci" and m["ci"]) else m["mean"])
            c["rule"] = f"{'lower CI' if mode == 'ci' else 'mean'} ≤ {g['max']}"
            c["status"] = "pass" if hi <= g["max"] else "fail"
        if c["status"] != "skipped" and m["n"] < 5 and c["status"] == "fail":
            c["note"] = (c["note"] + " ").lstrip() + f"(only {m['n']} items: low confidence)"
        checks.append(c)
    return checks


def _base_value(baseline: dict | None, g: dict) -> float | None:
    if not baseline:
        return None
    m = metric(baseline, g["metric"], g.get("subset", "all"), g.get("category", ""))
    return m["mean"] if m else None


def verdict(checks: list[dict]) -> str:
    return "FAIL" if any(c["status"] == "fail" for c in checks) else "PASS"
