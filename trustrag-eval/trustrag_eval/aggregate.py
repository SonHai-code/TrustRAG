"""Rows -> numbers with confidence intervals, by category and by subset."""
from trustrag_eval.stats import bootstrap_ci, mean, percentile

RATE_METRICS = {"abstain_ok", "hallucination", "over_refusal"}


def _stat(values: list[float]) -> dict:
    ci = bootstrap_ci(values)
    return {"mean": mean(values), "n": len(values), "ci": list(ci) if ci else None}


def _collect(rows: list[dict]) -> dict:
    by: dict[str, list[float]] = {}
    for r in rows:
        for k, v in r["metrics"].items():
            by.setdefault(k, []).append(float(v))
    return {k: _stat(v) for k, v in sorted(by.items())}


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["error"]]
    out = {"n_items": len(rows), "n_errors": len(rows) - len(ok), "error_rate": (len(rows) - len(ok)) / len(rows) if rows else 0.0,
           "infra_errors": sum(r["infra_error"] for r in rows), "overall": _collect(ok), "by_category": {}, "subsets": {}}
    for cat in sorted({r["category"] for r in ok}):
        out["by_category"][cat] = {"n": sum(r["category"] == cat for r in ok), "metrics": _collect([r for r in ok if r["category"] == cat])}
    subsets = {"reviewed": [r for r in ok if r["reviewed"]], "test": [r for r in ok if r["split"] == "test"],
               "unreviewed": [r for r in ok if not r["reviewed"]]}
    for name, sub in subsets.items():
        out["subsets"][name] = {"n": len(sub), "metrics": _collect(sub)}
    lat = [r["latency_ms"] for r in ok if r["latency_ms"]]
    out["latency"] = {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "mean_llm_calls": mean([r["llm_calls"] for r in ok]) or 0.0}
    # answered / abstained matrix: rows = does the corpus hold the answer, columns = what the agent did
    matrix: dict[str, dict[str, int]] = {"answerable": {}, "unanswerable": {}}
    for r in ok:
        key = "answerable" if r["answerable"] or r["category"] != "unanswerable" else "unanswerable"
        oc = r["info"].get("outcome", "?")
        matrix[key][oc] = matrix[key].get(oc, 0) + 1
    out["outcomes"] = matrix
    out["labelled_knowledge_rate"] = _rate([r for r in ok if r["category"] == "unanswerable"], lambda r: r["info"].get("outcome") == "knowledge")
    out["judge_failed"] = {}
    for r in rows:
        for name in r["judge_failed"]:
            out["judge_failed"][name] = out["judge_failed"].get(name, 0) + 1
    out["no_contexts"] = sum(1 for r in ok if r["info"].get("no_contexts"))
    return out


def _rate(rows, pred):
    return (sum(1 for r in rows if pred(r)) / len(rows)) if rows else None


def metric(agg: dict, name: str, subset: str = "all", category: str = "") -> dict | None:
    """Look a metric up: name, subset (all|reviewed|test) and optional category."""
    if name == "error_rate":
        return {"mean": agg["error_rate"], "n": agg["n_items"], "ci": None}
    if category:
        return (agg["by_category"].get(category, {}).get("metrics", {})).get(name)
    if subset in ("reviewed", "test", "unreviewed"):
        return agg["subsets"][subset]["metrics"].get(name)
    return agg["overall"].get(name)
