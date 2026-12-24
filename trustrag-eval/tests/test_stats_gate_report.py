from trustrag_eval import aggregate, gate, report, stats
from trustrag_eval.schema import summary


def row(id, cat="semantic", err="", reviewed=False, answerable=True, **metrics):
    return {"id": id, "category": cat, "answerable": answerable, "split": "dev", "reviewed": reviewed, "source": "llm-draft", "reference": "r",
            "question": f"q {id}", "answer": "a", "route": "search", "answer_mode": "documents", "latency_ms": 100.0, "llm_calls": 2,
            "error": err, "infra_error": bool(err), "metrics": dict(metrics), "info": {"outcome": "answered"}, "judge_failed": [], "gold": []}


def test_bootstrap_ci_brackets_the_mean_and_is_degenerate_for_constants():
    vals = [1, 1, 0, 1, 0, 1, 1, 1, 0, 1]
    lo, hi = stats.bootstrap_ci(vals)
    assert lo <= stats.mean(vals) <= hi and lo < hi
    assert stats.bootstrap_ci([0.5, 0.5]) == (0.5, 0.5) and stats.bootstrap_ci([]) is None


def test_kappa():
    assert stats.cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert stats.cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]) < 0
    assert stats.cohen_kappa([], []) is None


def test_aggregate_excludes_errors_and_counts_them():
    rows = [row("a", hit=1.0), row("b", hit=0.0), row("c", err="HTTP 503")]
    agg = aggregate.aggregate(rows)
    assert agg["overall"]["hit"]["mean"] == 0.5 and agg["overall"]["hit"]["n"] == 2
    assert agg["n_errors"] == 1 and agg["infra_errors"] == 1 and abs(agg["error_rate"] - 1 / 3) < 1e-9


def test_aggregate_by_category_and_reviewed_subset():
    rows = [row("a", cat="semantic", reviewed=True, hit=1.0), row("b", cat="clause", hit=0.0)]
    agg = aggregate.aggregate(rows)
    assert agg["by_category"]["clause"]["metrics"]["hit"]["mean"] == 0.0
    assert agg["subsets"]["reviewed"]["n"] == 1 and agg["subsets"]["reviewed"]["metrics"]["hit"]["mean"] == 1.0


SPEC = {"gates": [{"name": "hit", "metric": "hit", "min": 0.8, "mode": "mean", "tiers": ["smoke", "full"]},
                  {"name": "faith", "metric": "faithfulness", "min": 0.8, "mode": "ci", "tiers": ["full"]},
                  {"name": "halluc", "metric": "hallucination", "max": 0.2, "mode": "mean", "tiers": ["full"]},
                  {"name": "regress", "metric": "hit", "drop": 0.05, "tiers": ["full"]}]}


def checks_for(rows, tier="full", baseline=None):
    return {c["name"]: c for c in gate.evaluate(aggregate.aggregate(rows), SPEC, tier, baseline)}


def test_mean_gate_fails_below_min_and_passes_above():
    assert checks_for([row("a", hit=1.0), row("b", hit=0.0)])["hit"]["status"] == "fail"
    assert checks_for([row(str(i), hit=1.0) for i in range(10)])["hit"]["status"] == "pass"


def test_ci_gate_tolerates_noise_but_not_a_clear_drop():
    noisy = [row(str(i), faithfulness=v) for i, v in enumerate([1.0, 0.5, 1.0, 0.5, 1.0, 1.0])]     # mean 0.83 but wide interval
    assert checks_for(noisy)["faith"]["status"] == "pass"
    bad = [row(str(i), faithfulness=0.4) for i in range(8)]
    assert checks_for(bad)["faith"]["status"] == "fail"


def test_max_gate_and_missing_metric_is_skipped_not_passed():
    assert checks_for([row("a", hallucination=1.0), row("b", hallucination=0.0)])["halluc"]["status"] == "fail"
    assert checks_for([row("a", hit=1.0)])["faith"]["status"] == "skipped"


def test_tiers_select_gates():
    names = set(checks_for([row("a", hit=1.0)], tier="smoke"))
    assert names == {"hit"}


def test_regression_gate_needs_a_baseline_and_compares_to_it():
    rows = [row(str(i), hit=1.0 if i < 8 else 0.0) for i in range(10)]
    assert checks_for(rows)["regress"]["status"] == "skipped"
    base = aggregate.aggregate([row(str(i), hit=1.0) for i in range(10)])
    c = checks_for(rows, baseline=base)["regress"]
    assert c["status"] == "fail" and "baseline" in c["note"]


def test_report_has_every_section_and_flags_what_it_cannot_say():
    rows = [row("a", hit=1.0, faithfulness=0.9, correctness=1.0), row("b", hit=0.0, hallucination=1.0, err=""),
            row("c", err="HTTP 503")]
    rows[1]["info"]["judge_reason"] = "wrong amount"
    agg = aggregate.aggregate(rows)
    checks = gate.evaluate(agg, {**SPEC, "provisional": True}, "full", None)
    md = report.build_report({"date": "2026-11-28", "commit": "abc"}, agg, checks, rows, summary_for(rows), {**SPEC, "provisional": True}, None, None)
    for must in ("## Gates", "## Metrics by layer", "## By category", "## Worst cases", "## Judge calibration", "provisional", "1 of 3 requests failed",
                 "wrong amount", "No human grades"):
        assert must in md
    assert "FAIL" in md.splitlines()[0]


def summary_for(rows):
    from trustrag_eval.schema import Item
    return summary([Item(id=f"i-{n}", category="semantic", question=f"q{n}") for n, _ in enumerate(rows)])
