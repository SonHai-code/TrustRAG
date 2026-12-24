"""The Markdown report. Written on every run, next to a JSON twin that the next run uses as its baseline."""
from trustrag_eval.gate import verdict

ORDER = [("Understanding and routing", ["route_ok", "mode_ok"]),
         ("Retrieval (gold articles, deterministic)", ["hit", "recall", "precision", "mrr"]),
         ("Citations", ["citation_precision", "citation_recall", "has_citation"]),
         ("Generation (judged)", ["faithfulness", "answer_relevancy", "correctness", "correct", "context_precision", "context_recall"]),
         ("Abstention", ["abstain_ok", "hallucination", "over_refusal"])]


def _f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def _cell(m):
    if not m or m["mean"] is None:
        return "–"
    ci = f" [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]" if m["ci"] and m["n"] > 1 else ""
    return f"{m['mean']:.3f}{ci} (n={m['n']})"


def _delta(cur, base):
    if cur is None or base is None:
        return ""
    d = cur - base
    return f"{'+' if d >= 0 else ''}{d:.3f}"


def build_report(meta: dict, agg: dict, checks: list[dict], rows: list[dict], ds: dict, spec: dict, baseline: dict | None = None,
                 calibration: dict | None = None, tier: str = "full") -> str:
    v = verdict(checks)
    L = [f"# TrustRAG evaluation — {meta.get('date', '')} — {v}", ""]
    L += ["| | |", "|---|---|"]
    for k in ("commit", "tier", "agent_url", "answer_model", "judge_model", "assistant_mode", "dataset", "tag"):
        if meta.get(k) or k == "tier":
            L.append(f"| {k.replace('_', ' ')} | {meta.get(k, tier) if k != 'tier' else tier} |")
    L += ["", f"**Dataset:** {ds['total']} items, {ds['reviewed']} human-reviewed ({ds['reviewed'] * 100 // max(ds['total'], 1)} %), "
          f"{ds['unanswerable']} unanswerable, {ds['test_split']} in the frozen test split. "
          f"Sources: {', '.join(f'{k} {n}' for k, n in ds['sources'].items() if n)}. "
          "Items not human-reviewed are LLM drafts and may contain mistakes; every metric below is also shown for the reviewed subset."]
    if spec.get("provisional"):
        L += ["", "> ⚠ **Thresholds are provisional**: they were set before a baseline existed. A PASS/FAIL here is a smoke signal, not a promise."]
    if agg["n_errors"]:
        L += ["", f"> ⚠ **{agg['n_errors']} of {agg['n_items']} requests failed** ({agg['infra_errors']} infrastructure). They are excluded from every metric."]
    if agg["no_contexts"]:
        L += ["", f"> ⚠ {agg['no_contexts']} answers came without `contexts`: retrieval metrics fall back to the cited articles and judged context metrics are skipped. "
              "Start the agent with `EXPOSE_CONTEXTS=true`."]
    if agg["judge_failed"]:
        L += ["", "> ⚠ The judge reply could not be used for: " + ", ".join(f"{k} ×{n}" for k, n in agg["judge_failed"].items()) + " (these items are left out of that metric, not counted as zero)."]

    L += ["", "## Gates", "", "| gate | rule | value (95 % CI) | n | result |", "|---|---|---|---|---|"]
    for c in checks:
        val = _f(c["value"]) + (f" [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]" if c["ci"] else "")
        icon = {"pass": "✅ pass", "fail": "❌ **FAIL**", "skipped": "⏭ skipped"}[c["status"]]
        L.append(f"| {c['name']}{' · ' + c['category'] if c['category'] else ''} | {c['rule']} | {val if c['value'] is not None else '–'} | {c['n']} | {icon} {c['note']} |")

    base_overall = (baseline or {}).get("overall", {})
    rev = agg["subsets"]["reviewed"]
    L += ["", "## Metrics by layer", "", "| metric | all items | vs baseline | human-reviewed only |", "|---|---|---|---|"]
    for title, names in ORDER:
        present = [n for n in names if n in agg["overall"]]
        if not present:
            continue
        L.append(f"| **{title}** | | | |")
        for n in present:
            m = agg["overall"][n]
            L.append(f"| {n} | {_cell(m)} | {_delta(m['mean'], (base_overall.get(n) or {}).get('mean'))} | {_cell(rev['metrics'].get(n)) if rev['n'] else '–'} |")
    L += ["", f"Latency p50 / p95: {_f(agg['latency']['p50'], 0)} / {_f(agg['latency']['p95'], 0)} ms · mean LLM calls per question: {_f(agg['latency']['mean_llm_calls'], 1)}"]

    L += ["", "## By category", "", "| category | n | " + " | ".join(["hit", "faithfulness", "correctness", "route_ok", "abstain_ok"]) + " |", "|---|---|---|---|---|---|---|"]
    for cat, d in agg["by_category"].items():
        L.append(f"| {cat} | {d['n']} | " + " | ".join(_f((d["metrics"].get(k) or {}).get("mean"), 2) for k in ("hit", "faithfulness", "correctness", "route_ok", "abstain_ok")) + " |")

    L += ["", "## What the agent did (rows: does the corpus hold the answer)", ""]
    cols = sorted({k for r in agg["outcomes"].values() for k in r})
    L += ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, r in agg["outcomes"].items():
        L.append(f"| {k} | " + " | ".join(str(r.get(c, 0)) for c in cols) + " |")
    if agg["labelled_knowledge_rate"] is not None:
        L += ["", f"On unanswerable questions {agg['labelled_knowledge_rate']:.0%} were answered from general knowledge (assistant mode). "
              f"Policy `allow_labelled_knowledge` = {spec.get('policy', {}).get('allow_labelled_knowledge', False)}."]

    bad = _failures(rows)
    L += ["", f"## Worst cases ({min(len(bad), 15)} of {len(bad)})", ""]
    for r in bad[:15]:
        m = r["metrics"]
        L += [f"**{r['id']}** · {r['category']} · route `{r['route']}` · mode `{r['answer_mode']}`",
              f"- Q: {r['question']}", f"- gold: {', '.join(g['doc'] + ' Điều ' + str(g['article']) for g in r['gold']) or '—'}",
              f"- A: {r['answer'][:300].replace(chr(10), ' ')}{'…' if len(r['answer']) > 300 else ''}",
              "- " + ", ".join(f"{k}={v:.2f}" for k, v in m.items() if k in ("hit", "faithfulness", "correctness", "abstain_ok", "route_ok", "mode_ok")),
              *( [f"- judge: {r['info']['judge_reason']}"] if r["info"].get("judge_reason") else [] ), ""]

    if calibration:
        L += ["## Judge calibration", "", f"Human grades vs the correctness judge on {calibration['n']} answers: exact agreement {calibration['agreement']:.0%}, "
              f"Cohen's κ = {_f(calibration['kappa'], 2)}. " + ("κ below 0.6: do not trust the judged numbers yet." if (calibration["kappa"] or 0) < 0.6 else "Acceptable agreement."), ""]
    else:
        L += ["## Judge calibration", "", "No human grades of answers yet (`python -m trustrag_eval review --answers`): the judged metrics are uncalibrated.", ""]
    return "\n".join(L) + "\n"


def _failures(rows: list[dict]) -> list[dict]:
    def severity(r):
        m = r["metrics"]
        s = 0.0
        s += 3 if m.get("hallucination") == 1.0 else 0
        s += 2 if m.get("hit") == 0.0 else 0
        s += 2 if m.get("correctness", 1.0) < 0.5 else 0
        s += 1.5 if m.get("faithfulness", 1.0) < 0.7 else 0
        s += 1 if m.get("route_ok") == 0.0 or m.get("mode_ok") == 0.0 else 0
        s += 1 if m.get("over_refusal") == 1.0 else 0
        return s
    ranked = [(severity(r), r) for r in rows if not r["error"]]
    return [r for s, r in sorted(ranked, key=lambda x: -x[0]) if s > 0]
