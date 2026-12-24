"""Turn (item, run) into one row of numbers. Deterministic metrics always; judged metrics when a judge is given."""
from trustrag_eval.llm import Embedder, Judge
from trustrag_eval.metrics import abstention as m_abs, citations as m_cit, judged, retrieval as m_ret, routing as m_route
from trustrag_eval.schema import Item

LLM_METRICS = ("correctness", "abstention", "faithfulness", "answer_relevancy", "context_precision", "context_recall")


def score_item(item: Item, run, policy: dict, judge: Judge | None = None, embedder: Embedder | None = None,
               llm_metrics: tuple = LLM_METRICS) -> dict:
    row = {"id": item.id, "category": item.category, "answerable": item.answerable, "split": item.split, "reviewed": item.reviewed,
           "source": item.source, "reference": item.reference_answer, "question": item.question, "answer": (run.answer or "")[:900], "route": run.route,
           "answer_mode": run.answer_mode, "latency_ms": run.latency_ms, "llm_calls": run.llm_calls, "error": run.error,
           "infra_error": run.infra_error, "metrics": {}, "info": {}, "judge_failed": [], "gold": item.gold_articles}
    if run.error:
        return row
    m = row["metrics"]
    def keep(part: dict) -> None:   # "_name" keys are facts about the row (not metrics): they go to row["info"]
        for k, v in part.items():
            (row["info"].__setitem__(k[1:], v) if k.startswith("_") else m.__setitem__(k, v))

    for part in (m_ret.score(item, run), m_cit.score(item, run), m_route.score(item, run)):
        keep(part)
    verdict = None
    outcome = m_abs.outcome(run)
    if judge is not None and "abstention" in llm_metrics and m_abs.needs_judge(item, run):
        verdict = judged.abstention(judge, item, run.answer)
        if verdict is None:
            row["judge_failed"].append("abstention")
        else:
            row["info"]["abstain_verdict"] = verdict
    keep(m_abs.score(item, run, policy, verdict))
    row["info"]["outcome"] = outcome
    answered = outcome in ("answered", "knowledge", "web")
    docs_question = item.answerable and item.expected_mode == "documents" and item.reference_answer
    if judge is not None:
        def put(name: str, fn, *a):
            if name not in llm_metrics:
                return
            res = fn(*a)
            if not res:
                row["judge_failed"].append(name)
                return
            for k, v in res.items():
                (row["info"] if k.startswith("_") else m)[k.lstrip("_") if k.startswith("_") else k] = v
        if docs_question:
            if outcome in ("abstain", "clarify"):
                m["correctness"], m["correct"] = 0.0, 0.0      # an answerable question that was refused is wrong: no judge call needed
            else:
                put("correctness", judged.correctness, judge, item, run.answer)
        if answered and run.contexts and item.expected_mode == "documents":
            put("faithfulness", judged.faithfulness, judge, run.answer, run.contexts)
            put("context_precision", judged.context_precision, judge, item, run.contexts)
            put("context_recall", judged.context_recall, judge, item, run.contexts)
        if answered and embedder is not None and embedder.configured and item.expected_mode == "documents":
            put("answer_relevancy", judged.answer_relevancy, judge, embedder, item.question, run.answer)
    if not run.contexts and item.answerable and item.gold_articles:
        row["info"]["no_contexts"] = True
    return row
