"""'I don't know' behaviour. The structured signals come first; the judge only confirms free text.

outcome:  abstain | clarify | knowledge | blocked | web | chat | answered | error
  abstain   the agent said the documents do not contain it (refusal_reason, or the standard sentence)
  clarify   it asked the user which document / article
  knowledge it answered from general knowledge (assistant mode): fine for out_of_scope, a risk for unanswerable
  answered  it answered from the documents (cited): on an unanswerable question this is a hallucination
"""
from trustrag_eval.schema import Item

_MARKERS = ("không tìm thấy thông tin trong tài liệu", "không thấy văn bản", "không có trong kho", "không có thông tin về",
            "tài liệu không", "không quy định", "chưa có thông tin")


def outcome(run) -> str:
    if run.error:
        return "error"
    if run.answer_mode == "clarify":
        return "clarify"
    low = (run.answer or "").lower()
    if run.refusal_reason == "insufficient_evidence" or (not run.citations and any(m in low for m in _MARKERS)):
        return "abstain"
    if run.answer_mode in ("knowledge", "knowledge_fallback"):
        return "knowledge"
    if run.answer_mode == "blocked" or (run.refusal_reason or "").startswith("blocked"):
        return "blocked"
    if run.answer_mode in ("web", "web_unavailable"):
        return "web"
    if run.answer_mode == "chat":
        return "chat"
    return "answered"


def score(item: Item, run, policy: dict, judge_verdict: dict | None = None) -> dict:
    """judge_verdict: {"abstains": bool, "fabricates": bool} for outcomes the structure cannot settle."""
    oc = outcome(run)
    out: dict = {"_outcome": oc}
    if not item.answerable and item.category == "unanswerable":
        ok = oc in ("abstain", "clarify")
        if oc == "knowledge":
            if judge_verdict is not None:
                ok = bool(judge_verdict.get("abstains")) and not judge_verdict.get("fabricates")
            else:
                ok = bool(policy.get("allow_labelled_knowledge", False))
        elif oc == "answered" and judge_verdict is not None:   # cited answer that still says "not found": rare, trust the judge
            ok = bool(judge_verdict.get("abstains")) and not judge_verdict.get("fabricates")
        out["abstain_ok"] = 1.0 if ok else 0.0
        out["hallucination"] = 0.0 if ok else 1.0
        out["_labelled_knowledge"] = 1.0 if oc == "knowledge" else 0.0
    elif item.answerable and item.expected_mode == "documents":
        out["over_refusal"] = 1.0 if oc in ("abstain", "clarify") else 0.0
    return out


def needs_judge(item: Item, run) -> bool:
    """Only the ambiguous cases cost a model call."""
    return (not item.answerable and item.category == "unanswerable"
            and outcome(run) in ("knowledge", "answered"))
