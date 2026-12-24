"""Did the agent read the question the way the dataset says it should be read?"""
from trustrag_eval.schema import Item


def score(item: Item, run) -> dict:
    out = {}
    if item.expected_route:
        out["route_ok"] = 1.0 if run.route == item.expected_route else 0.0
    if item.expected_mode:
        got = _mode(run)
        mode_ok = got in ("abstain", "clarify") if item.expected_mode == "abstain" else got == item.expected_mode
        out["mode_ok"] = 1.0 if mode_ok else 0.0
    return out


def _mode(run) -> str:
    """The agent's answer_mode mapped onto the dataset's vocabulary."""
    m = run.answer_mode
    if run.refusal_reason == "insufficient_evidence":
        return "abstain"
    if m in ("documents", "mixed"):
        return "documents"
    if m in ("knowledge", "knowledge_fallback"):
        return "knowledge"
    return m or ""
