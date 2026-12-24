"""Deterministic retrieval metrics against the gold articles. No LLM, no judge bias.

"Retrieved" = the passages the agent gave to the model (`contexts`, in rank order). If the agent was not started with
EXPOSE_CONTEXTS=true the cited articles are used instead and the result says so (`approx`)."""
from trustrag_eval.schema import Item, doc_prefix, gold_keys


def _retrieved(run) -> tuple[list[tuple[str, str]], bool]:
    src, approx = (run.contexts, False) if run.contexts else (run.citations, True)
    keys = [(doc_prefix(c["doc_name"]), str(c["article"]).lower()) for c in src if c.get("article")]
    return list(dict.fromkeys(keys)), approx


def score(item: Item, run) -> dict:
    gold = gold_keys(item)
    if not item.answerable or not gold or not item.score_retrieval:
        return {}
    got, approx = _retrieved(run)
    hits = [k for k in got if k in gold]
    rank = next((i for i, k in enumerate(got, 1) if k in gold), None)
    out = {"hit": 1.0 if hits else 0.0, "recall": len(set(hits)) / len(gold),
           "precision": (len(hits) / len(got)) if got else 0.0, "mrr": (1.0 / rank) if rank else 0.0}
    if approx:
        out["_approx"] = 1.0
    return out
