"""Does the answer cite the right articles? Deterministic."""
from trustrag_eval.schema import Item, doc_prefix, gold_keys


def score(item: Item, run) -> dict:
    gold = gold_keys(item)
    if not item.answerable or not gold or not item.score_retrieval:
        return {}
    cited = list(dict.fromkeys((doc_prefix(c["doc_name"]), str(c["article"]).lower()) for c in run.citations if c.get("article")))
    if not cited:
        return {"citation_precision": 0.0, "citation_recall": 0.0, "has_citation": 0.0}
    right = [k for k in cited if k in gold]
    return {"citation_precision": len(right) / len(cited), "citation_recall": len(set(right)) / len(gold), "has_citation": 1.0}
