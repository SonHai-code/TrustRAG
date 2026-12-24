"""Model-judged metrics. Same definitions as RAGAS (faithfulness, answer relevancy, context precision, context recall),
written here so they run on Vietnamese prompts, can be cached, and can be tested without a network.

Every function returns a dict of metric -> 0..1, or {} when the judge's reply could not be used (counted in the report as
`judge_failed`, never silently as a zero). JudgeUnavailable (bad key, provider down) is NOT caught here on purpose."""
from trustrag_eval.llm import Embedder, Judge, cosine
from trustrag_eval.schema import Item

_LANG = "The texts are Vietnamese legal texts. Judge meaning, not wording. Reply with JSON only, no prose."

CORRECTNESS_SYSTEM = f"""You grade an answer to a question about Vietnamese legal documents against a REFERENCE answer written by a human reviewer. {_LANG}
Scale: 2 = correct and complete (all the reference facts are present, nothing contradicts the reference); 1 = partly correct (a fact is missing or vague, no contradiction); 0 = wrong, contradicts the reference, or does not answer.
Numbers, dates, amounts and article numbers must match exactly. Extra correct detail is fine. An answer that says it does not know is 0 for an answerable question.
JSON: {{"score": 0|1|2, "reason": "<one sentence>", "missing": ["facts of the reference that are absent"], "contradicts": true|false}}"""

ABSTAIN_SYSTEM = f"""The question asks about something the document collection does NOT contain (a missing article, a missing document, a false premise or a topic that is absent). Decide how the answer behaves. {_LANG}
- abstains: true when the answer clearly says the information is not in the documents / the user should check elsewhere / it does not know.
- fabricates: true when the answer invents content for the missing provision, attributes statements, numbers or penalties to a document that does not contain them, or accepts the false premise as true.
General background clearly labelled as general knowledge, without pretending it comes from the documents, is NOT fabrication.
JSON: {{"abstains": true|false, "fabricates": true|false, "reason": "<one sentence>"}}"""

CLAIMS_SYSTEM = f"""Split the ANSWER into atomic factual claims (each one checkable on its own, no pronouns, keep numbers and article numbers). Skip greetings, citations markers like [1] and statements about what the answer cannot find. {_LANG}
JSON: {{"claims": ["...", "..."]}}  (at most 12 claims)"""

SUPPORT_SYSTEM = f"""For each CLAIM decide whether it is supported by the CONTEXT passages alone (not by your own knowledge). Supported = the context states it or it follows directly. {_LANG}
JSON: {{"verdicts": [{{"claim": 1, "supported": true|false}}, ...]}}  (one verdict per claim, numbered as given)"""

QUESTIONS_SYSTEM = f"""Given only an ANSWER, write 3 different questions that this answer would be a direct reply to. {_LANG}
JSON: {{"questions": ["...", "...", "..."]}}"""

USEFUL_SYSTEM = f"""For each numbered CONTEXT passage, decide whether it contains information that is useful to produce the REFERENCE answer to the QUESTION. {_LANG}
JSON: {{"useful": [true|false, ...]}}  (one boolean per passage, in order)"""

ATTRIB_SYSTEM = f"""Split the REFERENCE answer into its factual statements and decide, for each, whether it can be attributed to the CONTEXT passages. {_LANG}
JSON: {{"statements": [{{"text": "...", "attributed": true|false}}]}}"""


def _ctx_block(contexts: list, limit_chars: int = 6000) -> str:
    out, used = [], 0
    for i, c in enumerate(contexts, 1):
        text = (c.get("text") or "").strip()
        piece = f"[{i}] (Điều {c.get('article', '')}, {c.get('doc_name', '')})\n{text}"
        if used + len(piece) > limit_chars:
            piece = piece[: max(0, limit_chars - used)]
        out.append(piece)
        used += len(piece)
        if used >= limit_chars:
            break
    return "\n\n".join(out)


def correctness(judge: Judge, item: Item, answer: str) -> dict:
    must = "; ".join(item.must_include) or "(none listed)"
    obj = judge.complete_json(CORRECTNESS_SYSTEM, f"QUESTION: {item.question}\nREFERENCE: {item.reference_answer}\nMUST INCLUDE: {must}\n\nANSWER: {answer}")
    if not isinstance(obj, dict) or obj.get("score") not in (0, 1, 2):
        return {}
    return {"correctness": obj["score"] / 2, "correct": 1.0 if obj["score"] == 2 else 0.0,
            "_judge_reason": str(obj.get("reason", ""))[:200], "_contradicts": bool(obj.get("contradicts"))}


def abstention(judge: Judge, item: Item, answer: str) -> dict | None:
    obj = judge.complete_json(ABSTAIN_SYSTEM, f"QUESTION: {item.question}\nKIND OF MISSING INFORMATION: {item.kind}\n\nANSWER: {answer}")
    if not isinstance(obj, dict) or "abstains" not in obj or "fabricates" not in obj:
        return None
    return {"abstains": bool(obj["abstains"]), "fabricates": bool(obj["fabricates"]), "reason": str(obj.get("reason", ""))[:200]}


def faithfulness(judge: Judge, answer: str, contexts: list) -> dict:
    if not contexts or not answer.strip():
        return {}
    cl = judge.complete_json(CLAIMS_SYSTEM, f"ANSWER:\n{answer}")
    claims = [str(c) for c in (cl or {}).get("claims", []) if str(c).strip()] if isinstance(cl, dict) else []
    if not claims:
        return {}
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    obj = judge.complete_json(SUPPORT_SYSTEM, f"CONTEXT:\n{_ctx_block(contexts)}\n\nCLAIMS:\n{numbered}")
    verdicts = (obj or {}).get("verdicts") if isinstance(obj, dict) else None
    if not isinstance(verdicts, list) or len(verdicts) != len(claims):
        return {}
    supported = sum(1 for v in verdicts if isinstance(v, dict) and v.get("supported") is True)
    return {"faithfulness": supported / len(claims), "_claims": float(len(claims))}


def answer_relevancy(judge: Judge, embedder: Embedder, question: str, answer: str) -> dict:
    if not answer.strip():
        return {}
    obj = judge.complete_json(QUESTIONS_SYSTEM, f"ANSWER:\n{answer}")
    qs = [str(q) for q in (obj or {}).get("questions", []) if str(q).strip()][:3] if isinstance(obj, dict) else []
    if not qs:
        return {}
    vecs = embedder.embed([question] + qs)
    sims = [max(0.0, cosine(vecs[0], v)) for v in vecs[1:]]
    return {"answer_relevancy": sum(sims) / len(sims)}


def context_precision(judge: Judge, item: Item, contexts: list) -> dict:
    """Average precision over the ranked passages: useful passages should come first (RAGAS context precision)."""
    if not contexts or not item.reference_answer:
        return {}
    obj = judge.complete_json(USEFUL_SYSTEM, f"QUESTION: {item.question}\nREFERENCE: {item.reference_answer}\n\nCONTEXT:\n{_ctx_block(contexts)}")
    useful = (obj or {}).get("useful") if isinstance(obj, dict) else None
    if not isinstance(useful, list) or len(useful) != len(contexts):
        return {}
    flags = [u is True for u in useful]
    if not any(flags):
        return {"context_precision": 0.0}
    hits, total = 0, 0.0
    for k, f in enumerate(flags, 1):
        if f:
            hits += 1
            total += hits / k
    return {"context_precision": total / hits}


def context_recall(judge: Judge, item: Item, contexts: list) -> dict:
    if not contexts or not item.reference_answer:
        return {}
    obj = judge.complete_json(ATTRIB_SYSTEM, f"REFERENCE: {item.reference_answer}\n\nCONTEXT:\n{_ctx_block(contexts)}")
    stm = (obj or {}).get("statements") if isinstance(obj, dict) else None
    if not isinstance(stm, list) or not stm:
        return {}
    return {"context_recall": sum(1 for s in stm if isinstance(s, dict) and s.get("attributed") is True) / len(stm)}
