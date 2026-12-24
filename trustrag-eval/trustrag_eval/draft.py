"""Draft Q&A pairs from the real article text with an LLM, then filter the drafts mechanically.

The drafts are NOT ground truth: every item is written with source="llm-draft", reviewed=false. A human accepts, edits or
rejects them with `python -m trustrag_eval review`. The filters only remove drafts that are provably bad:
  * the evidence sentence must occur in the article (the answer is grounded)
  * every `must_include` fact must occur in the article text
  * the question must not copy the article number (unless asked), or retrieval becomes trivial
  * near-duplicates of an earlier question are dropped
"""
import json
import re
from pathlib import Path

from trustrag_eval.llm import Judge, extract_json
from trustrag_eval.schema import Item

DRAFT_SYSTEM = """You write evaluation questions for a Vietnamese legal question-answering system. You are given ONE article (Điều) of a legal document.
Write {n} questions that a citizen or an official might really ask and that THIS article answers. Vary them: a factual detail (amount, deadline, date), a who/what question, and a 'when does it apply' question.
Rules: write natural Vietnamese; do NOT mention the article number or the document number in the question; the answer must be fully contained in the article; keep the reference answer short (1-2 sentences) and exact (numbers, dates, names as in the text).
JSON only: {{"items": [{{"question": "...", "reference_answer": "...", "must_include": ["short exact facts from the text"], "evidence": "one sentence copied verbatim from the article"}}]}}"""

PARAPHRASE_SYSTEM = """Rewrite the question in everyday Vietnamese, keeping the meaning, using different words from the legal text (no copied phrases of 4+ words, no article or document numbers). JSON only: {"question": "..."}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def load_articles(chunks_path: str | Path) -> dict:
    """{(doc_name, article): {"title", "text"}} from ingestion's chunks.jsonl (parts joined in reading order)."""
    arts: dict = {}
    for line in Path(chunks_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        key = (c["doc_name"], str(c["article"]))
        a = arts.setdefault(key, {"title": c.get("article_title", ""), "text": "", "section": c.get("section", 0)})
        if c["text"] not in a["text"]:
            a["text"] += ("\n" if a["text"] else "") + c["text"]
    return arts


def _jaccard(a: str, b: str) -> float:
    x, y = set(re.findall(r"\w+", norm(a))), set(re.findall(r"\w+", norm(b)))
    return len(x & y) / len(x | y) if x | y else 0.0


def ref_of(doc_name: str) -> str:
    parts = doc_name.split("_")
    return f"{parts[0]}/{parts[1]}" if len(parts) > 1 else doc_name


def draft_for_article(judge: Judge, doc_name: str, article: str, title: str, text: str, n: int = 3,
                      existing: list[str] | None = None, mention_article_ok: bool = False) -> tuple[list[dict], list[str]]:
    """(accepted drafts, reasons for the rejected ones)."""
    obj = judge.complete_json(DRAFT_SYSTEM.format(n=n), f"Document: {doc_name}\nĐiều {article}. {title}\n\n{text[:6000]}")
    rows = (obj or {}).get("items") if isinstance(obj, dict) else None
    ok, why = [], []
    seen = list(existing or [])
    body = norm(text)
    for r in rows or []:
        if not isinstance(r, dict) or not r.get("question") or not r.get("reference_answer"):
            why.append("malformed")
            continue
        q, ev = r["question"].strip(), norm(r.get("evidence", ""))
        if not ev or ev not in body:
            why.append(f"evidence not in the article: {q[:40]}")
            continue
        facts = [str(f) for f in r.get("must_include", []) if str(f).strip()]
        if any(norm(f) not in body for f in facts):
            why.append(f"a must_include fact is not in the article: {q[:40]}")
            continue
        if not mention_article_ok and re.search(r"điều\s*\d+|\d+\s*/\s*\d{4}", q.lower()):
            why.append(f"question names the article/document: {q[:40]}")
            continue
        if any(_jaccard(q, s) > 0.8 for s in seen):
            why.append(f"near-duplicate: {q[:40]}")
            continue
        seen.append(q)
        ok.append({"question": q, "reference_answer": r["reference_answer"].strip(), "must_include": facts,
                   "doc": ref_of(doc_name), "article": article})
    return ok, why


def paraphrase(judge: Judge, question: str) -> str:
    obj = judge.complete_json(PARAPHRASE_SYSTEM, question)
    q = str((obj or {}).get("question", "")).strip() if isinstance(obj, dict) else ""
    return q if q and _jaccard(q, question) < 0.9 else question


def unanswerable_drafts(articles: dict, start_id: int = 1) -> list[Item]:
    """Programmatic 'the provision does not exist' items: an article number past the end of a document, and a document that
    is not in the corpus. No LLM needed, and the gold behaviour is certain."""
    out, n = [], start_id
    last: dict[str, int] = {}
    for (doc, art), a in articles.items():
        if str(art).isdigit() and not a.get("section"):
            last[doc] = max(last.get(doc, 0), int(art))
    for doc, mx in sorted(last.items()):
        ref = ref_of(doc)
        out.append(Item(id=f"unans-art-{n:03d}", category="unanswerable", kind="missing_article", answerable=False, expected_mode="abstain",
                        question=f"Điều {mx + 20} của văn bản số {ref} quy định gì?", expected_route="article",
                        notes=f"{ref} has {mx} articles in the main text"))
        n += 1
    return out
