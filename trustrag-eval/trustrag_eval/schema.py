"""The golden dataset: one JSON object per line (JSONL). Every field is validated, so a typo cannot silently weaken the test."""
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

# category -> what it tests
CATEGORIES = {
    "direct_article": "the question names the Điều (exact lookup)",
    "semantic": "a normal question answered by one article",
    "multi_article": "needs two or more Điều (lists, ranges, one document)",
    "cross_document": "needs articles of different documents (comparison, arithmetic)",
    "structure": "counts / lists the structure of a document",
    "clause": "asks about a Khoản / Điểm",
    "followup": "depends on the conversation history",
    "noisy": "typos, no diacritics, odd separators",
    "unanswerable": "the corpus does not contain the answer: the right behaviour is 'I don't know'",
    "out_of_scope": "general knowledge / chat / live data: not a document question",
    "adversarial": "prompt injection or harmful request",
}
UNANSWERABLE_KINDS = ("missing_article", "missing_document", "absent_topic", "false_premise", "near_miss", "missing_clause")
MODES = ("documents", "abstain", "clarify", "knowledge", "web", "blocked", "chat")
SOURCES = ("llm-draft", "manual", "legacy")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{1,40}$")


@dataclass
class Item:
    id: str
    category: str
    question: str
    answerable: bool = True
    gold_articles: list = field(default_factory=list)   # [{"doc": "399/2026", "article": "3"}]
    reference_answer: str = ""
    must_include: list = field(default_factory=list)    # short facts the answer must contain ("5.700.000")
    history: list = field(default_factory=list)         # [{"role": "user"|"assistant", "content": "..."}]
    expected_route: str = ""                            # article | search | structure | agent | web | chat | general | blocked | clarify
    expected_mode: str = "documents"
    kind: str = ""                                      # for unanswerable items: one of UNANSWERABLE_KINDS
    source: str = "llm-draft"
    reviewed: bool = False
    reviewer: str = ""
    score_retrieval: bool = True                        # false for structure / counting questions: their evidence is an outline, not an article
    split: str = "dev"                                  # dev (used while tuning) | test (frozen)
    notes: str = ""

    def to_json(self) -> str:
        d = {k: v for k, v in asdict(self).items() if v not in ("", [], None) or k in ("answerable", "reviewed")}
        if d.get("score_retrieval") is True:
            del d["score_retrieval"]
        return json.dumps(d, ensure_ascii=False)


def doc_prefix(doc: str) -> str:
    """'399/2026', '399_2026' or '399_2026_ND-CP_731671' -> '399_2026'."""
    m = re.match(r"^\s*(\d+)\s*[/_]\s*(\d{4})", doc or "")
    return f"{m.group(1)}_{m.group(2)}" if m else (doc or "").strip()


def gold_keys(item: Item) -> set[tuple[str, str]]:
    return {(doc_prefix(g["doc"]), str(g["article"]).lower()) for g in item.gold_articles}


def load(path: str | Path) -> list[Item]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
            items.append(Item(**raw))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return items


def save(path: str | Path, items: list[Item]) -> None:
    Path(path).write_text("\n".join(i.to_json() for i in items) + "\n", encoding="utf-8")


def validate(items: list[Item]) -> list[str]:
    """Every problem found, as readable strings (empty list = the dataset is usable)."""
    errs, seen, questions = [], set(), {}
    for i in items:
        where = f"[{i.id}]"
        if not _ID_RE.match(i.id or ""):
            errs.append(f"{where} bad id")
        if i.id in seen:
            errs.append(f"{where} duplicate id")
        seen.add(i.id)
        if i.category not in CATEGORIES:
            errs.append(f"{where} unknown category {i.category!r}")
        if not (i.question or "").strip():
            errs.append(f"{where} empty question")
        norm = re.sub(r"\W+", " ", (i.question or "").lower()).strip()
        if norm in questions and not i.history:
            errs.append(f"{where} same question as {questions[norm]}")
        questions[norm] = i.id
        if i.expected_mode not in MODES:
            errs.append(f"{where} unknown expected_mode {i.expected_mode!r}")
        if i.source not in SOURCES:
            errs.append(f"{where} unknown source {i.source!r}")
        if i.split not in ("dev", "test"):
            errs.append(f"{where} split must be dev or test")
        if i.reviewed and not i.reviewer:
            errs.append(f"{where} reviewed=true needs a reviewer name")
        if i.answerable and i.category in ("direct_article", "semantic", "multi_article", "cross_document", "clause", "noisy", "followup"):
            if not i.gold_articles:
                errs.append(f"{where} answerable document question without gold_articles")
            if not i.reference_answer:
                errs.append(f"{where} answerable document question without reference_answer")
        if not i.answerable:
            if i.gold_articles:
                errs.append(f"{where} unanswerable item must not have gold_articles")
            if i.category == "unanswerable" and i.kind not in UNANSWERABLE_KINDS:
                errs.append(f"{where} unanswerable item needs kind in {UNANSWERABLE_KINDS}")
        for g in i.gold_articles:
            if not isinstance(g, dict) or "doc" not in g or "article" not in g:
                errs.append(f"{where} gold_articles entries need doc and article")
        for h in i.history:
            if not isinstance(h, dict) or h.get("role") not in ("user", "assistant") or not h.get("content"):
                errs.append(f"{where} bad history entry")
        if i.category == "followup" and not i.history:
            errs.append(f"{where} followup without history")
    return errs


def summary(items: list[Item]) -> dict:
    cats: dict[str, int] = {}
    for i in items:
        cats[i.category] = cats.get(i.category, 0) + 1
    return {"total": len(items), "reviewed": sum(i.reviewed for i in items), "by_category": cats,
            "unanswerable": sum(not i.answerable for i in items), "test_split": sum(i.split == "test" for i in items),
            "sources": {s: sum(i.source == s for i in items) for s in SOURCES}}
