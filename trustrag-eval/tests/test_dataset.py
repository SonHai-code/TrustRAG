from pathlib import Path

import pytest

from trustrag_eval import schema

GOLDEN = Path(__file__).resolve().parent.parent / "dataset" / "golden.jsonl"


@pytest.fixture(scope="module")
def items():
    return schema.load(GOLDEN)


def test_the_shipped_dataset_is_valid(items):
    assert schema.validate(items) == []


def test_size_and_balance_follow_the_plan(items):
    s = schema.summary(items)
    assert 120 <= s["total"] <= 150
    assert s["unanswerable"] >= 25                      # the hallucination set
    assert all(n >= 4 for n in s["by_category"].values())
    assert 0.15 <= s["test_split"] / s["total"] <= 0.35  # a frozen test split exists


def test_every_unanswerable_kind_is_covered(items):
    kinds = {i.kind for i in items if i.category == "unanswerable"}
    assert kinds == set(schema.UNANSWERABLE_KINDS)


def test_nothing_claims_to_be_reviewed_until_a_person_reviews_it(items):
    """The README promises 'N reviewed': that number must come from `review`, never from the seed script."""
    assert not any(i.reviewed for i in items)


def test_gold_articles_exist_in_the_pinned_corpus(items):
    import json
    corpus = json.loads((GOLDEN.parent / "corpus.json").read_text())["articles_per_document"]
    for i in items:
        for g in i.gold_articles:
            n = corpus.get(schema.doc_prefix(g["doc"]))
            assert n and 1 <= int(g["article"]) <= n, f"{i.id}: {g}"


def test_validation_catches_the_mistakes_that_would_weaken_the_test():
    base = dict(id="a-1", category="semantic", question="q", gold_articles=[{"doc": "399/2026", "article": "3"}], reference_answer="r")
    assert schema.validate([schema.Item(**base)]) == []
    assert any("without gold" in e for e in schema.validate([schema.Item(**{**base, "gold_articles": []})]))
    assert any("duplicate id" in e for e in schema.validate([schema.Item(**base), schema.Item(**{**base, "question": "q2"})]))
    assert any("same question" in e for e in schema.validate([schema.Item(**base), schema.Item(**{**base, "id": "a-2"})]))
    assert any("reviewer" in e for e in schema.validate([schema.Item(**{**base, "reviewed": True})]))
    bad = schema.Item(id="u-1", category="unanswerable", question="q", answerable=False, expected_mode="abstain")
    assert any("kind" in e for e in schema.validate([bad]))
    assert any("followup" in e for e in schema.validate([schema.Item(id="f-1", category="followup", question="q", gold_articles=base["gold_articles"], reference_answer="r")]))


def test_doc_prefix_accepts_every_spelling():
    assert {schema.doc_prefix(x) for x in ("399/2026", "399_2026", "399_2026_ND-CP_731671", " 399 / 2026 ")} == {"399_2026"}
