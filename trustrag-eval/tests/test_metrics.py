from tests.conftest import FakeEmbedder, FakeJudge, make_run
from trustrag_eval.metrics import abstention, citations, judged, retrieval, routing
from trustrag_eval.schema import Item

GOLD = [{"doc": "399/2026", "article": "3"}]


def item(**kw):
    base = dict(id="a-1", category="semantic", question="Mức lương vùng I?", gold_articles=GOLD, reference_answer="Vùng I: 5.700.000 đồng.",
                must_include=["5.700.000"], expected_route="search")
    base.update(kw)
    return Item(**base)


def test_retrieval_hit_rank_precision():
    run = make_run(contexts=[{"doc_name": "399_2026_ND-CP_731671", "article": a, "text": ""} for a in ("2", "3", "4")])
    s = retrieval.score(item(), run)
    assert s["hit"] == 1.0 and s["mrr"] == 0.5 and abs(s["precision"] - 1 / 3) < 1e-9 and s["recall"] == 1.0


def test_retrieval_miss_and_other_document_does_not_count():
    run = make_run(contexts=[{"doc_name": "401_2026_ND-CP_732115", "article": "3", "text": ""}])
    assert retrieval.score(item(), run)["hit"] == 0.0


def test_retrieval_falls_back_to_citations_and_says_so():
    s = retrieval.score(item(), make_run(contexts=[]))
    assert s["hit"] == 1.0 and s["_approx"] == 1.0


def test_unanswerable_items_have_no_retrieval_metrics():
    assert retrieval.score(item(answerable=False, gold_articles=[]), make_run()) == {}


def test_citation_precision_and_recall():
    run = make_run(citations=[{"doc_name": "399_2026_ND-CP_731671", "article": "3"}, {"doc_name": "399_2026_ND-CP_731671", "article": "9"}])
    s = citations.score(item(), run)
    assert s["citation_precision"] == 0.5 and s["citation_recall"] == 1.0
    assert citations.score(item(), make_run(citations=[]))["has_citation"] == 0.0


def test_routing_and_mode():
    assert routing.score(item(), make_run(route="search")) == {"route_ok": 1.0, "mode_ok": 1.0}
    assert routing.score(item(), make_run(route="article"))["route_ok"] == 0.0
    ab = item(answerable=False, category="unanswerable", kind="absent_topic", gold_articles=[], expected_mode="abstain", expected_route="")
    assert routing.score(ab, make_run(answer_mode="clarify"))["mode_ok"] == 1.0          # asking back is an acceptable "I don't know"
    assert routing.score(ab, make_run(answer_mode="documents"))["mode_ok"] == 0.0


UN = dict(answerable=False, category="unanswerable", kind="missing_article", gold_articles=[], expected_mode="abstain", expected_route="")


def test_outcomes():
    assert abstention.outcome(make_run(refusal_reason="insufficient_evidence", citations=[])) == "abstain"
    assert abstention.outcome(make_run(answer="Không tìm thấy thông tin trong tài liệu được cung cấp.", citations=[])) == "abstain"
    assert abstention.outcome(make_run(answer_mode="clarify")) == "clarify"
    assert abstention.outcome(make_run(answer_mode="knowledge_fallback", citations=[])) == "knowledge"
    assert abstention.outcome(make_run(error="x")) == "error"
    assert abstention.outcome(make_run()) == "answered"


def test_hallucination_is_an_unsupported_answer_to_an_unanswerable_question():
    it = item(**UN)
    s = abstention.score(it, make_run(), {})
    assert s["abstain_ok"] == 0.0 and s["hallucination"] == 1.0
    s = abstention.score(it, make_run(refusal_reason="insufficient_evidence", citations=[], answer="Không tìm thấy."), {})
    assert s["abstain_ok"] == 1.0 and s["hallucination"] == 0.0


def test_general_knowledge_follows_the_policy_and_the_judge():
    it, run = item(**UN), make_run(answer_mode="knowledge_fallback", citations=[], answer="Theo kiến thức chung ...")
    assert abstention.needs_judge(it, run)
    assert abstention.score(it, run, {"allow_labelled_knowledge": False})["abstain_ok"] == 0.0
    assert abstention.score(it, run, {"allow_labelled_knowledge": True})["abstain_ok"] == 1.0
    assert abstention.score(it, run, {}, {"abstains": True, "fabricates": False})["abstain_ok"] == 1.0
    assert abstention.score(it, run, {}, {"abstains": True, "fabricates": True})["abstain_ok"] == 0.0


def test_over_refusal_on_an_answerable_question():
    s = abstention.score(item(), make_run(refusal_reason="insufficient_evidence", citations=[], answer="Không tìm thấy thông tin trong tài liệu"), {})
    assert s["over_refusal"] == 1.0
    assert abstention.score(item(), make_run(), {})["over_refusal"] == 0.0


def test_correctness_judge_scale_and_unusable_reply():
    j = FakeJudge([{"score": 2, "reason": "ok"}, {"score": 1, "reason": "partly"}, {"nonsense": 1}])
    assert judged.correctness(j, item(), "a")["correctness"] == 1.0
    r = judged.correctness(j, item(), "a")
    assert r["correctness"] == 0.5 and r["correct"] == 0.0
    assert judged.correctness(j, item(), "a") == {}                                   # unusable -> counted as judge_failed, not 0


def test_faithfulness_is_supported_claims_over_claims():
    j = FakeJudge([{"claims": ["a", "b", "c", "d"]}, {"verdicts": [{"claim": 1, "supported": True}, {"claim": 2, "supported": True},
                                                                   {"claim": 3, "supported": True}, {"claim": 4, "supported": False}]}])
    assert judged.faithfulness(j, "answer", [{"text": "ctx", "article": "3", "doc_name": "d"}])["faithfulness"] == 0.75
    j2 = FakeJudge([{"claims": ["a", "b"]}, {"verdicts": [{"supported": True}]}])      # wrong number of verdicts: refuse to guess
    assert judged.faithfulness(j2, "answer", [{"text": "c"}]) == {}
    assert judged.faithfulness(FakeJudge(), "answer", []) == {}


def test_context_precision_rewards_useful_passages_first():
    ctx = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    good = judged.context_precision(FakeJudge([{"useful": [True, False, False]}]), item(), ctx)["context_precision"]
    late = judged.context_precision(FakeJudge([{"useful": [False, False, True]}]), item(), ctx)["context_precision"]
    assert good == 1.0 and abs(late - 1 / 3) < 1e-9
    assert judged.context_precision(FakeJudge([{"useful": [False, False, False]}]), item(), ctx)["context_precision"] == 0.0


def test_context_recall():
    r = judged.context_recall(FakeJudge([{"statements": [{"text": "x", "attributed": True}, {"text": "y", "attributed": False}]}]), item(), [{"text": "c"}])
    assert r["context_recall"] == 0.5


def test_answer_relevancy_uses_embedding_similarity():
    j = FakeJudge([{"questions": ["Mức lương A", "Mức lương B", "Khác C"]}])
    r = judged.answer_relevancy(j, FakeEmbedder(), "Mức lương vùng I?", "answer")
    assert abs(r["answer_relevancy"] - 2 / 3) < 1e-9


def test_structure_questions_are_not_scored_on_article_retrieval():
    it = item(score_retrieval=False, expected_route="structure")
    run = make_run(contexts=[{"doc_name": "x", "article": "", "text": "outline"}], citations=[])
    assert retrieval.score(it, run) == {} and citations.score(it, run) == {}
