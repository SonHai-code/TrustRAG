import json
from pathlib import Path

import pytest

from tests.conftest import FakeJudge, make_run
from trustrag_eval import cli, draft, review, schema
from trustrag_eval.client import AgentClient, RunCache, run_from_done
from trustrag_eval.llm import Judge, JudgeUnavailable, extract_json
from trustrag_eval.runner import run_all
from trustrag_eval.scoring import score_item

DONE = {"answer": "5.700.000 đồng [1]", "answer_mode": "documents", "grounded": True, "refusal_reason": None,
        "citations": [{"doc_name": "399_2026_ND-CP_731671", "article": "3", "kind": "document"}],
        "contexts": [{"doc_name": "399_2026_ND-CP_731671", "article": "3", "text": "Vùng I | 5.700.000"}],
        "agent": {"route": "search", "llm_calls": 2}, "latency_ms": {"total_ms": 900}}


def answering(q):
    return [("step", {"node": "plan"}), ("token", {"text": "x"}), ("done", DONE)]


def test_client_parses_the_stream(fake_agent):
    fake_agent["handler"] = answering
    run = AgentClient(fake_agent["url"]).ask("a-1", "Mức lương?", [{"role": "user", "content": "hi"}])
    assert run.answer.startswith("5.700.000") and run.route == "search" and run.nodes == ["plan"]
    assert run.contexts[0]["article"] == "3" and fake_agent["seen"][0]["history"][0]["content"] == "hi"


def test_http_failures_are_infrastructure_not_answers(fake_agent):
    fake_agent["handler"] = lambda q: 401
    run = AgentClient(fake_agent["url"]).ask("a", "q")
    assert run.infra_error and "401" in run.error
    assert AgentClient("http://127.0.0.1:9").ask("a", "q", ).infra_error


def test_an_error_event_without_done_is_infrastructure(fake_agent):
    fake_agent["handler"] = lambda q: [("error", {"detail": "LLM returned 401: expired_secret_key"})]
    run = AgentClient(fake_agent["url"]).ask("a", "q")
    assert run.infra_error and "expired_secret_key" in run.error


def test_run_cache_skips_the_agent_and_never_stores_failures(tmp_path, fake_agent):
    fake_agent["handler"] = answering
    items = [schema.Item(id="a-1", category="semantic", question="q1")]
    cache = RunCache(tmp_path, "t1")
    run_all(items, AgentClient(fake_agent["url"]), cache)
    run_all(items, AgentClient(fake_agent["url"]), RunCache(tmp_path, "t1"))        # a fresh object: reads the file
    assert len(fake_agent["seen"]) == 1
    run_all(items, AgentClient(fake_agent["url"]), RunCache(tmp_path, "t2"))        # another tag (another commit) asks again
    assert len(fake_agent["seen"]) == 2
    fake_agent["handler"] = lambda q: 503
    run_all([schema.Item(id="b", category="semantic", question="q2")], AgentClient(fake_agent["url"]), RunCache(tmp_path, "t1"))
    assert "q2" not in (tmp_path / "runs.jsonl").read_text()


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json("no json") is None


def test_judge_without_a_key_is_unavailable_not_a_zero(tmp_path):
    with pytest.raises(JudgeUnavailable):
        Judge(model="m", api_key="", cache_dir=tmp_path).complete("s", "u")


def test_judge_cache_makes_rescoring_free(tmp_path):
    j = Judge(provider="openai", model="m", api_key="k", cache_dir=tmp_path)
    j._cache[j._key("s", "u")] = '{"ok": true}'
    assert j.complete_json("s", "u") == {"ok": True} and j.calls == 0 and j.cache_hits == 1


def test_scoring_an_answerable_item_end_to_end():
    it = schema.Item(id="a-1", category="semantic", question="Lương vùng I?", gold_articles=[{"doc": "399/2026", "article": "3"}],
                     reference_answer="5.700.000", must_include=["5.700.000"], expected_route="search")
    judge = FakeJudge([{"score": 2, "reason": "ok"}, {"claims": ["a"]}, {"verdicts": [{"supported": True}]},
                       {"useful": [True]}, {"statements": [{"attributed": True}]}])
    row = score_item(it, make_run(), {}, judge)
    m = row["metrics"]
    assert m["hit"] == 1.0 and m["correctness"] == 1.0 and m["faithfulness"] == 1.0 and m["context_precision"] == 1.0 and m["route_ok"] == 1.0
    assert row["judge_failed"] == []


def test_a_refused_answerable_question_is_wrong_without_calling_the_judge():
    it = schema.Item(id="a-1", category="semantic", question="q", gold_articles=[{"doc": "399/2026", "article": "3"}], reference_answer="r")
    judge = FakeJudge()
    row = score_item(it, make_run(refusal_reason="insufficient_evidence", citations=[], contexts=[], answer="Không tìm thấy"), {}, judge)
    assert row["metrics"]["correctness"] == 0.0 and row["metrics"]["over_refusal"] == 1.0 and judge.calls == []


def test_a_judge_reply_that_cannot_be_used_is_reported_not_scored_as_zero():
    it = schema.Item(id="a-1", category="semantic", question="q", gold_articles=[{"doc": "399/2026", "article": "3"}], reference_answer="r")
    row = score_item(it, make_run(), {}, FakeJudge([None, None, None, None, None]))
    assert "correctness" not in row["metrics"] and "correctness" in row["judge_failed"]


def test_failed_runs_produce_an_error_row_without_metrics():
    it = schema.Item(id="a-1", category="semantic", question="q")
    row = score_item(it, make_run(error="HTTP 503", infra_error=True), {})
    assert row["error"] and row["metrics"] == {}


# ---------------- the CLI against a fake agent ----------------
def golden_subset(tmp_path: Path, n_each: int = 2) -> Path:
    items = schema.load(cli.DEFAULT_DATASET)
    keep = []
    for cat in ("semantic", "unanswerable"):
        keep += [i for i in items if i.category == cat][:n_each]
    d = tmp_path / "ds"
    d.mkdir()
    schema.save(d / "golden.jsonl", keep)
    return d / "golden.jsonl"


def agent_for(items):
    gold = {i.question: i for i in items}

    def handler(q):
        it = gold[q]
        if not it.answerable:
            return [("done", {**DONE, "answer": "Không tìm thấy thông tin trong tài liệu được cung cấp.", "grounded": False,
                              "refusal_reason": "insufficient_evidence", "citations": [], "contexts": [], "answer_mode": "documents"})]
        g = it.gold_articles[0]
        art = g["article"]
        return [("done", {**DONE, "citations": [{"doc_name": f"{g['doc'].replace('/', '_')}_ND-CP_1", "article": art, "kind": "document"}],
                          "contexts": [{"doc_name": f"{g['doc'].replace('/', '_')}_ND-CP_1", "article": art, "text": "t"}]})]
    return handler


def run_cli(tmp_path, url, ds, extra=()):
    return cli.main(["run", "--dataset", str(ds), "--base-url", url, "--out", str(tmp_path / "rep"), "--cache-dir", str(tmp_path / "c"),
                     "--baseline", str(tmp_path / "base.json"), "--no-judge", "--workers", "2", "--tag", "t", *extra])


def test_cli_passes_and_writes_a_report(tmp_path, fake_agent, capsys):
    ds = golden_subset(tmp_path)
    fake_agent["handler"] = agent_for(schema.load(ds))
    spec = tmp_path / "t.yaml"
    spec.write_text("gates:\n  - {name: hit, metric: hit, min: 0.5, mode: mean}\n  - {name: abst, metric: abstain_ok, min: 0.5, mode: mean}\n")
    assert run_cli(tmp_path, fake_agent["url"], ds, ["--thresholds", str(spec)]) == 0
    md = (tmp_path / "rep" / "latest.md").read_text()
    assert "PASS" in md.splitlines()[0] and "abstain_ok" in md and (tmp_path / "rep" / "latest.json").exists()


def test_cli_fails_the_gate_when_quality_drops(tmp_path, fake_agent):
    ds = golden_subset(tmp_path)
    fake_agent["handler"] = lambda q: [("done", {**DONE, "citations": [], "contexts": []})]       # answers everything, cites nothing
    spec = tmp_path / "t.yaml"
    spec.write_text("gates:\n  - {name: abst, metric: abstain_ok, min: 0.9, mode: mean}\n")
    assert run_cli(tmp_path, fake_agent["url"], ds, ["--thresholds", str(spec)]) == 1


def test_cli_exit_3_when_the_agent_is_down_never_a_quality_verdict(tmp_path, fake_agent):
    ds = golden_subset(tmp_path)
    fake_agent["handler"] = lambda q: [("error", {"detail": "LLM returned 401: expired_secret_key"})]
    assert run_cli(tmp_path, fake_agent["url"], ds) == 3
    assert not (tmp_path / "rep" / "latest.md").exists()


def test_cli_exit_3_when_the_judge_key_is_missing(tmp_path, fake_agent, monkeypatch):
    ds = golden_subset(tmp_path)
    fake_agent["handler"] = agent_for(schema.load(ds))
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("JUDGE_MODEL", "m")
    args = ["run", "--dataset", str(ds), "--base-url", fake_agent["url"], "--out", str(tmp_path / "rep"), "--cache-dir", str(tmp_path / "c"),
            "--baseline", str(tmp_path / "b.json"), "--tag", "t"]
    assert cli.main(args) == 3


def test_cli_saves_a_baseline_and_the_next_run_compares_to_it(tmp_path, fake_agent):
    ds = golden_subset(tmp_path)
    fake_agent["handler"] = agent_for(schema.load(ds))
    spec = tmp_path / "t.yaml"
    spec.write_text("gates:\n  - {name: regress, metric: hit, drop: 0.05}\n")
    assert run_cli(tmp_path, fake_agent["url"], ds, ["--thresholds", str(spec), "--save-baseline"]) == 0
    assert json.loads((tmp_path / "base.json").read_text())["overall"]["hit"]["mean"] == 1.0
    fake_agent["handler"] = lambda q: [("done", {**DONE, "citations": [], "contexts": [{"doc_name": "x_1", "article": "99", "text": "t"}]})]
    assert run_cli(tmp_path, fake_agent["url"], ds, ["--thresholds", str(spec), "--tag", "t2"]) == 1


def test_smoke_subset_is_small_stable_and_covers_every_category():
    items = schema.load(cli.DEFAULT_DATASET)
    a, b = cli.smoke_subset(items), cli.smoke_subset(list(reversed(items)))
    assert [i.id for i in a] == [i.id for i in b] and 25 <= len(a) <= 45
    assert {i.category for i in a} == set(schema.CATEGORIES) and sum(not i.answerable for i in a) >= 4


def test_validate_command_reports_problems(tmp_path):
    bad = tmp_path / "x.jsonl"
    bad.write_text(json.dumps({"id": "a-1", "category": "nope", "question": "q"}) + "\n")
    assert cli.main(["validate", "--dataset", str(bad)]) == 2
    assert cli.main(["validate"]) == 0
    assert cli.main(["validate", "--min-reviewed", "50"]) == 2     # the shipped drafts are not reviewed yet: the claim cannot be made


# ---------------- drafting and review ----------------
ARTICLE = "Điều 3. Mức lương tối thiểu\nVùng I | 5.700.000 đồng/tháng. Vùng IV | 4.040.000 đồng/tháng."


def test_draft_filters_remove_ungrounded_and_leaky_questions():
    good = {"question": "Lương tối thiểu tháng ở vùng cao nhất là bao nhiêu?", "reference_answer": "5.700.000 đồng", "must_include": ["5.700.000"],
            "evidence": "Vùng I | 5.700.000 đồng/tháng."}
    bad = [{**good, "question": "Lương ở khu vực rẻ nhất?", "evidence": "câu không có trong bài"},
           {**good, "question": "Vùng thấp nhất ra sao?", "must_include": ["9.999.999"]},
           {**good, "question": "Điều 3 quy định lương thế nào?"},
           {**good, "question": "Lương tối thiểu tháng ở vùng cao nhất là bao nhiêu tiền?"}]
    ok, why = draft.draft_for_article(FakeJudge([{"items": [good] + bad}]), "399_2026_ND-CP_731671", "3", "Mức lương", ARTICLE)
    assert [d["question"] for d in ok] == [good["question"]] and len(why) == 4 and ok[0]["doc"] == "399/2026"


def test_unanswerable_drafts_point_past_the_end_of_each_document():
    arts = {("399_2026_ND-CP_731671", str(n)): {"title": "", "text": "x", "section": 0} for n in range(1, 6)}
    out = draft.unanswerable_drafts(arts)
    assert len(out) == 1 and "Điều 25" in out[0].question and not out[0].answerable and schema.validate(out) == []


def test_review_accepts_edits_and_rejects_and_saves_after_each_step(tmp_path):
    path = tmp_path / "d.jsonl"
    items = [schema.Item(id=f"d-{n}", category="semantic", question=f"q{n}", gold_articles=[{"doc": "399/2026", "article": "3"}], reference_answer="r") for n in range(3)]
    schema.save(path, items)
    answers = iter(["a", "e", "đáp án mới", "A; B", "r"])
    stats = review.review_items(path, "Lực", ask=lambda p: next(answers), say=lambda *a: None)
    assert stats == {"accepted": 1, "edited": 1, "rejected": 1, "skipped": 0}
    left = schema.load(path)
    assert len(left) == 2 and all(i.reviewed and i.reviewer == "Lực" for i in left) and any(i.reference_answer == "đáp án mới" for i in left)


def test_review_puts_the_hard_categories_first(tmp_path):
    path = tmp_path / "d.jsonl"
    schema.save(path, [schema.Item(id="s-1", category="semantic", question="a", gold_articles=[{"doc": "1/2026", "article": "1"}], reference_answer="r"),
                       schema.Item(id="u-1", category="unanswerable", question="b", answerable=False, kind="absent_topic", expected_mode="abstain")])
    seen = []
    review.review_items(path, "x", ask=lambda p: "q", say=lambda t="": seen.append(t))
    assert any("u-1" in str(s) for s in seen[:2])


def test_answer_grading_feeds_the_judge_calibration(tmp_path):
    rows = [{"id": f"a-{n}", "category": "semantic", "question": "q", "reference": "r", "answer": f"ans{n}", "answerable": True, "error": "",
             "metrics": {"correctness": c}} for n, c in enumerate([1.0, 1.0, 0.5, 0.0, 1.0, 0.0])]
    labels = tmp_path / "labels" / "answers.jsonl"
    grades = iter(["2", "2", "1", "0", "0", "0"])
    assert review.review_answers(rows, labels, "Lực", limit=10, ask=lambda p: next(grades), say=lambda *a: None) == 6
    cal = review.calibration(rows, labels)
    assert cal["n"] == 6 and 0 <= cal["agreement"] <= 1 and cal["kappa"] is not None
    assert review.calibration(rows[:2], labels) is None            # too few graded answers to say anything
