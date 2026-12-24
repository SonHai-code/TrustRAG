"""python -m trustrag_eval <validate|run|draft|review|calibrate>

Exit codes:  0 pass · 1 a quality gate failed · 2 bad usage / bad dataset · 3 evaluation infrastructure error
(the agent, the judge or its API key was unavailable: that says nothing about quality and must not be read as a regression)."""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from trustrag_eval import aggregate, draft as draft_mod, gate, report, review, schema
from trustrag_eval.client import AgentClient, RunCache
from trustrag_eval.llm import Embedder, Judge, JudgeUnavailable
from trustrag_eval.runner import run_all
from trustrag_eval.scoring import LLM_METRICS, score_item

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "dataset" / "golden.jsonl"


def smoke_subset(items: list[schema.Item], per_category: int = 3) -> list[schema.Item]:
    """A stable canary set for pull requests: a few items of every category, chosen by a hash of the id (no randomness)."""
    out = []
    for cat in schema.CATEGORIES:
        pool = sorted((i for i in items if i.category == cat), key=lambda i: hashlib.sha1(i.id.encode()).hexdigest())
        out += pool[: per_category + (2 if cat == "unanswerable" else 0)]
    return out


def _commit() -> str:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:8]
    try:
        return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=5).stdout.strip() or "local"
    except Exception:
        return "local"


def check_corpus(base_url: str, corpus_file: Path, api_key: str = "") -> tuple[str, list[str]]:
    """Compare the documents in the running system with the ones the dataset was written against.
    -> ("ok"|"mismatch"|"unknown", messages). `unknown` = the endpoint is not there (a direct agent URL): a warning, not a failure."""
    import urllib.request
    if not corpus_file.exists():
        return "unknown", ["no corpus.json next to the dataset: the corpus was not checked"]
    want = json.loads(corpus_file.read_text(encoding="utf-8"))["documents"]
    req = urllib.request.Request(base_url.rstrip("/") + "/documents", headers={"x-api-key": api_key} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            have = json.loads(resp.read().decode()).get("documents", [])
    except Exception as exc:
        return "unknown", [f"could not list documents at {base_url}/documents ({type(exc).__name__}): corpus not checked"]
    missing = [d for d in want if d not in have]
    extra = [d for d in have if d not in want]
    msgs = ([f"missing from the index: {', '.join(missing)}"] if missing else []) + ([f"not in the dataset's corpus: {', '.join(extra)}"] if extra else [])
    return ("mismatch" if missing else "ok"), msgs


def cmd_validate(a) -> int:
    items = schema.load(a.dataset)
    errs = schema.validate(items)
    s = schema.summary(items)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    for e in errs:
        print("ERROR", e)
    if a.min_reviewed and s["reviewed"] < a.min_reviewed:
        print(f"ERROR only {s['reviewed']} items are human-reviewed; the README promises at least {a.min_reviewed}")
        return 2
    return 2 if errs else 0


def cmd_run(a) -> int:
    items = schema.load(a.dataset)
    errs = schema.validate(items)
    if errs:
        print("\n".join(errs[:20]), file=sys.stderr)
        return 2
    if a.split:
        items = [i for i in items if i.split == a.split]
    if a.reviewed_only:
        items = [i for i in items if i.reviewed]
    if a.tier == "smoke":
        items = smoke_subset(items)
    if a.limit:
        items = items[: a.limit]
    spec = gate.load_thresholds(a.thresholds)
    policy = spec.get("policy", {})
    state, msgs = check_corpus(a.base_url, Path(a.dataset).parent / "corpus.json", os.getenv("EVAL_API_KEY", ""))
    for m in msgs:
        print(("WARNING: " if state != "mismatch" else "ERROR: ") + m, file=sys.stderr)
    if state == "mismatch" and not a.skip_corpus_check:
        print("INFRASTRUCTURE ERROR: the index does not hold the documents the golden set was written for (use --skip-corpus-check to override).", file=sys.stderr)
        return 3
    judge = None if a.no_judge else Judge(cache_dir=a.cache_dir)
    embedder = Embedder()
    tag = a.tag or _commit()
    client = AgentClient(a.base_url, a.path, api_key=os.getenv("EVAL_API_KEY", ""), token=os.getenv("EVAL_TOKEN", ""), model=a.model)
    cache = None if a.no_cache else RunCache(a.cache_dir, tag)
    print(f"running {len(items)} items against {a.base_url}{a.path} (tag {tag})", file=sys.stderr)
    runs = run_all(items, client, cache, a.workers, progress=lambda n, t, r: print(f"\r{n}/{t}", end="", file=sys.stderr))
    print(file=sys.stderr)
    bad = [r for r in runs if r.infra_error]
    if len(bad) / max(len(runs), 1) > policy.get("max_error_rate", 0.2):
        print(f"INFRASTRUCTURE ERROR: {len(bad)} of {len(runs)} requests failed, for example: {bad[0].error}", file=sys.stderr)
        return 3
    try:
        rows = [score_item(i, r, policy, judge, embedder, LLM_METRICS) for i, r in zip(items, runs)]
    except JudgeUnavailable as exc:
        print(f"INFRASTRUCTURE ERROR: the judge is unavailable ({exc}). No quality verdict was produced.", file=sys.stderr)
        return 3
    agg = aggregate.aggregate(rows)
    baseline = gate.load_baseline(a.baseline)
    checks = gate.evaluate(agg, spec, a.tier, baseline)
    calib = review.calibration(rows, Path(a.dataset).parent / "labels" / "answers.jsonl")
    meta = {"date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": _commit(), "agent_url": a.base_url,
            "answer_model": a.model or "(agent default)", "judge_model": judge.model if judge else "(judge off)",
            "assistant_mode": os.getenv("ASSISTANT_MODE", "(see agent)"), "dataset": f"{Path(a.dataset).name} ({len(items)} items)", "tag": tag}
    md = report.build_report(meta, agg, checks, rows, schema.summary(items), spec, baseline, calib, a.tier)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{dt.datetime.now().strftime('%Y-%m-%d_%H%M')}_{meta['commit']}_{a.tier}"
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps({"meta": meta, "overall": agg["overall"], "by_category": agg["by_category"], "subsets": agg["subsets"],
                                                  "error_rate": agg["error_rate"], "n_items": agg["n_items"], "rows": rows}, ensure_ascii=False), encoding="utf-8")
    (out / "latest.md").write_text(md, encoding="utf-8")
    (out / "latest.json").write_bytes((out / f"{stem}.json").read_bytes())
    if a.save_baseline:
        Path(a.baseline).write_text(json.dumps({"meta": meta, "overall": agg["overall"], "by_category": agg["by_category"], "subsets": agg["subsets"],
                                                "error_rate": agg["error_rate"], "n_items": agg["n_items"]}, ensure_ascii=False), encoding="utf-8")
        print(f"baseline saved to {a.baseline}", file=sys.stderr)
    print(md.split("## Metrics by layer")[0])
    print(f"report: {out / (stem + '.md')}", file=sys.stderr)
    return 0 if gate.verdict(checks) == "PASS" else 1


def cmd_draft(a) -> int:
    judge = Judge(cache_dir=a.cache_dir, max_tokens=1500)
    arts = draft_mod.load_articles(a.chunks)
    existing = [i for i in (schema.load(a.out) if Path(a.out).exists() else [])]
    questions = [i.question for i in existing]
    n = len(existing)
    new: list[schema.Item] = []
    try:
        for (doc, art), v in sorted(arts.items()):
            if v.get("section") or len(v["text"]) < a.min_chars:
                continue
            ok, why = draft_mod.draft_for_article(judge, doc, art, v["title"], v["text"], a.per_article, questions)
            for r in ok:
                q = draft_mod.paraphrase(judge, r["question"]) if a.paraphrase else r["question"]
                questions.append(q)
                n += 1
                new.append(schema.Item(id=f"draft-{n:03d}", category="semantic", question=q, reference_answer=r["reference_answer"],
                                       must_include=r["must_include"], gold_articles=[{"doc": r["doc"], "article": r["article"]}],
                                       expected_route="search", source="llm-draft", reviewed=False,
                                       split="test" if n % 5 == 0 else "dev"))
            for w in why:
                print("rejected:", w, file=sys.stderr)
    except JudgeUnavailable as exc:
        print(f"INFRASTRUCTURE ERROR: {exc}", file=sys.stderr)
        return 3
    new += draft_mod.unanswerable_drafts(arts, start_id=n + 1) if a.unanswerable else []
    schema.save(a.out, existing + new)
    print(f"{len(new)} new drafts appended to {a.out}. They are NOT reviewed: run `python -m trustrag_eval review`.")
    return 0


def cmd_review(a) -> int:
    if a.answers:
        data = json.loads(Path(a.run_json).read_text(encoding="utf-8"))
        n = review.review_answers(data["rows"], Path(a.dataset).parent / "labels" / "answers.jsonl", a.reviewer, a.limit)
        print(f"{n} answers graded")
        return 0
    arts = draft_mod.load_articles(a.chunks) if a.chunks else None
    stats = review.review_items(a.dataset, a.reviewer, arts, a.limit)
    s = schema.summary(schema.load(a.dataset))
    print(stats, f"· reviewed {s['reviewed']}/{s['total']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trustrag_eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("--dataset", default=str(DEFAULT_DATASET)); v.add_argument("--min-reviewed", type=int, default=0); v.set_defaults(fn=cmd_validate)
    r = sub.add_parser("run")
    r.add_argument("--dataset", default=str(DEFAULT_DATASET)); r.add_argument("--thresholds", default=str(ROOT / "thresholds.yaml"))
    r.add_argument("--baseline", default=str(ROOT / "reports" / "baseline.json")); r.add_argument("--out", default=str(ROOT / "reports"))
    r.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://localhost:8000")); r.add_argument("--path", default=os.getenv("EVAL_CHAT_PATH", "/chat/stream"))
    r.add_argument("--model", default=os.getenv("EVAL_MODEL", "")); r.add_argument("--tier", choices=("smoke", "full"), default="full")
    r.add_argument("--split", choices=("dev", "test")); r.add_argument("--reviewed-only", action="store_true"); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=3); r.add_argument("--tag", default=""); r.add_argument("--cache-dir", default=str(ROOT / ".cache"))
    r.add_argument("--no-cache", action="store_true"); r.add_argument("--no-judge", action="store_true"); r.add_argument("--save-baseline", action="store_true"); r.add_argument("--skip-corpus-check", action="store_true")
    r.set_defaults(fn=cmd_run)
    d = sub.add_parser("draft")
    d.add_argument("--chunks", required=True, help="ingestion's data/processed/chunks.jsonl"); d.add_argument("--out", default=str(ROOT / "dataset" / "drafts.jsonl"))
    d.add_argument("--per-article", type=int, default=3); d.add_argument("--min-chars", type=int, default=200); d.add_argument("--paraphrase", action="store_true")
    d.add_argument("--unanswerable", action="store_true"); d.add_argument("--cache-dir", default=str(ROOT / ".cache")); d.set_defaults(fn=cmd_draft)
    w = sub.add_parser("review")
    w.add_argument("--dataset", default=str(DEFAULT_DATASET)); w.add_argument("--reviewer", required=True); w.add_argument("--chunks", default="")
    w.add_argument("--limit", type=int, default=0); w.add_argument("--answers", action="store_true", help="grade answers of a run instead of dataset items")
    w.add_argument("--run-json", default=str(ROOT / "reports" / "latest.json")); w.set_defaults(fn=cmd_review)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
