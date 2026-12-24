# WORKLOG — Phase 5 (Evaluation)

Written 2026-11-28 while implementing the plan from 2026-11-27. Read this first when you come back to the evaluation work.

## 0. One-paragraph summary
A new package `trustrag-eval` (stdlib + PyYAML) runs the agent over a 148-item golden dataset, scores it with deterministic metrics
(retrieval, citations, routing, abstention) and judged metrics (RAGAS-style faithfulness / answer relevancy / context precision /
context recall, plus a correctness judge), applies gates from `thresholds.yaml` with bootstrap confidence intervals, and writes a
Markdown + JSON report. CI has three tiers (offline / smoke / full). The agent got one small change: `EXPOSE_CONTEXTS` so the final
event can carry the full passages. **Nothing has been run against the real agent, index or judge yet** — only against fakes.

## 1. What existed before
* `eval/questions.jsonl` (15 retrieval questions with gold articles) and `eval/baseline_results.md` (Recall@k, MRR of phase 3) at the repo root.
* `trustrag-agent-service/eval/agent_probe.jsonl` + `run_probe.py` (27 routing probes, prints route/mode; no scoring).
* The corpus: 3 documents, **40 articles** (398/2026: 5, 399/2026: 5, 401/2026: 30), from `data/processed/chunks.jsonl` (2026-11-19).
  The Quyết định 133/2026/QĐ-UBND discussed in earlier work is NOT in that file, so the dataset does not cover it.
Both old files are untouched. 7 of the old questions were reused (`source: legacy`).

## 2. What was built (all under `microservices/trustrag-eval/`)
| file | purpose |
|---|---|
| `trustrag_eval/schema.py` | `Item` dataclass, 11 categories, validation (duplicate ids/questions, gold needed for answerable doc questions, reviewer needed when reviewed, …) |
| `trustrag_eval/client.py` | SSE client for `/chat/stream`; `Run` record; `RunCache` (per commit tag; never caches environment failures) |
| `trustrag_eval/llm.py` | judge client (Anthropic or OpenAI-compatible, temp 0, retry, disk cache), `JudgeUnavailable`, embedding client for answer relevancy |
| `trustrag_eval/metrics/{retrieval,citations,routing,abstention}.py` | deterministic metrics |
| `trustrag_eval/metrics/judged.py` | correctness judge, abstention judge, faithfulness, answer relevancy, context precision (average precision), context recall |
| `trustrag_eval/scoring.py`, `runner.py`, `aggregate.py`, `stats.py` | item scoring, threaded runner, CIs / by category / by subset, Cohen's κ |
| `trustrag_eval/gate.py` + `thresholds.yaml` | gates: `min` / `max` (mode `ci` or `mean`), `drop` vs baseline, tiers smoke/full, per-category gates |
| `trustrag_eval/report.py` | the Markdown report |
| `trustrag_eval/draft.py`, `review.py` | LLM drafting with mechanical filters; human review CLI (items and answers) + judge calibration |
| `trustrag_eval/cli.py` | `validate`, `run`, `draft`, `review`; exit codes 0/1/2/3 |
| `dataset/golden.jsonl`, `dataset/corpus.json`, `dataset/MIN_REVIEWED` | 148 items; pinned corpus; reviewed-count floor for CI |
| `.github/workflows/eval.yml` | offline / smoke / full jobs |
| `tests/` | 56 tests, no network |

Agent change (`trustrag-agent-service`): `settings.EXPOSE_CONTEXTS` (default **false**) → `done.contexts` = `[{id, doc_name, article, origin, score, text}]`
for every passage given to the model; test added in `tests/test_understand.py`; `.env.example` updated. Agent suite: 325 passed, 2 skipped.

## 3. The dataset
* Drafted by me (Claude) from the real article text. Categories: direct_article 15, semantic 35, multi_article 12, cross_document 10,
  structure 8, clause 8, followup 10, noisy 10, **unanswerable 30**, out_of_scope 6, adversarial 4.
* Unanswerable kinds: missing_article 6, missing_document 6, absent_topic 8, false_premise 4, near_miss 4, missing_clause 2.
* Split: every 4th item per category is `test` (33 items).
* **Grounding check done** (script, not by hand): every `must_include` fact of the document-based items occurs verbatim in the gold
  articles' text; the only two that do not are article COUNTS (`fol-006`, `noi-010`: "30"), which come from the outline. Every gold
  article exists in the pinned corpus. Document counts (5/5/30) were counted from the chunks.
* **Not human-reviewed. `reviewed: false` everywhere.** A test fails if the seed claims otherwise.
* Items I would double-check first when reviewing: `crs-007` (30 % arithmetic assumption), `crs-008` (weekly → monthly conversion),
  `crs-010` (54 days between 29/10 and 22/12), `sem-035`, `mul-008`, `cla-005`, and any that reference text I only saw truncated
  (398 Điều 3 khoản 2+, 399 Điều 3 khoản 3 đ, 401 Điều 7, 10, 12, 15–17, 20–26 details). `una-021..030` need a person to confirm the
  corpus truly lacks the thing (I checked the visible text only).
* Gold for 398 "Phụ lục" (Mẫu số 01…) sits in the chunk labelled Điều 5 (the appendix is attached to the last article). I used Điều 2
  for the Mẫu số 01 question because Điều 2 also states it.

## 4. Decisions and why
1. **Layered metrics, not one number.** The failures so far were routing/parsing, so routing, retrieval, citations, generation and abstention are separate.
2. **Deterministic first.** Retrieval/citation metrics use exact gold articles: no judge bias, free, stable. RAGAS-style context metrics are the cross-check.
3. **RAGAS implemented, not imported.** Reasons: Vietnamese prompts, caching, offline tests, no heavy dependency, network is off here. Same definitions; scores won't be numerically identical to the `ragas` package. (Not done: an optional adapter to the real library.)
4. **Answer relevancy uses the project's bge-m3 embedding service** (`EMBED_URL`) instead of an external embedding API.
5. **Abstention is judged by structure first** (`refusal_reason`, `answer_mode`, the standard sentence); the judge only reads free text when the agent answered from general knowledge. `allow_labelled_knowledge=false` by default: strict, and the report prints the rate so the policy can be debated.
6. **Gates use confidence intervals** (`mode: ci`) so 30-item categories do not flap; deterministic metrics use the mean.
7. **Exit code 3 for infrastructure.** Because of the expired-key incident on 2026-11-26: a dead key, down agent, or wrong index must never look like a quality result (or a pass).
8. **Corpus pin.** The golden set is only valid for the exact documents it was written against.
9. **Structure items are not scored on article retrieval** (`score_retrieval=false`): their evidence is an outline.
10. **Thresholds are provisional** and the report says so; they must be set from a measured baseline.

## 5. Bugs found and fixed while building (so you know they were real)
* `abstention.score` leaked a string (`_outcome`) into the numeric metrics → aggregation crashed. Fixed: `_`-prefixed keys go to `row["info"]`.
* Near-duplicate filter compared punctuation-attached tokens ("nhiêu?" vs "nhiêu") and missed a duplicate. Fixed with `\w+` tokens.
* A duplicate question (`noi-009` vs `mul-004`) was caught by the validator.
* Structure questions would have scored `hit=0` forever (outline passages have no article) and dragged the global hit gate. Fixed with `score_retrieval`.
* Expected-mode "abstain" counted a clarifying question as a mode failure; clarify is now accepted.

## 6. Verification actually performed
* `pytest` in `trustrag-eval`: **56 passed** (dataset validity and balance, every metric, gates incl. CI/tier/baseline, report sections, client SSE parsing, caching, CLI exit codes 0/1/3 against a fake HTTP agent, draft filters, review flow, calibration).
* Agent: 325 passed, 2 skipped.
* A synthetic full report was rendered from the real 148-item dataset with fake runs to check the layout.
* **NOT verified:** a run against the real agent/gateway, a real judge (prompt quality, parse rate, cost), the embedding endpoint, the GitHub workflow itself (YAML written, never executed), PyYAML on your machine.

## 7. What you need to do next (in order)
1. Extract the bundle (see the chat message). Delete the temporary `eval-bundle.tgz` in `microservices/`.
2. Deploy/restart a **staging** agent with `EXPOSE_CONTEXTS=true` and `ASSISTANT_MODE` as in production; its index must hold exactly 398, 399, 401.
3. `cd microservices/trustrag-eval && pip install -r requirements-dev.txt && pytest -q` (expect 56 passed).
4. Fill `.env` (EVAL_BASE_URL, JUDGE_*, EMBED_URL). Use a judge from a different provider than the agent's model.
5. `python -m trustrag_eval run --no-judge` first (deterministic numbers only, free). Read `reports/latest.md`.
6. Review ≥ 50 items: `python -m trustrag_eval review --reviewer "Lực" --chunks ../../data/processed/chunks.jsonl`, then set `dataset/MIN_REVIEWED` to the number you reached and edit the README sentence "Human-reviewed: N of 148".
7. Full run with judge, then `review --answers` (30 answers) for the κ calibration.
8. Three baseline runs on different days → set thresholds → `provisional: false` → commit `reports/baseline.json`.
9. Add `EVAL_BASE_URL`, `JUDGE_*`, `EMBED_URL` (variables) and `EVAL_API_KEY`, `JUDGE_API_KEY` (secrets) in GitHub to switch on the smoke/full jobs.

## 8. Known risks / open questions
* Judge prompts are untested on real model output; check `judge_failed` counts in the first report.
* The first real run will probably show low abstention on unanswerable items if the agent falls back to general knowledge (assistant mode). That is a finding, not a harness bug; decide the policy (`allow_labelled_knowledge`).
* `EXPOSE_CONTEXTS` enlarges the SSE event; keep it off in production.
* The gateway path `/agent/chat/stream` may require auth: set `EVAL_API_KEY` / `EVAL_TOKEN`; the corpus check calls `{EVAL_BASE_URL}/documents` and is skipped (warning) on a direct agent URL.
* Not implemented from the plan: PR comment trend graph, automatic baseline update, optional `ragas` backend, a gateway-based drafting mode (drafts read `chunks.jsonl`).
