# Evaluation guide

## 1. The flow of one run

```
dataset/golden.jsonl ──► runner ──► agent (SSE /chat/stream)  ──► Run  ──► .cache/runs.jsonl   (keyed by commit tag)
                                                               │
                      corpus.json ──► corpus check (exit 3)    ▼
                                         scoring: deterministic metrics + judged metrics (.cache/judge.jsonl)
                                                               ▼
                         aggregate (CI, by category, by subset) ──► gate (thresholds.yaml) ──► report.md + report.json
```

* **Cache.** Raw agent outputs are cached per commit tag and judge replies per prompt, so re-scoring costs nothing and changing a
  threshold never re-asks the model. `--no-cache` forces fresh answers.
* **Corpus check.** `dataset/corpus.json` lists the documents the items were written against. If the index lacks one, the run stops
  with exit 3 (a different index makes the gold articles meaningless). Extra documents only produce a warning.
* **Judge.** Use a different model family from the one that answers (avoids self-preference). Temperature 0, JSON-only replies; a reply
  that cannot be parsed is counted as `judge_failed`, never as 0.

## 2. Abstention policy (the hallucination set)

For `unanswerable` items the agent passes when it abstains (`refusal_reason=insufficient_evidence`, the standard sentence, or a
clarifying question). In assistant mode it may answer from general knowledge instead: with `policy.allow_labelled_knowledge: false`
(default) that passes only when the judge confirms the answer says the documents do not contain it **and** invents nothing.
The report prints how many unanswerable questions were answered from general knowledge so the policy can be argued with data.

## 3. Setting thresholds

`thresholds.yaml` ships with **provisional** values. Procedure:
1. Review at least 50 items; grade 30 answers (`review --answers`) and check κ ≥ 0.6.
2. Run `run --tier full --save-baseline` three times (different days). Look at the spread.
3. Set each `min` to (lowest observed lower-CI bound) − a margin, each `max` likewise; set `provisional: false`.
4. Commit `reports/baseline.json`. From now on regression gates (`drop`) compare against it.
5. Raising a threshold needs a PR with the report attached; lowering one needs a reason in the PR description.

## 4. CI tiers (`.github/workflows/eval.yml`)

| tier | when | what | cost |
|---|---|---|---|
| offline | every push / PR | harness tests + dataset validation + the reviewed-count claim | free, seconds |
| smoke | PRs, if `EVAL_BASE_URL` is configured | 35 canary items, real agent and judge, gates tagged `smoke`, report posted on the PR | about 35 agent runs + judge calls |
| full | nightly, push to main, manual | all items, all gates, report as artifact and job summary | about 150 runs + judge calls |

Repository variables: `EVAL_BASE_URL`, `EVAL_CHAT_PATH`, `JUDGE_PROVIDER`, `JUDGE_MODEL`, `EMBED_URL`. Secrets: `EVAL_API_KEY`, `JUDGE_API_KEY`.
The target should be a **staging** agent started with `EXPOSE_CONTEXTS=true`, pointing at an index that holds exactly the three documents.

## 5. Adding a case

Every bug found in production becomes a dataset item (`source: manual`, `reviewed: true`) in the category where it belongs. Examples
already covered: `Điều 1, 2 Số 133/…` (multi_article / noisy), counting `Điều` (structure), unanswerable `Điều 99`.

## 6. Known limits

* The first full run has never been executed against the real system; numbers, thresholds and the judge prompts are untested in production.
* Vietnamese judge prompts are English instructions over Vietnamese content; calibrate with `review --answers`.
* 30 items per hard category means wide intervals: do not read small differences as progress.
* Structure items use the outline as evidence, so they are excluded from article-retrieval metrics (`score_retrieval: false`).
* `ragas` itself is not used: the four metrics follow its definitions but are implemented here (cacheable, Vietnamese, offline-testable).
  Scores will not be numerically identical to the library's.
