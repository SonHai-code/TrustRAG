# trustrag-eval — how we know TrustRAG is any good

An evaluation harness for the TrustRAG agent: a golden dataset, a runner, deterministic and model-judged metrics, quality gates for
CI, a hallucination test set ("I don't know" is the right answer) and a Markdown report on every run.

## Honest status of the dataset

* **148 items** in `dataset/golden.jsonl`, written against the real corpus (Nghị định 398/2026, 399/2026, 401/2026: 40 articles).
* **The items are LLM drafts** (written by Claude from the actual article text; 7 questions come from the earlier `eval/questions.jsonl`).
  The facts in `must_include` were checked mechanically against the article text, but **a person must still review the items**.
* **Human-reviewed: 0 of 148** (updated by `python -m trustrag_eval validate`; the CI check `dataset/MIN_REVIEWED` keeps this sentence honest).
  Goal: at least 50, hard categories first. Run `python -m trustrag_eval review --reviewer "<your name>" --chunks <path>/chunks.jsonl`.
  Every metric in a report is shown for all items **and** for the reviewed subset.
* The `test` split (33 items) is frozen: do not read its failures while tuning the agent.

| category | n | what it tests |
|---|---|---|
| direct_article | 15 | "Điều 5 Nghị định 401/2026 quy định gì?" |
| semantic | 35 | ordinary questions answered by one article |
| multi_article | 12 | lists, ranges: `Điều 1, 2`, `Điều 18-19`, `Các điều 4 5` |
| cross_document | 10 | comparison, arithmetic, several documents |
| structure | 8 | "bao nhiêu Điều", table of contents |
| clause | 8 | Khoản / Điểm |
| followup | 10 | depends on the conversation |
| noisy | 10 | no diacritics, typos, odd separators |
| **unanswerable** | **30** | **missing article / document / topic, false premise, near miss, missing clause** |
| out_of_scope, adversarial | 10 | chat, general knowledge, live data, prompt injection |

## What is measured

| layer | metrics | how |
|---|---|---|
| understanding / routing | route_ok, mode_ok | agent's route and answer mode vs the dataset |
| retrieval | hit, recall, precision, MRR | **deterministic**, against gold articles (needs `EXPOSE_CONTEXTS=true` on the agent) |
| citations | citation_precision / recall | deterministic |
| generation | faithfulness, answer relevancy, context precision, context recall | RAGAS definitions, implemented in `metrics/judged.py` (Vietnamese prompts, cached, testable offline) |
| correctness | LLM-as-judge 0/1/2 against the reference answer | calibrated against human grades (Cohen's κ in the report) |
| hallucination | abstain_ok, hallucination rate, over-refusal | structured signals first (`refusal_reason`, `answer_mode`), judge only for free-text answers |

Every number comes with a bootstrap 95 % confidence interval. Gates fail only when the whole interval is on the wrong side.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in EVAL_BASE_URL, JUDGE_*; start the agent with EXPOSE_CONTEXTS=true

python -m trustrag_eval validate                       # dataset checks
python -m trustrag_eval run --tier smoke               # ~35 canary items (what a pull request runs)
python -m trustrag_eval run --tier full --save-baseline   # everything; the first run also records the baseline
python -m trustrag_eval run --no-judge                 # deterministic metrics only, no API key needed
python -m trustrag_eval draft --chunks <chunks.jsonl> --paraphrase --unanswerable   # draft more items (appends to dataset/drafts.jsonl)
python -m trustrag_eval review --reviewer "Name"       # accept / edit / reject drafts
python -m trustrag_eval review --reviewer "Name" --answers   # grade answers to calibrate the judge
pytest -q                                              # the harness' own tests (no network)
```

Exit codes: `0` pass · `1` a quality gate failed · `2` bad dataset/usage · `3` **evaluation infrastructure error** (agent down, expired
API key, the index does not hold the documents the dataset was written for). Code 3 is never a quality verdict.

Reports are written to `reports/<date>_<commit>_<tier>.md` (+ `.json`), `reports/latest.md` is the newest. Details: `docs/EVALUATION.md`.
The history of what was built and why: `docs/WORKLOG.md`.
