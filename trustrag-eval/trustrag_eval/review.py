"""Human review. Two modes:
  items    accept / edit / reject the LLM-drafted dataset items (unanswerable and multi-document items first)
  answers  grade 0/1/2 the agent's answers from the last run, to measure how far the LLM judge agrees with a person
Saves after every decision, so you can stop at any time. `ask` and `say` are injectable for tests."""
import hashlib
import json
import random
from pathlib import Path

from trustrag_eval import schema

PRIORITY = ("unanswerable", "cross_document", "multi_article", "clause", "followup", "structure")


def ahash(answer: str) -> str:
    return hashlib.sha1((answer or "").strip().encode()).hexdigest()[:12]


def review_items(path: str | Path, reviewer: str, articles: dict | None = None, limit: int = 0, seed: int = 7,
                 ask=input, say=print) -> dict:
    items = schema.load(path)
    todo = [i for i in items if not i.reviewed]
    rng = random.Random(seed)
    rng.shuffle(todo)
    todo.sort(key=lambda i: PRIORITY.index(i.category) if i.category in PRIORITY else len(PRIORITY))
    if limit:
        todo = todo[:limit]
    stats = {"accepted": 0, "edited": 0, "rejected": 0, "skipped": 0}
    for n, it in enumerate(todo, 1):
        say(f"\n── {n}/{len(todo)} · {it.id} · {it.category} · split={it.split}")
        if it.history:
            say("history: " + " | ".join(f"{h['role']}: {h['content'][:80]}" for h in it.history))
        say(f"Q: {it.question}")
        say(f"gold: {', '.join(g['doc'] + ' Điều ' + str(g['article']) for g in it.gold_articles) or '— (unanswerable)'}")
        say(f"reference: {it.reference_answer or '—'}")
        if it.must_include:
            say(f"must include: {it.must_include}")
        if articles:
            for g in it.gold_articles[:2]:
                a = next((v for (d, art), v in articles.items() if d.startswith(schema.doc_prefix(g['doc'])) and art == str(g['article'])), None)
                if a:
                    say(f"--- Điều {g['article']} ---\n{a['text'][:900]}")
        while True:
            c = ask("[a]ccept  [e]dit answer  [g]old edit  [r]eject  [s]kip  [q]uit > ").strip().lower()
            if c == "a":
                it.reviewed, it.reviewer = True, reviewer
                stats["accepted"] += 1
            elif c == "e":
                new = ask("new reference answer > ").strip()
                if new:
                    it.reference_answer = new
                facts = ask("must_include (; separated, empty = keep) > ").strip()
                if facts:
                    it.must_include = [f.strip() for f in facts.split(";") if f.strip()]
                it.reviewed, it.reviewer = True, reviewer
                stats["edited"] += 1
            elif c == "g":
                raw = ask("gold as 'doc:article,doc:article' (e.g. 399/2026:3,399/2026:4) > ").strip()
                it.gold_articles = [{"doc": p.split(":")[0], "article": p.split(":")[1]} for p in raw.split(",") if ":" in p]
                continue
            elif c == "r":
                items = [x for x in items if x.id != it.id]
                stats["rejected"] += 1
            elif c == "s":
                stats["skipped"] += 1
            elif c == "q":
                schema.save(path, items)
                return stats
            else:
                continue
            break
        schema.save(path, items)
    return stats


def review_answers(rows: list[dict], labels_path: str | Path, reviewer: str, limit: int = 30, seed: int = 11, ask=input, say=print) -> int:
    """Grade answers blind (the judge's score is not shown). Labels are tied to the exact answer text by a hash."""
    path = Path(labels_path)
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["id"], r["answer_hash"])] = r
    cands = [r for r in rows if not r["error"] and r["answerable"] and r.get("reference") and (r["id"], ahash(r["answer"])) not in done]
    random.Random(seed).shuffle(cands)
    n = 0
    for r in cands[:limit]:
        say(f"\n── {r['id']} · {r['category']}\nQ: {r['question']}\nreference: {r['reference']}\nANSWER: {r['answer']}")
        while True:
            g = ask("grade 2=correct 1=partly 0=wrong  [s]kip [q]uit > ").strip().lower()
            if g in ("0", "1", "2"):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": r["id"], "answer_hash": ahash(r["answer"]), "human": int(g), "reviewer": reviewer}, ensure_ascii=False) + "\n")
                n += 1
                break
            if g == "s":
                break
            if g == "q":
                return n
    return n


def calibration(rows: list[dict], labels_path: str | Path) -> dict | None:
    from trustrag_eval.stats import cohen_kappa
    path = Path(labels_path)
    if not path.exists():
        return None
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        labels[(r["id"], r["answer_hash"])] = r["human"]
    human, model = [], []
    for r in rows:
        key = (r["id"], ahash(r["answer"]))
        if key in labels and "correctness" in r["metrics"]:
            human.append(labels[key])
            model.append(round(r["metrics"]["correctness"] * 2))
    if len(human) < 5:
        return None
    return {"n": len(human), "agreement": sum(a == b for a, b in zip(human, model)) / len(human), "kappa": cohen_kappa(human, model)}
