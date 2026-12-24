"""Run every dataset item against the agent (cached), then score. Order of the output = order of the dataset."""
from concurrent.futures import ThreadPoolExecutor

from trustrag_eval.client import Run, RunCache
from trustrag_eval.schema import Item


def run_all(items: list[Item], client, cache: RunCache | None = None, workers: int = 3, docs: list | None = None,
            progress=None) -> list[Run]:
    def one(item: Item) -> Run:
        key = cache.key(item.question, item.history, docs) if cache else ""
        hit = cache.get(key, item.id) if cache else None
        if hit is not None:
            return hit
        run = client.ask(item.id, item.question, item.history, docs)
        if cache:
            cache.put(key, run)
        return run

    out: list[Run] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for n, run in enumerate(pool.map(one, items), 1):
            out.append(run)
            if progress:
                progress(n, len(items), run)
    return out
