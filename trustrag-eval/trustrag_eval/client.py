"""Ask the running agent (through its SSE endpoint) and keep what the evaluation needs. Standard library only."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Run:
    id: str
    answer: str = ""
    answer_mode: str = ""
    refusal_reason: str | None = None
    grounded: bool = False
    route: str = ""
    citations: list = field(default_factory=list)   # [{"doc_name", "article"}]
    contexts: list = field(default_factory=list)    # [{"doc_name", "article", "text"}]: what the model was given (needs EXPOSE_CONTEXTS=true)
    nodes: list = field(default_factory=list)       # the graph steps that ran, in order
    understood: dict = field(default_factory=dict)  # the decision of the "understand" step
    latency_ms: float = 0.0
    llm_calls: int = 0
    error: str = ""
    infra_error: bool = False                       # the agent / gateway / key failed: not a quality result


class AgentClient:
    def __init__(self, base_url: str, path: str = "/chat/stream", api_key: str = "", token: str = "", model: str = "",
                 timeout: float = 180.0, top_k: int = 5):
        self.base_url, self.path, self.model, self.timeout, self.top_k = base_url.rstrip("/"), path, model, timeout, top_k
        self.headers = {"content-type": "application/json"}
        if api_key:
            self.headers["x-api-key"] = api_key
        if token:
            self.headers["authorization"] = f"Bearer {token}"

    def ask(self, item_id: str, question: str, history: list | None = None, docs: list | None = None) -> Run:
        body = {"question": question, "top_k": self.top_k, "history": history or []}
        if docs:
            body["docs"] = docs
        if self.model:
            body["model"] = self.model
        req = urllib.request.Request(self.base_url + self.path, json.dumps(body).encode(), self.headers)
        t0 = time.perf_counter()
        done, steps, error, event, tokens = {}, [], "", "", []
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        try:
                            data = json.loads(line[5:])
                        except json.JSONDecodeError:
                            continue
                        if event == "done":
                            done = data
                        elif event == "step":
                            steps.append(data)
                        elif event == "token":
                            tokens.append(data.get("text", ""))
                        elif event == "error":
                            error = str(data.get("detail", data))
        except urllib.error.HTTPError as exc:
            return Run(id=item_id, error=f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}",
                       infra_error=exc.code in (401, 403, 404, 429, 500, 502, 503, 504), latency_ms=_ms(t0))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return Run(id=item_id, error=f"unreachable: {exc}", infra_error=True, latency_ms=_ms(t0))
        if error and not done:
            # an LLM / tool failure inside the agent (for example an expired key) is infrastructure, not an answer
            return Run(id=item_id, error=error, infra_error=True, latency_ms=_ms(t0), nodes=[s.get("node", "") for s in steps])
        return run_from_done(item_id, done, steps, "".join(tokens), _ms(t0))


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def run_from_done(item_id: str, done: dict, steps: list, streamed: str = "", total_ms: float = 0.0) -> Run:
    agent = done.get("agent") or {}
    understood = next((s.get("decision") or {} for s in steps if s.get("node") == "understand"), {})
    return Run(
        id=item_id, answer=done.get("answer") or streamed, answer_mode=done.get("answer_mode", ""),
        refusal_reason=done.get("refusal_reason"), grounded=bool(done.get("grounded")), route=agent.get("route") or "",
        citations=[{"doc_name": c.get("doc_name", ""), "article": str(c.get("article", ""))} for c in done.get("citations", [])
                   if c.get("kind", "document") == "document"],
        contexts=[{"doc_name": c.get("doc_name", ""), "article": str(c.get("article", "")), "text": c.get("text", "")}
                  for c in done.get("contexts", [])],
        nodes=[s.get("node", "") for s in steps], understood=understood,
        latency_ms=total_ms or float((done.get("latency_ms") or {}).get("total_ms") or 0), llm_calls=int(agent.get("llm_calls") or 0))


class RunCache:
    """Raw agent outputs, keyed by (tag, question, history, docs). Re-scoring never calls the agent again."""

    def __init__(self, directory: str | Path | None, tag: str = "local"):
        self.file = Path(directory, "runs.jsonl") if directory else None
        self.tag, self._rows = tag, {}
        if self.file and self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._rows[row["k"]] = row["run"]
                except (json.JSONDecodeError, KeyError):
                    pass

    def key(self, question: str, history: list, docs: list | None) -> str:
        return hashlib.sha256(json.dumps([self.tag, question, history, docs or []], ensure_ascii=False).encode()).hexdigest()

    def get(self, key: str, item_id: str) -> Run | None:
        row = self._rows.get(key)
        return Run(**{**row, "id": item_id}) if row else None

    def put(self, key: str, run: Run) -> None:
        if run.infra_error:      # never cache a failure caused by the environment
            return
        self._rows[key] = asdict(run)
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "run": asdict(run)}, ensure_ascii=False) + "\n")
