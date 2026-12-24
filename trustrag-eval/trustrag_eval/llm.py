"""The judge / drafting model. Standard library only. Anthropic and OpenAI-compatible APIs, temperature 0, disk cache.

A key that expired or a provider that is down is NOT a quality failure: it raises JudgeUnavailable and the run exits with
code 3 ("evaluation infrastructure error"), so CI never turns a broken key into a green (or a red quality) result.
"""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class JudgeUnavailable(RuntimeError):
    pass


def extract_json(text: str):
    """The first JSON object or array in a model reply (models like to wrap it in prose or code fences)."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except json.JSONDecodeError:
                continue
    return None


class Judge:
    """complete(system, user) -> str, with a persistent cache so re-scoring a run costs nothing."""

    def __init__(self, provider: str = "", model: str = "", api_key: str = "", base_url: str = "",
                 cache_dir: str | Path | None = None, max_tokens: int = 700, timeout: float = 90.0):
        self.provider = (provider or os.getenv("JUDGE_PROVIDER", "anthropic")).lower()
        self.model = model or os.getenv("JUDGE_MODEL", "")
        self.api_key = api_key or os.getenv("JUDGE_API_KEY", "")
        self.base_url = (base_url or os.getenv("JUDGE_BASE_URL", "")).rstrip("/")
        self.max_tokens, self.timeout = max_tokens, timeout
        self.calls = self.cache_hits = 0
        self._cache_file = Path(cache_dir, "judge.jsonl") if cache_dir else None
        self._cache: dict[str, str] = {}
        if self._cache_file and self._cache_file.exists():
            for line in self._cache_file.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._cache[row["k"]] = row["v"]
                except (json.JSONDecodeError, KeyError):
                    pass

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    def _key(self, system: str, user: str) -> str:
        return hashlib.sha256(json.dumps([self.provider, self.model, system, user, self.max_tokens], ensure_ascii=False).encode()).hexdigest()

    def complete(self, system: str, user: str) -> str:
        k = self._key(system, user)
        if k in self._cache:
            self.cache_hits += 1
            return self._cache[k]
        if not self.configured:
            raise JudgeUnavailable("judge not configured: set JUDGE_PROVIDER, JUDGE_MODEL and JUDGE_API_KEY")
        text = self._call_with_retry(system, user)
        self.calls += 1
        self._cache[k] = text
        if self._cache_file:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": text}, ensure_ascii=False) + "\n")
        return text

    def _call_with_retry(self, system: str, user: str) -> str:
        last = None
        for attempt in range(3):
            try:
                return self._call(system, user)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                if exc.code in (400, 401, 403, 404):  # a bad / expired key or model name: retrying cannot help
                    raise JudgeUnavailable(f"judge returned {exc.code}: {body}") from exc
                last = f"HTTP {exc.code}: {body}"
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = str(exc)
            time.sleep(2 * (attempt + 1))
        raise JudgeUnavailable(f"judge unreachable after 3 tries: {last}")

    def _call(self, system: str, user: str) -> str:
        if self.provider == "anthropic":
            url = (self.base_url or "https://api.anthropic.com") + "/v1/messages"
            body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0, "system": system,
                    "messages": [{"role": "user", "content": user}]}
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        else:  # openai-compatible
            url = (self.base_url or "https://api.openai.com/v1") + "/chat/completions"
            body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": 0,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        req = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        if self.provider == "anthropic":
            return "".join(b.get("text", "") for b in data.get("content", []))
        return data["choices"][0]["message"]["content"] or ""

    def complete_json(self, system: str, user: str):
        return extract_json(self.complete(system, user))


class Embedder:
    """Dense query embeddings from the project's own embedding service (bge-m3): used by answer relevancy."""

    def __init__(self, base_url: str = "", api_key: str = ""):
        self.base_url = (base_url or os.getenv("EMBED_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("EMBED_API_KEY", "")

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        req = urllib.request.Request(self.base_url + "/embed", json.dumps({"texts": texts, "kind": "query"}).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())["dense"]
        except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as exc:
            raise JudgeUnavailable(f"embedding service unavailable: {exc}") from exc


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = sum(x * x for x in a) ** 0.5, sum(x * x for x in b) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0
