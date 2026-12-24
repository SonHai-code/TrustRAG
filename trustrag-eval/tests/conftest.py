import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from trustrag_eval.client import Run


class FakeJudge:
    """Scripted judge: complete_json returns the next queued object (or a callable of (system, user))."""

    def __init__(self, replies=()):
        self.replies, self.calls, self.model = list(replies), [], "fake-judge"
        self.configured = True

    def complete_json(self, system, user):
        self.calls.append((system, user))
        r = self.replies.pop(0) if self.replies else None
        return r(system, user) if callable(r) else r


class FakeEmbedder:
    configured = True

    def embed(self, texts):
        # one axis per distinct first word: identical first word = cosine 1, different = 0
        words = sorted({t.split()[0] for t in texts})
        return [[1.0 if t.split()[0] == w else 0.0 for w in words] for t in texts]


def make_run(**kw) -> Run:
    base = dict(id="x", answer="Mức lương vùng I là 5.700.000 đồng [1].", answer_mode="documents", route="search", grounded=True,
                citations=[{"doc_name": "399_2026_ND-CP_731671", "article": "3"}],
                contexts=[{"doc_name": "399_2026_ND-CP_731671", "article": "3", "text": "Vùng I | 5.700.000"}], nodes=["plan", "retrieve"])
    base.update(kw)
    return Run(**base)


def sse(events) -> bytes:
    return b"".join(f"event: {n}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n".encode() for n, d in events)


@pytest.fixture
def fake_agent():
    """A tiny HTTP server that behaves like the agent's /chat/stream. handler(question) -> list of SSE events or an int status."""
    holder = {"handler": lambda q: 500, "seen": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            holder["seen"].append(body)
            out = holder["handler"](body["question"])
            if isinstance(out, int):
                self.send_response(out)
                self.end_headers()
                self.wfile.write(b'{"detail":"nope"}')
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse(out))

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    holder["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield holder
    srv.shutdown()
