"""
A tiny fake Ollama server for tests and CI (no models, no GPU needed).

It implements the endpoints the backend uses and returns well-formed responses:
answers echo a canned sentence, judge calls (requests with a JSON schema in
`format`) get a schema-valid JSON object, embeddings are deterministic hashes.
It is for testing the PLUMBING only; its "answers" mean nothing.

Run standalone:  python tests/fake_ollama.py 11999
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODELS = ["qwen2.5:3b", "llama3.2:3b", "mistral:7b", "gemma3:4b", "nomic-embed-text:latest"]


def fake_from_schema(schema: dict[str, Any]) -> Any:
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        return {k: fake_from_schema(v) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [fake_from_schema(schema.get("items", {}))]
    if t == "integer":
        return max(int(schema.get("minimum", 4)), min(4, int(schema.get("maximum", 4))))
    if t == "number":
        return 0.8
    if t == "boolean":
        return True
    return "fake evidence"


def embed(text: str, dim: int = 32) -> list[float]:
    h = hashlib.sha256(text.encode()).digest()
    return [((h[i % len(h)] / 255.0) - 0.5) for i in range(dim)]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/version":
            self._send({"version": "0.40.21-fake"})
        elif self.path == "/api/tags":
            self._send({"models": [{"name": m, "size": 2_000_000_000, "digest": hashlib.sha256(m.encode()).hexdigest(), "details": {"family": m.split(":")[0], "parameter_size": "3B", "quantization_level": "Q4_K_M"}} for m in MODELS]})
        elif self.path == "/api/ps":
            self._send({"models": []})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        model = body.get("model", "")
        if self.path == "/api/generate":
            return self._send({"done": True})
        if self.path == "/api/embed":
            return self._send({"embeddings": [embed(t) for t in body.get("input", [])]})
        if self.path == "/api/chat":
            if model not in MODELS and f"{model}:latest" not in MODELS:
                return self._send({"error": f"model '{model}' not found"}, 404)
            time.sleep(0.02)
            if body.get("format"):
                content = json.dumps(fake_from_schema(body["format"]))
            else:
                last = body["messages"][-1]["content"]
                content = f"[{model}] Canberra is the capital of Australia. You asked: {last[:60]}"
            return self._send({
                "model": model, "message": {"role": "assistant", "content": content}, "done": True, "done_reason": "stop",
                "prompt_eval_count": 40, "eval_count": 20, "load_duration": 1_000_000, "prompt_eval_duration": 5_000_000, "eval_duration": 20_000_000,
            })
        self._send({"error": "not found"}, 404)


def serve(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 11999).serve_forever()
