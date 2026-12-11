"""Shared test fixtures.

The API tests start the FAKE Ollama server from fake_ollama.py on a free port, so the
whole backend runs end to end with no real model, no GPU and no Langfuse.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def fake_ollama_url() -> str:
    import fake_ollama

    port = _free_port()
    server = fake_ollama.serve(port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


@pytest.fixture(scope="session")
def app_env(fake_ollama_url: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    data = tmp_path_factory.mktemp("data")
    os.environ.update(
        {
            "OLLAMA_BASE_URL": fake_ollama_url,
            "DATA_DIR": str(data),
            # Empty keys = Langfuse disabled, whatever a local .env says.
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
            "ONLINE_EVAL_ENABLED": "true",
            "ONLINE_EVAL_SAMPLE_RATE": "1.0",
            "RATE_LIMIT_PER_MINUTE": "1000",
        }
    )
    from app.config import get_settings

    get_settings.cache_clear()
