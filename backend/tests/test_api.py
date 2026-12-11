"""End-to-end API tests against the fake Ollama server (no real models needed)."""

import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(app_env):
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ollama"]["status"] == "ok"


def test_models(client):
    d = client.get("/api/models").json()
    assert d["candidates"] and d["evaluator"]["name"]


def test_ask_compare_and_online_eval(client):
    models = [m["name"] for m in client.get("/api/models").json()["candidates"]]
    r = client.post("/api/ask", json={"question": "What is the capital of Australia?", "mode": "compare", "models": models, "user_id": "test-user-1"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert {x["model"] for x in results} == set(models)
    for x in results:
        assert x["status"] == "success"
        assert any(e["evaluator"] == "non_empty" for e in x["sync_evaluations"])
    iid = results[0]["interaction_id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        d = client.get(f"/api/interactions/{iid}").json()
        if any(e["mode"] == "online" for e in d["evaluations"]):
            break
        time.sleep(0.3)
    assert any(e["mode"] == "online" for e in d["evaluations"]), "online judge evals never arrived"


def test_chaos_timeout_is_reported_not_raised(client):
    model = client.get("/api/models").json()["candidates"][0]["name"]
    client.post("/api/chaos", json={"model": model, "mode": "empty"})
    try:
        r = client.post("/api/ask", json={"question": "hi", "mode": "single", "models": [model], "online_eval": False})
    finally:
        client.post("/api/chaos", json={"model": model, "mode": "none"})
    x = r.json()["results"][0]
    assert x["status"] == "error" and x["error_reason"] == "empty_response"


def test_validation_error(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_metrics_have_no_user_ids(client):
    body = client.get("/metrics").text
    assert "llm_requests_total" in body
    assert "test-user-1" not in body  # high-cardinality IDs must never become labels
