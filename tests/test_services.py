import importlib.util
import json
import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def load_service(name: str):
    """Import services/<name>/app.py under a unique module name."""
    spec = importlib.util.spec_from_file_location(f"svc_{name}", ROOT / "services" / name / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generation():
    return load_service("generation")


@pytest.fixture(scope="module")
def embedding():
    return load_service("embedding")


@pytest.fixture(scope="module")
def gateway():
    return load_service("gateway")


def test_prompt_numbers_contexts_with_pages_and_sections(generation):
    ctx = [generation.Context(n=1, text="Flood is covered.", doc_name="Motor", page_start=3, page_end=3, section="SECTION I")]
    prompt = generation.build_user_prompt("Is flood covered?", ctx)
    assert "[1] (Motor, p.3, section: SECTION I)" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_citations_only_reference_existing_passages(generation):
    assert generation.parse_citations("Yes [1][3], see [7].", available=3) == [1, 3]


def test_mock_llm_answers_and_abstains(generation):
    client = TestClient(generation.app)
    answered = client.post("/generate", json={"question": "q", "contexts": [{"n": 1, "text": "Theft is covered. More."}]}).json()
    assert not answered["abstained"] and answered["cited"] == [1]
    empty = client.post("/generate", json={"question": "q", "contexts": []}).json()
    assert empty["abstained"] and empty["cited"] == []


def test_hash_embeddings_are_normalised_and_deterministic(embedding):
    client = TestClient(embedding.app)
    a = client.post("/embed", json={"texts": ["motor flood cover"], "kind": "query"}).json()
    b = client.post("/embed", json={"texts": ["motor flood cover"], "kind": "passage"}).json()
    assert a["dim"] == 384 and a["vectors"] == b["vectors"]
    assert abs(sum(v * v for v in a["vectors"][0]) - 1.0) < 1e-6
    assert client.post("/embed", json={"texts": []}).status_code == 422


def test_gateway_abstains_on_low_similarity_without_calling_llm(gateway, monkeypatch):
    calls = []

    async def fake_post(client, service, url, payload, attempts=3, timeout_s=None):
        calls.append(service)
        if service == "retrieval":
            return {"chunks": [{"id": "x", "text": "irrelevant", "score": 0.21, "doc_name": "Motor"}], "timings_ms": {}}
        raise AssertionError("generation must not be called")

    monkeypatch.setattr(gateway, "post_json", fake_post)
    body = TestClient(gateway.app).post("/query", json={"question": "What is the price of Bitcoin today?", "use_cache": False}).json()
    assert body["abstained"] and body["abstain_reason"] == "low_similarity"
    assert calls == ["retrieval"]


def test_gateway_returns_graceful_503_when_generation_fails(gateway, monkeypatch):
    from ragcommon.http import UpstreamError

    async def fake_post(client, service, url, payload, attempts=3, timeout_s=None):
        if service == "retrieval":
            return {"chunks": [{"id": "x", "text": "Flood damage is covered.", "score": 0.9, "doc_name": "Motor"}], "timings_ms": {}}
        raise UpstreamError("generation", "LLM API unavailable after 3 attempts")

    monkeypatch.setattr(gateway, "post_json", fake_post)
    response = TestClient(gateway.app).post("/query", json={"question": "Is flood covered?", "use_cache": False})
    assert response.status_code == 503
    assert response.json()["error"] == "generation_unavailable"
    assert response.json()["retrieved_sources"][0]["chunk_id"] == "x"


def test_gateway_answer_has_only_cited_sources(gateway, monkeypatch):
    async def fake_post(client, service, url, payload, attempts=3, timeout_s=None):
        if service == "retrieval":
            return {
                "chunks": [
                    {"id": "a", "text": "Flood is covered.", "score": 0.82, "doc_name": "Motor", "page_start": 2, "page_end": 2},
                    {"id": "b", "text": "War is excluded.", "score": 0.7, "doc_name": "Motor", "page_start": 5, "page_end": 5},
                ],
                "timings_ms": {"embedding_ms": 5},
            }
        return {"answer": "Yes, flood is covered [1].", "abstained": False, "cited": [1], "model": "mock",
                "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.0, "llm_ms": 5.0, "attempts": 1}

    monkeypatch.setattr(gateway, "post_json", fake_post)
    body = TestClient(gateway.app).post("/query", json={"question": "Is flood covered?", "use_cache": False}).json()
    assert not body["abstained"]
    assert [c["chunk_id"] for c in body["citations"]] == ["a"]
    assert body["timings_ms"]["total_ms"] >= 0


def test_logs_are_json_and_redact_secrets(capsys):
    from ragcommon.logging_setup import setup_logging

    log = setup_logging("test")
    log.info("calling llm", extra={"api_key": "gsk_secret", "input_tokens": 12})
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["service"] == "test" and line["api_key"] == "***redacted***" and line["input_tokens"] == 12
    logging.getLogger().handlers.clear()
