"""Fast tests with no model downloads or running services."""
import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from evaluation import metrics
from rag import chunking, ingest, llm, prompts, store
from rag.parsing import InvalidDocument, clean_text, parse


def words(text: str) -> int:
    return len(text.split())


@pytest.fixture(autouse=True)
def word_tokenizer(monkeypatch):
    monkeypatch.setattr(chunking, "count_tokens", words)
    monkeypatch.setattr(chunking.chunk_pages, "__defaults__", (words,))


def fake_embed(texts):
    return ([[1.0, float(len(t) % 7), 0.5, 0.1] for t in texts],
            [{"indices": [len(t) % 50], "values": [1.0]} for t in texts])


def make_env():
    qdrant = QdrantClient(":memory:")
    store.ensure_collection(qdrant, 4)
    return qdrant, fakeredis.FakeRedis(decode_responses=True)


def test_chunks_respect_size_overlap_and_metadata():
    pages = [(1, "SECTION 1 - LOSS\n" + "\n".join(f"line {i} alpha beta" for i in range(20))),
             (2, "EXCLUSIONS APPLY HERE\n" + "\n".join(f"item {i} gamma" for i in range(20)))]
    none = chunking.chunk_pages(pages, 40, 0.0, words)
    some = chunking.chunk_pages(pages, 40, 0.2, words)
    assert all(c["tokens"] <= 40 for c in none + some)
    assert len(some) >= len(none)
    assert none[0]["page"] == 1 and none[0]["section"] == "SECTION 1 - LOSS"
    assert none[-1]["page_end"] == 2
    joined = "\n".join(c["text"] for c in none)
    assert all(f"item {i} gamma" in joined for i in range(20))  # nothing is lost
    assert some[1]["text"].splitlines()[0] in some[0]["text"]  # overlap really repeats text


def test_long_line_is_split():
    chunks = chunking.chunk_pages([(1, "word " * 500)], 64, 0.1, words)
    assert max(c["tokens"] for c in chunks) <= 64 and len(chunks) > 5


def test_cleaning_removes_watermark_and_urdu():
    text = "Real   clause\nThis PDF document was edited with Icecream PDF Editor.\nہمیب پالیسی ےک\n----\n"
    assert clean_text(text) == "Real clause"


def test_invalid_documents_raise(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf at all")
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    for path in (bad, empty):
        with pytest.raises(InvalidDocument):
            parse(path)


def test_duplicate_and_new_version(tmp_path):
    qdrant, redis = make_env()
    doc = tmp_path / "policy.txt"
    doc.write_text("Flood damage is covered.\n" * 30)
    first = ingest.index_document(doc, "policy.txt", "Policy", qdrant, redis, fake_embed)
    assert first["status"] == "indexed" and first["version"] == 1

    again = ingest.index_document(doc, "policy.txt", "Policy", qdrant, redis, fake_embed)
    renamed = ingest.index_document(doc, "copy.txt", "Copy", qdrant, redis, fake_embed)
    assert again["status"] == renamed["status"] == "duplicate"
    assert qdrant.count(store.COLLECTION).count == first["chunks"]

    doc.write_text("Flood damage is now excluded.\n" * 10)
    second = ingest.index_document(doc, "policy.txt", "Policy", qdrant, redis, fake_embed)
    assert second["status"] == "indexed" and second["version"] == 2
    points, _ = qdrant.scroll(store.COLLECTION, limit=100)
    assert {p.payload["version"] for p in points} == {2}  # old version fully replaced
    assert qdrant.count(store.COLLECTION).count == second["chunks"]
    assert redis.get(store.GENERATION) == "2"


def test_reindexes_when_vectors_were_lost(tmp_path):
    qdrant, redis = make_env()
    doc = tmp_path / "policy.txt"
    doc.write_text("Theft is covered.\n" * 5)
    ingest.index_document(doc, "policy.txt", "Policy", qdrant, redis, fake_embed)
    qdrant.delete_collection(store.COLLECTION)
    store.ensure_collection(qdrant, 4)
    assert ingest.index_document(doc, "policy.txt", "Policy", qdrant, redis, fake_embed)["status"] == "indexed"


CHUNK = {"doc_id": "motor", "title": "Motor", "page": 1, "section": "S1", "text": "Flood is covered.", "score": 1.0}


def test_citations_and_abstention():
    cited = prompts.cited_sources("Covered [2] and [1, 2] but not [9].", [CHUNK, {**CHUNK, "page": 2}])
    assert [c["n"] for c in cited] == [2, 1]
    assert prompts.is_abstention("INSUFFICIENT_CONTEXT") and not prompts.is_abstention("Yes [1].")
    assert "[1] Motor, page 1" in prompts.build_messages("q?", [CHUNK])[1]["content"]


def test_evidence_metrics_tolerate_ocr_spacing():
    item = {"sources": [{"doc_id": "motor", "page": 1}], "evidence": ["flood, hail, wind, hurricane"]}
    chunks = [{"doc_id": "motor", "text": "unrelated"}, {"doc_id": "motor", "text": "(f) flood,hail,wind, hurricane"}]
    scores = metrics.evidence_scores(chunks, item)
    assert scores == {"context_precision": 0.5, "context_recall": 1.0, "hit": 1.0}
    assert metrics.average_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)


def run(coro):
    import asyncio

    return asyncio.run(coro)


@pytest.mark.parametrize("status,expected_calls", [(500, 3), (401, 1)])
def test_llm_retries_are_bounded(monkeypatch, status, expected_calls):
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await llm.chat(client, [{"role": "user", "content": "hi"}])

    with pytest.raises(llm.LLMError):
        run(go())
    assert len(calls) == expected_calls


def test_gateway_degrades_gracefully(monkeypatch):
    from rag import gateway
    from rag.http import UpstreamError

    async def llm_down(client, dependency, url, payload, **_):
        if dependency == "retrieval":
            return {"chunks": [CHUNK], "sufficient": True, "best_dense_score": 0.9, "cached": False}
        raise UpstreamError("generation", "HTTP 503", 503, {"reason": "timeout"})

    async def nothing_found(client, dependency, url, payload, **_):
        assert dependency == "retrieval"  # the LLM must not be called without evidence
        return {"chunks": [], "sufficient": False, "best_dense_score": 0.0, "cached": False}

    with TestClient(gateway.app) as client:
        monkeypatch.setattr(gateway, "post_json", llm_down)
        response = client.post("/query", json={"question": "Is flood covered?"})
        body = response.json()
        assert response.status_code == 503 and body["error"] == "llm_unavailable"
        assert body["sources"][0]["document_id"] == "motor" and body["request_id"]

        monkeypatch.setattr(gateway, "post_json", nothing_found)
        body = client.post("/query", json={"question": "Bitcoin price?"}).json()
        assert body["abstained"] and body["sources"] == []
        assert client.post("/query", json={"question": ""}).status_code == 422


def test_dataset_meets_minimums():
    from collections import Counter
    from pathlib import Path

    rows = [json.loads(line) for line in
            (Path(__file__).parents[1] / "evaluation" / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    count = Counter(r["category"] for r in rows)
    minimum = {"simple": 15, "complex": 10, "cross": 10, "exclusion": 5, "unanswerable": 5, "irrelevant": 5}
    assert len(rows) >= 50 and all(count[k] >= v for k, v in minimum.items())
    assert all(r["evidence"] and len(r["evidence"]) == len(r["sources"]) for r in rows if r["answerable"])
