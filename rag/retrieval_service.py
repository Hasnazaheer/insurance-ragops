"""Query embedding, hybrid search, optional reranking and the first abstention gate. Stateless."""
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from . import store
from .http import UpstreamError, post_json
from .obs import STAGE_LATENCY, UPSTREAM_ERRORS, instrument, log

EMBED_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.getenv("REDIS_URL", "")
CACHE_TTL = int(os.getenv("CACHE_TTL", "600"))
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
TOP_K = int(os.getenv("TOP_K", "5"))
HYBRID = os.getenv("HYBRID", "true").lower() == "true"
RERANK = os.getenv("RERANK", "false").lower() == "true"
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "15"))
MIN_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.77"))

RETRIEVED = Histogram("rag_retrieved_chunks", "Chunks returned per query", buckets=(0, 1, 3, 5, 10, 20))
TOP_SCORE = Histogram("rag_top_dense_score", "Best cosine similarity per query",
                      buckets=(0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0))
CACHE = Counter("rag_cache_requests_total", "Retrieval cache lookups", ["result"])

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=200, max_keepalive_connections=20))
    state["qdrant"] = AsyncQdrantClient(url=QDRANT_URL, timeout=5)
    if CACHE_ENABLED and REDIS_URL:
        from redis.asyncio import Redis

        state["redis"] = Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=0.5,
                                        socket_connect_timeout=0.5, protocol=2)
    yield
    await state["http"].aclose()
    await state["qdrant"].close()


app = FastAPI(title="Retrieval service", lifespan=lifespan)
logger = instrument(app, "retrieval")


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    hybrid: bool | None = None
    rerank: bool | None = None


async def cache_key(request: RetrieveRequest, options: tuple) -> str | None:
    redis = state.get("redis")
    if not redis:
        return None
    try:
        generation = await redis.get(store.GENERATION) or "0"  # changes whenever the index changes
    except Exception:
        return None  # the cache is optional; never fail a query because of it
    raw = json.dumps([request.query.strip().lower(), *options, generation, store.COLLECTION])
    return "rag:cache:" + hashlib.sha256(raw.encode()).hexdigest()


async def search(dense, sparse, limit: int, hybrid: bool):
    last = None
    for attempt in range(2):  # bounded retry: the load balancer sends the retry to another node
        try:
            responses = await state["qdrant"].query_batch_points(
                store.COLLECTION, requests=store.search_requests(dense, sparse, limit, hybrid))
            return store.parse_results(responses)
        except Exception as exc:
            last = exc
            log(logger, "qdrant query failed", logging.WARNING, attempt=attempt + 1, error=type(exc).__name__)
    UPSTREAM_ERRORS.labels("qdrant", type(last).__name__).inc()
    raise UpstreamError("qdrant", f"query failed ({type(last).__name__})")


@app.post("/retrieve")
async def retrieve(request: RetrieveRequest):
    top_k = request.top_k or TOP_K
    hybrid = HYBRID if request.hybrid is None else request.hybrid
    rerank = RERANK if request.rerank is None else request.rerank

    key = await cache_key(request, (top_k, hybrid, rerank))
    if key:
        try:
            cached = await state["redis"].get(key)
        except Exception:
            cached = None
        CACHE.labels("hit" if cached else "miss").inc()
        if cached:
            return {**json.loads(cached), "cached": True, "timings_ms": {}}

    timings = {}
    try:
        started = time.perf_counter()
        embedded = await post_json(state["http"], "embedding", f"{EMBED_URL}/embed",
                                   {"texts": [request.query], "kind": "query", "sparse": hybrid}, timeout=10)
        timings["embedding"] = (time.perf_counter() - started) * 1000
        STAGE_LATENCY.labels("embedding").observe(timings["embedding"] / 1000)

        started = time.perf_counter()
        sparse = embedded["sparse"][0] if hybrid else None
        limit = max(RERANK_CANDIDATES, top_k) if rerank else top_k
        chunks, best_score = await search(embedded["dense"][0], sparse, limit, hybrid)
        timings["retrieval"] = (time.perf_counter() - started) * 1000
        STAGE_LATENCY.labels("retrieval").observe(timings["retrieval"] / 1000)

        if rerank and chunks:
            started = time.perf_counter()
            try:
                scored = await post_json(state["http"], "reranker", f"{EMBED_URL}/rerank", {
                    "query": request.query,
                    "documents": [store.embedding_text(c, c["title"]) for c in chunks]}, timeout=20, retries=1)
                for chunk, score in zip(chunks, scored["scores"]):
                    chunk["rerank_score"] = score
                chunks.sort(key=lambda c: c["rerank_score"], reverse=True)
            except UpstreamError as exc:
                log(logger, "rerank unavailable, keeping fused order", logging.WARNING, error=exc.detail)
            timings["rerank"] = (time.perf_counter() - started) * 1000
            STAGE_LATENCY.labels("rerank").observe(timings["rerank"] / 1000)
    except UpstreamError as exc:
        log(logger, "retrieval failed", logging.ERROR, dependency=exc.dependency, error=exc.detail)
        raise HTTPException(503, f"{exc.dependency} unavailable") from exc

    chunks = chunks[:top_k]
    result = {
        "chunks": chunks,
        "best_dense_score": round(best_score, 4),
        "sufficient": bool(chunks) and best_score >= MIN_SCORE,
        "cached": False,
    }
    RETRIEVED.observe(len(chunks))
    TOP_SCORE.observe(best_score)
    log(logger, "retrieved", doc_ids=sorted({c["doc_id"] for c in chunks}), chunks=len(chunks),
        best_score=result["best_dense_score"], sufficient=result["sufficient"], query_chars=len(request.query))
    if key:
        try:
            await state["redis"].set(key, json.dumps(result), ex=CACHE_TTL)
        except Exception:
            pass
    return {**result, "timings_ms": {k: round(v, 1) for k, v in timings.items()}}


@app.get("/ready")
async def ready():
    try:
        count = await state["qdrant"].count(store.COLLECTION)
    except Exception as exc:
        raise HTTPException(503, "collection not available") from exc
    return {"status": "ready", "points": count.count}
