"""Public API: orchestrates retrieval and generation, applies backpressure, reports statistics."""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field

from . import prompts
from .http import UpstreamError, post_json
from .obs import LATENCY_BUCKETS, instrument, log, request_id_var

RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://localhost:8002")
GENERATION_URL = os.getenv("GENERATION_URL", "http://localhost:8003")
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "50"))
QUEUE_WAIT = float(os.getenv("QUEUE_WAIT_SECONDS", "2"))

QUERIES = Counter("rag_queries_total", "Queries by outcome", ["outcome"])
E2E = Histogram("rag_e2e_duration_seconds", "End-to-end query latency", buckets=LATENCY_BUCKETS)
INFLIGHT = Gauge("rag_inflight_queries", "Queries being processed")

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=400, max_keepalive_connections=40))
    state["slots"] = asyncio.Semaphore(MAX_INFLIGHT)
    yield
    await state["http"].aclose()


app = FastAPI(title="Insurance Policy Q&A API", version="1.0", lifespan=lifespan)
logger = instrument(app, "api")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    hybrid: bool | None = None
    rerank: bool | None = None
    include_contexts: bool = Field(default=False, description="return retrieved chunk text (used by evaluation)")


def error(status: int, code: str, message: str, **extra) -> JSONResponse:
    QUERIES.labels("rejected" if code == "overloaded" else "error").inc()
    headers = {"Retry-After": "2"} if status in (429, 503) else None
    return JSONResponse({"error": code, "message": message, "request_id": request_id_var.get(), **extra},
                        status_code=status, headers=headers)


async def answer(query: Query):
    started = time.perf_counter()
    options = query.model_dump(include={"top_k", "hybrid", "rerank"}, exclude_none=True)
    try:
        found = await post_json(state["http"], "retrieval", f"{RETRIEVAL_URL}/retrieve",
                                {"query": query.question, **options}, timeout=30, retries=1)
    except UpstreamError as exc:
        log(logger, "query failed", logging.ERROR, stage="retrieval", error=exc.detail)
        return error(503, "retrieval_unavailable", "Search is temporarily unavailable. Please retry.")
    chunks = found["chunks"]
    timings = dict(found.get("timings_ms", {}))
    sources = [prompts.source_ref(n, c) for n, c in enumerate(chunks, start=1)]

    if not found["sufficient"]:
        result = {"answer": prompts.ABSTAIN_MESSAGE, "abstained": True, "citations": [], "usage": None}
    else:
        stage = time.perf_counter()
        try:
            result = await post_json(state["http"], "generation", f"{GENERATION_URL}/generate",
                                     {"question": query.question, "chunks": chunks}, timeout=100, retries=0)
        except UpstreamError as exc:
            reason = exc.body.get("reason", exc.detail)
            log(logger, "query failed", logging.ERROR, stage="generation", error=reason)
            status = 429 if exc.status == 429 else 503
            return error(status, "llm_unavailable",
                         "The answer service is unavailable. The relevant policy passages are listed in sources.",
                         reason=reason, sources=sources)
        timings["llm"] = round((time.perf_counter() - stage) * 1000, 1)

    total = time.perf_counter() - started
    E2E.observe(total)
    QUERIES.labels("abstained" if result["abstained"] else "answered").inc()
    timings["total"] = round(total * 1000, 1)
    log(logger, "query answered", abstained=result["abstained"], duration_ms=timings["total"],
        doc_ids=sorted({c["doc_id"] for c in chunks}), cached=found["cached"])
    response = {
        "request_id": request_id_var.get(),
        "answer": result["answer"],
        "abstained": result["abstained"],
        "citations": result["citations"],
        "sources": [] if result["abstained"] else sources,
        "retrieval": {"chunks": len(chunks), "best_score": found["best_dense_score"], "cached": found["cached"]},
        "usage": result["usage"],
        "timings_ms": timings,
    }
    if query.include_contexts:
        response["contexts"] = chunks
    return response


@app.post("/query", summary="Ask a question about the indexed policies")
async def query_endpoint(query: Query):
    try:
        await asyncio.wait_for(state["slots"].acquire(), timeout=QUEUE_WAIT)
    except asyncio.TimeoutError:
        return error(429, "overloaded", "Too many concurrent queries. Please retry shortly.")
    INFLIGHT.inc()
    try:
        return await answer(query)
    finally:
        INFLIGHT.dec()
        state["slots"].release()


PAGE = """<!doctype html><meta charset="utf-8"><title>Policy Q&amp;A</title>
<style>body{font:16px system-ui;max-width:760px;margin:40px auto;padding:0 16px}textarea{width:100%;height:80px}
pre{white-space:pre-wrap;background:#f4f4f4;padding:12px;border-radius:6px}</style>
<h2>Insurance policy questions</h2><textarea id="q">What risks are covered under the motor insurance policy?</textarea>
<p><button id="go">Ask</button> <a href="/docs">API docs</a></p><pre id="out"></pre>
<script>
document.getElementById('go').onclick=async()=>{const out=document.getElementById('out');out.textContent='...';
try{const r=await fetch('/query',{method:'POST',headers:{'content-type':'application/json'},
body:JSON.stringify({question:document.getElementById('q').value})});const d=await r.json();
const src=(d.citations&&d.citations.length?d.citations:d.sources||[]).map(s=>`[${s.n}] ${s.title}, page ${s.page}`).join('\\n');
out.textContent=(d.answer||d.message||JSON.stringify(d))+(src?'\\n\\nSources:\\n'+src:'')}
catch(e){out.textContent=String(e)}};
</script>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return PAGE
