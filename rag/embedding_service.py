"""Model server: dense + sparse embeddings and cross-encoder reranking. Stateless."""
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge
from pydantic import BaseModel, Field

from .models import Models
from .obs import STAGE_LATENCY, instrument, log

SERVICE = os.getenv("SERVICE_NAME", "embedding")
MAX_PENDING = int(os.getenv("EMBED_MAX_PENDING", "64"))

TEXTS = Counter("embedding_texts_total", "Texts embedded", ["kind"])
PENDING = Gauge("embedding_pending_requests", "Requests queued or running in the model server")

state: dict = {}
# One inference at a time per replica: ONNX already uses several threads, so scale with replicas.
inference_lock = threading.Semaphore(int(os.getenv("EMBED_CONCURRENCY", "1")))
pending_lock = threading.Lock()
pending = 0


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["models"] = Models()
    log(logger, "models loaded", model=state["models"].dense_name, dim=state["models"].dim)
    yield


app = FastAPI(title="Embedding service", lifespan=lifespan)
logger = instrument(app, SERVICE)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    kind: str = Field(default="query", pattern="^(query|passage)$")
    sparse: bool = True


class RerankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    documents: list[str] = Field(min_length=1, max_length=100)


def run_bounded(fn):
    """Controlled backpressure: refuse early instead of letting the queue grow without limit."""
    global pending
    with pending_lock:
        if pending >= MAX_PENDING:
            raise HTTPException(503, "embedding queue full", headers={"Retry-After": "1"})
        pending += 1
        PENDING.set(pending)
    try:
        with inference_lock:
            return fn()
    finally:
        with pending_lock:
            pending -= 1
            PENDING.set(pending)


@app.post("/embed")
def embed(request: EmbedRequest):
    models: Models = state["models"]

    def work():
        with STAGE_LATENCY.labels(f"embed_{request.kind}").time():
            result = {"dense": models.embed_dense(request.texts, request.kind), "model": models.dense_name}
            if request.sparse:
                result["sparse"] = models.embed_sparse(request.texts, request.kind)
            return result

    result = run_bounded(work)
    TEXTS.labels(request.kind).inc(len(request.texts))
    return result


@app.post("/rerank")
def rerank(request: RerankRequest):
    def work():
        with STAGE_LATENCY.labels("rerank_model").time():
            return {"scores": state["models"].rerank(request.query, request.documents)}

    return run_bounded(work)


@app.get("/info")
def info():
    return {"model": state["models"].dense_name, "dim": state["models"].dim}
