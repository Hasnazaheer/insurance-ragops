"""Offline worker: consumes indexing jobs from a Redis Stream. Run as many replicas as needed."""
import logging
import os
import signal
import socket
import time

import httpx
import redis as redis_lib
from prometheus_client import Counter, start_http_server
from qdrant_client import QdrantClient

from . import store
from .http import post_json_sync
from .ingest import Busy, index_document
from .obs import log, request_id_var, setup_logging
from .parsing import InvalidDocument

STREAM, GROUP, DEAD = "rag:ingest", "workers", "rag:ingest:dead"
MAX_ATTEMPTS = int(os.getenv("INGEST_MAX_ATTEMPTS", "3"))
EMBED_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MIN_PEERS = int(os.getenv("QDRANT_MIN_PEERS", "1"))
CLAIM_IDLE_MS = int(os.getenv("INGEST_CLAIM_IDLE_MS", "600000"))

DOCUMENTS = Counter("ingestion_documents_total", "Documents processed", ["status"])
CHUNKS = Counter("ingestion_chunks_total", "Chunks indexed")

logger = logging.getLogger("ingestion-worker")
running = True


def make_embedder(client: httpx.Client):
    def embed(texts: list[str]):
        result = post_json_sync(client, "embedding", f"{EMBED_URL}/embed",
                                {"texts": texts, "kind": "passage", "sparse": True}, timeout=120)
        return result["dense"], result["sparse"]
    return embed


def set_status(redis, job_id: str, **fields) -> None:
    key = f"rag:job:{job_id}"
    redis.hset(key, mapping={k: str(v) for k, v in fields.items()})
    redis.expire(key, 7 * 86400)


def handle(redis, qdrant, embed, message_id: str, job: dict) -> None:
    token = request_id_var.set(job["job_id"])
    attempt = int(job.get("attempt", 1))
    try:
        set_status(redis, job["job_id"], status="processing", attempt=attempt)
        result = index_document(job["path"], job["filename"], job["title"], qdrant, redis, embed)
        DOCUMENTS.labels(result["status"]).inc()
        if result["status"] == "indexed":
            CHUNKS.inc(result["chunks"])
        else:
            log(logger, "duplicate skipped", filename=job["filename"], doc_id=result["doc_id"])
        set_status(redis, job["job_id"], **result)
    except InvalidDocument as exc:
        DOCUMENTS.labels("invalid").inc()
        log(logger, "invalid document rejected", logging.ERROR, filename=job["filename"], error=str(exc))
        set_status(redis, job["job_id"], status="failed", error=str(exc))
        redis.xadd(DEAD, {**job, "error": str(exc)}, maxlen=1000)
    except Exception as exc:
        busy = isinstance(exc, Busy)
        if busy:
            time.sleep(2)
        if attempt < MAX_ATTEMPTS or busy:
            log(logger, "ingestion attempt failed, requeued", logging.WARNING, filename=job["filename"],
                attempt=attempt, error=type(exc).__name__)
            redis.xadd(STREAM, {**job, "attempt": attempt if busy else attempt + 1})
        else:
            DOCUMENTS.labels("failed").inc()
            logger.exception("ingestion failed permanently")
            set_status(redis, job["job_id"], status="failed", error=f"{type(exc).__name__}: {exc}")
            redis.xadd(DEAD, {**job, "error": str(exc)}, maxlen=1000)
    finally:
        redis.xack(STREAM, GROUP, message_id)
        request_id_var.reset(token)


def wait_for_dependencies(redis, qdrant, client) -> None:
    while running:
        try:
            redis.ping()
            info = client.get(f"{EMBED_URL}/info", timeout=5).raise_for_status().json()
            if MIN_PEERS > 1:  # creating the collection too early would put every replica on one node
                cluster = client.get(f"{QDRANT_URL}/cluster", timeout=5).raise_for_status().json()["result"]
                if len(cluster.get("peers", {})) < MIN_PEERS:
                    raise RuntimeError(f"qdrant cluster has fewer than {MIN_PEERS} peers")
            store.ensure_collection(qdrant, info["dim"])
            try:
                redis.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
            except redis_lib.ResponseError as exc:
                if "BUSYGROUP" not in str(exc):
                    raise
            return
        except Exception as exc:
            log(logger, "waiting for dependencies", logging.WARNING, error=f"{type(exc).__name__}: {exc}"[:200])
            time.sleep(3)


def stop(*_):
    global running
    running = False


def main() -> None:
    setup_logging("ingestion-worker")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start_http_server(int(os.getenv("METRICS_PORT", "9100")))
    redis = redis_lib.Redis.from_url(REDIS_URL, decode_responses=True, protocol=2)
    qdrant = QdrantClient(url=QDRANT_URL, timeout=60)
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    with httpx.Client() as client:
        embed = make_embedder(client)
        wait_for_dependencies(redis, qdrant, client)
        log(logger, "worker ready", consumer=consumer)
        while running:
            try:
                # Take over jobs left behind by a crashed worker, then read new ones.
                claimed = redis.xautoclaim(STREAM, GROUP, consumer, min_idle_time=CLAIM_IDLE_MS, count=1)
                messages = claimed[1]
                if not messages:
                    response = redis.xreadgroup(GROUP, consumer, {STREAM: ">"}, count=1, block=2000)
                    messages = response[0][1] if response else []
                for message_id, job in messages:
                    handle(redis, qdrant, embed, message_id, job)
            except redis_lib.RedisError as exc:
                log(logger, "queue unavailable", logging.ERROR, error=type(exc).__name__)
                time.sleep(3)
                wait_for_dependencies(redis, qdrant, client)


if __name__ == "__main__":
    main()
