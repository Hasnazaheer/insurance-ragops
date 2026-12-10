"""Upload API for the offline pipeline. It only validates and enqueues; workers do the indexing."""
import asyncio
import hashlib
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import redis as redis_lib
from fastapi import FastAPI, File, HTTPException, UploadFile
from prometheus_client import Gauge
from qdrant_client import QdrantClient

from . import store
from .ingest import REGISTRY, find_duplicate, load_titles, title_for
from .ingestion_worker import DEAD, GROUP, STREAM, set_status
from .obs import instrument, log
from .parsing import SUPPORTED

SEED_DIR = Path(os.getenv("SEED_DIR", "data/documents"))
INBOX = Path(os.getenv("INBOX_DIR", "data/inbox"))
STORAGE_ROOT = os.getenv("QDRANT_STORAGE_ROOT", "")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024

VECTORS = Gauge("qdrant_collection_points", "Points stored in the collection")
STORAGE = Gauge("qdrant_storage_bytes", "Bytes on disk per Qdrant node", ["node"])
QUEUE = Gauge("ingestion_queue_depth", "Jobs not yet acknowledged")
DEAD_LETTERS = Gauge("ingestion_dead_letters", "Jobs that failed permanently")

redis = redis_lib.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True, protocol=2)
qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=10)


def enqueue(path: Path, filename: str) -> str:
    job_id = uuid.uuid4().hex
    set_status(redis, job_id, status="queued", filename=filename)
    redis.xadd(STREAM, {"job_id": job_id, "path": str(path.resolve()), "filename": filename,
                        "title": title_for(filename, load_titles(SEED_DIR)), "attempt": 1})
    return job_id


def directory_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def collect_stats() -> None:
    try:
        VECTORS.set(qdrant.count(store.COLLECTION).count)
    except Exception:
        pass
    try:
        pending = 0
        for group in redis.xinfo_groups(STREAM):
            if group["name"] == GROUP:
                pending = group["pending"] + (group.get("lag") or 0)
        QUEUE.set(pending)
        DEAD_LETTERS.set(redis.xlen(DEAD))
    except redis_lib.RedisError:
        pass
    if STORAGE_ROOT and os.path.isdir(STORAGE_ROOT):
        for node in os.scandir(STORAGE_ROOT):
            if node.is_dir():
                STORAGE.labels(node.name).set(directory_size(Path(node.path)))


async def background() -> None:
    """Queue the bundled dataset once (duplicates are skipped by the workers), then publish stats."""
    seeded = False
    while True:
        try:
            if not seeded:
                for path in sorted(SEED_DIR.glob("*")):
                    if path.suffix.lower() in SUPPORTED and path.name != "titles.json":
                        enqueue(path, path.name)
                seeded = True
                log(logger, "seed documents queued")
        except redis_lib.RedisError:
            log(logger, "queue not ready, seeding later", logging.WARNING)
        await asyncio.to_thread(collect_stats)
        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(_: FastAPI):
    INBOX.mkdir(parents=True, exist_ok=True)
    task = asyncio.create_task(background())
    yield
    task.cancel()


app = FastAPI(title="Ingestion API", lifespan=lifespan)
logger = instrument(app, "ingestion-api")


@app.post("/documents", status_code=202)
def upload(file: UploadFile = File(...)):
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename or "").name).lstrip(".")
    if Path(filename).suffix.lower() not in SUPPORTED:
        raise HTTPException(415, f"supported types: {sorted(SUPPORTED)}")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file too large")
    if not data:
        raise HTTPException(400, "file is empty")
    content_hash = hashlib.sha256(data).hexdigest()
    try:
        duplicate = find_duplicate(redis, content_hash)
        if duplicate:
            log(logger, "duplicate upload rejected", filename=filename, doc_id=duplicate)
            return {"status": "duplicate", "doc_id": duplicate}
        target = INBOX / content_hash[:12] / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {"status": "queued", "job_id": enqueue(target, filename)}
    except redis_lib.RedisError as exc:
        raise HTTPException(503, "ingestion queue unavailable") from exc


@app.get("/jobs/{job_id}")
def job(job_id: str):
    status = redis.hgetall(f"rag:job:{job_id}")
    if not status:
        raise HTTPException(404, "unknown job")
    return status


@app.get("/documents")
def documents():
    return {doc_id: json.loads(raw) for doc_id, raw in redis.hgetall(REGISTRY).items()}
