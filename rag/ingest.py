"""Indexing logic: duplicate prevention, versioning and zero-downtime replacement."""
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path

from qdrant_client import models as qm

from . import store
from .chunking import chunk_pages
from .obs import STAGE_LATENCY, log
from .parsing import parse

logger = logging.getLogger("ingest")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "256"))
CHUNK_OVERLAP = float(os.getenv("CHUNK_OVERLAP", "0.2"))
BATCH = int(os.getenv("INGEST_BATCH", "8"))
REGISTRY = "rag:documents"


class Busy(Exception):
    """Another worker is indexing the same document."""


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def doc_id_for(filename: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.lower()).strip("-") or "document"


def title_for(filename: str, titles: dict) -> str:
    return titles.get(filename) or Path(filename).stem.replace("-", " ").replace("_", " ")


def load_titles(seed_dir: str | Path) -> dict:
    path = Path(seed_dir) / "titles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def find_duplicate(redis, content_hash: str) -> str | None:
    for doc_id, raw in redis.hgetall(REGISTRY).items():
        if json.loads(raw)["content_hash"] == content_hash:
            return doc_id.decode() if isinstance(doc_id, bytes) else doc_id
    return None


def index_document(path: str | Path, filename: str, title: str, qdrant, redis, embed,
                   collection: str = store.COLLECTION) -> dict:
    """Index one file. `embed(texts) -> (dense, sparse)` is injected so tests need no model server."""
    started = time.perf_counter()
    content_hash = file_hash(path)
    doc_id = doc_id_for(filename)
    locks = [f"rag:lock:doc:{doc_id}", f"rag:lock:hash:{content_hash}"]
    held = []
    try:
        for key in locks:
            if not redis.set(key, "1", nx=True, ex=900):
                raise Busy(filename)
            held.append(key)

        duplicate_of = find_duplicate(redis, content_hash)
        if duplicate_of:
            stored = qdrant.count(collection, count_filter=store.doc_filter(content_hash=content_hash)).count
            if stored:  # trust the registry only if the vectors are really there
                return {"status": "duplicate", "doc_id": duplicate_of, "chunks": stored}

        with STAGE_LATENCY.labels("parse").time():
            pages = parse(path)
        chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
        previous = redis.hget(REGISTRY, doc_id)
        version = json.loads(previous)["version"] + 1 if previous else 1
        doc = {"doc_id": doc_id, "title": title, "filename": filename,
               "content_hash": content_hash, "version": version}

        for offset in range(0, len(chunks), BATCH):
            batch = chunks[offset:offset + BATCH]
            dense, sparse = embed([store.embedding_text(c, title) for c in batch])
            points = store.make_points(doc, batch, dense, sparse)
            for i, point in enumerate(points):  # IDs and indexes are relative to the whole document
                point.id = store.point_id(doc_id, content_hash, offset + i)
                point.payload["chunk_index"] = offset + i
            with STAGE_LATENCY.labels("upsert").time():
                qdrant.upsert(collection, points=points, wait=True)

        # New vectors are searchable before old ones are removed, so queries never see a gap.
        qdrant.delete(collection, wait=True, points_selector=qm.FilterSelector(
            filter=store.doc_filter(doc_id=doc_id, exclude_hash=content_hash)))
        redis.hset(REGISTRY, doc_id, json.dumps({
            "content_hash": content_hash, "version": version, "chunks": len(chunks),
            "filename": filename, "title": title, "indexed_at": time.time(),
        }))
        redis.incr(store.GENERATION)  # invalidates cached retrieval results
        result = {"status": "indexed", "doc_id": doc_id, "version": version, "chunks": len(chunks),
                  "pages": len(pages), "seconds": round(time.perf_counter() - started, 2)}
        log(logger, "document indexed", **result)
        return result
    finally:
        for key in held:
            redis.delete(key)
