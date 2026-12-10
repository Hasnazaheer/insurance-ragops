"""Qdrant schema and query construction shared by ingestion, retrieval and experiments."""
import os
import uuid

from qdrant_client import models as qm

COLLECTION = os.getenv("COLLECTION", "insurance_policies")
SHARDS = int(os.getenv("QDRANT_SHARDS", "3"))
REPLICATION = int(os.getenv("QDRANT_REPLICATION", "2"))
WRITE_CONSISTENCY = int(os.getenv("QDRANT_WRITE_CONSISTENCY", "1"))
PREFETCH = int(os.getenv("PREFETCH_LIMIT", "20"))
GENERATION = "rag:index_generation"  # Redis counter, bumped whenever the index changes


def ensure_collection(client, dim: int, name: str = COLLECTION) -> None:
    if not client.collection_exists(name):
        try:
            client.create_collection(
                collection_name=name,
                vectors_config={"dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
                shard_number=SHARDS,
                replication_factor=REPLICATION,
                write_consistency_factor=WRITE_CONSISTENCY,
            )
        except Exception:
            if not client.collection_exists(name):  # another worker may have won the race
                raise
    info = client.get_collection(name)
    existing = info.config.params.vectors["dense"].size
    if existing != dim:
        raise RuntimeError(f"collection {name} holds {existing}-d vectors but the model produces {dim}-d; "
                           "use a new COLLECTION name or re-index")
    for field in ("doc_id", "content_hash"):
        client.create_payload_index(name, field, field_schema=qm.PayloadSchemaType.KEYWORD)


def point_id(doc_id: str, content_hash: str, index: int) -> str:
    """Deterministic ID, so re-running a failed job overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{content_hash}:{index}"))


def make_points(doc: dict, chunks: list[dict], dense: list, sparse: list) -> list[qm.PointStruct]:
    return [
        qm.PointStruct(
            id=point_id(doc["doc_id"], doc["content_hash"], i),
            vector={"dense": dense[i], "bm25": qm.SparseVector(**sparse[i])},
            payload={**doc, **chunk, "chunk_index": i},
        )
        for i, chunk in enumerate(chunks)
    ]


def doc_filter(doc_id: str | None = None, content_hash: str | None = None, exclude_hash: str | None = None):
    must, must_not = [], []
    if doc_id:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)))
    if content_hash:
        must.append(qm.FieldCondition(key="content_hash", match=qm.MatchValue(value=content_hash)))
    if exclude_hash:
        must_not.append(qm.FieldCondition(key="content_hash", match=qm.MatchValue(value=exclude_hash)))
    return qm.Filter(must=must or None, must_not=must_not or None)


def search_requests(dense: list[float], sparse: dict | None, limit: int, hybrid: bool) -> list[qm.QueryRequest]:
    """Request 0 returns the ranked candidates. Request 1 returns the best cosine score,
    which stays comparable across queries (rank-fusion scores do not) and drives abstention."""
    if hybrid and sparse and sparse["indices"]:
        ranked = qm.QueryRequest(
            prefetch=[
                qm.Prefetch(query=dense, using="dense", limit=max(PREFETCH, limit)),
                qm.Prefetch(query=qm.SparseVector(**sparse), using="bm25", limit=max(PREFETCH, limit)),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    else:
        ranked = qm.QueryRequest(query=dense, using="dense", limit=limit, with_payload=True)
    best_dense = qm.QueryRequest(query=dense, using="dense", limit=1, with_payload=False)
    return [ranked, best_dense]


def parse_results(responses) -> tuple[list[dict], float]:
    ranked, best = responses
    chunks = [{**point.payload, "score": float(point.score)} for point in ranked.points]
    return chunks, float(best.points[0].score) if best.points else 0.0


def embedding_text(chunk: dict, title: str) -> str:
    """The text that gets embedded: the chunk prefixed with its document and section."""
    header = f"{title} - {chunk['section']}" if chunk.get("section") else title
    return f"{header}\n{chunk['text']}"
