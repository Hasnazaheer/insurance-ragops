"""Thin wrapper around the open-source ONNX models (FastEmbed).

Used by the embedding service online and by the offline experiment scripts, so both
paths preprocess and embed text identically.
"""
import os
import threading

DENSE_MODEL = os.getenv("EMBED_MODEL", "jinaai/jina-embeddings-v2-small-en")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")


def _kwargs() -> dict:
    kwargs = {}
    if os.getenv("MODEL_CACHE"):
        kwargs["cache_dir"] = os.environ["MODEL_CACHE"]
    if os.getenv("MODEL_THREADS"):
        kwargs["threads"] = int(os.environ["MODEL_THREADS"])
    return kwargs


class Models:
    def __init__(self, dense_model: str = DENSE_MODEL):
        from fastembed import SparseTextEmbedding, TextEmbedding

        self.dense_name = dense_model
        self.dense = TextEmbedding(dense_model, **_kwargs())
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, **_kwargs())
        self._reranker = None
        self._reranker_lock = threading.Lock()
        self.dim = len(self.embed_dense(["dimension probe"], "query")[0])

    def embed_dense(self, texts: list[str], kind: str) -> list[list[float]]:
        # query_embed / passage_embed add the model-specific prefixes where a model needs them.
        fn = self.dense.query_embed if kind == "query" else self.dense.passage_embed
        return [vector.tolist() for vector in fn(texts)]

    def embed_sparse(self, texts: list[str], kind: str) -> list[dict]:
        fn = self.sparse.query_embed if kind == "query" else self.sparse.passage_embed
        return [{"indices": s.indices.tolist(), "values": s.values.tolist()} for s in fn(texts)]

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        with self._reranker_lock:
            if self._reranker is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder(RERANK_MODEL, **_kwargs())
        return [float(score) for score in self._reranker.rerank(query, documents)]
