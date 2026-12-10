"""Parameter experiments: chunk size, overlap, top-k, reranking, hybrid search, embedding model.

    python -m evaluation.experiments                 # retrieval metrics only, no API key needed
    python -m evaluation.experiments --llm           # also generate answers and run the judge metrics
    python -m evaluation.experiments --gate 0.85     # CI: fail if baseline evidence recall drops below 0.85

Each configuration is indexed into an in-memory Qdrant with the same parsing, chunking,
embedding and query code that the services use.
"""
import argparse
import asyncio
import csv
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from qdrant_client import QdrantClient

from evaluation import metrics
from evaluation.judge import Judge, mean, score_answer
from evaluation.run_eval import JUDGE_METRICS, load_dataset
from rag import prompts, store
from rag.chunking import chunk_pages
from rag.ingest import doc_id_for, load_titles
from rag.models import DENSE_MODEL, Models
from rag.parsing import parse

HERE = Path(__file__).parent
os.environ.setdefault("OCR_CACHE_DIR", str(HERE / "results" / "ocr_cache"))
DOCS = HERE.parent / "data" / "documents"
BASE = {"chunk_size": 256, "overlap": 0.1, "top_k": 5, "hybrid": True, "rerank": False, "model": DENSE_MODEL}


def configurations() -> list[tuple[str, dict]]:
    """One factor at a time around the baseline."""
    changes = [
        ("baseline", {}),
        ("chunk-512", {"chunk_size": 512}),
        ("chunk-1024", {"chunk_size": 1024}),
        ("overlap-0", {"overlap": 0.0}),
        ("overlap-20", {"overlap": 0.2}),  # the deployed configuration
        ("topk-3", {"top_k": 3}),
        ("topk-10", {"top_k": 10}),
        ("rerank", {"rerank": True}),
        ("dense-only", {"hybrid": False}),
        ("bge-small", {"model": "BAAI/bge-small-en-v1.5"}),
    ]
    return [(name, {**BASE, **change}) for name, change in changes]


def parsed_corpus() -> list[tuple[str, str, list]]:
    titles = load_titles(DOCS)
    corpus = []
    for path in sorted(DOCS.glob("*.pdf")):
        corpus.append((doc_id_for(path.name), titles.get(path.name, path.stem), parse(path)))
    return corpus


def build_index(corpus, models: Models, size: int, overlap: float):
    client = QdrantClient(":memory:")
    name = "experiment"
    client.create_collection(name, vectors_config={"dense": store.qm.VectorParams(
        size=models.dim, distance=store.qm.Distance.COSINE)},
        sparse_vectors_config={"bm25": store.qm.SparseVectorParams(modifier=store.qm.Modifier.IDF)})
    started, total = time.perf_counter(), 0
    for doc_id, title, pages in corpus:
        chunks = chunk_pages(pages, size, overlap)
        texts = [store.embedding_text(c, title) for c in chunks]
        dense, sparse = [], []
        for i in range(0, len(texts), 8):
            dense += models.embed_dense(texts[i:i + 8], "passage")
            sparse += models.embed_sparse(texts[i:i + 8], "passage")
        doc = {"doc_id": doc_id, "title": title, "content_hash": doc_id, "version": 1}
        client.upsert(name, points=store.make_points(doc, chunks, dense, sparse))
        total += len(chunks)
    return client, name, total, time.perf_counter() - started


def retrieve(client, name, models: Models, question: str, cfg: dict):
    started = time.perf_counter()
    dense = models.embed_dense([question], "query")[0]
    sparse = models.embed_sparse([question], "query")[0] if cfg["hybrid"] else None
    limit = max(15, cfg["top_k"]) if cfg["rerank"] else cfg["top_k"]
    chunks, best = store.parse_results(client.query_batch_points(
        name, requests=store.search_requests(dense, sparse, limit, cfg["hybrid"])))
    if cfg["rerank"]:
        scores = models.rerank(question, [store.embedding_text(c, c["title"]) for c in chunks])
        chunks = [c for _, c in sorted(zip(scores, chunks), key=lambda pair: -pair[0])]
    return chunks[:cfg["top_k"]], best, (time.perf_counter() - started) * 1000


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", action="store_true", help="generate answers and judge them (needs LLM_API_KEY)")
    parser.add_argument("--only", nargs="*", help="configuration names to run")
    parser.add_argument("--rpm", type=float, default=25)
    parser.add_argument("--gate", type=float, help="minimum baseline evidence context recall")
    parser.add_argument("--gate-faithfulness", type=float, help="with --llm: minimum baseline faithfulness")
    args = parser.parse_args()

    items = [i for i in load_dataset() if i["answerable"]]
    others = [i for i in load_dataset() if not i["answerable"]]
    corpus = parsed_corpus()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    model_cache: dict[str, Models] = {}
    index_cache: dict = {}
    results, scores_for_threshold = [], []
    client_http = httpx.AsyncClient()
    judge = Judge(client_http, args.rpm) if args.llm else None

    for name, cfg in configurations():
        if args.only and name not in args.only:
            continue
        models = model_cache.setdefault(cfg["model"], Models(cfg["model"]))
        key = (cfg["model"], cfg["chunk_size"], cfg["overlap"])
        if key not in index_cache:
            index_cache[key] = build_index(corpus, models, cfg["chunk_size"], cfg["overlap"])
        client, collection, n_chunks, index_seconds = index_cache[key]
        retrieve(client, collection, models, "warm up", cfg)  # load lazy models before timing

        per_question = []
        for item in items:
            chunks, best, ms = retrieve(client, collection, models, item["question"], cfg)
            row = {**metrics.evidence_scores(chunks, item), "ms": ms, "category": item["category"],
                   "context_chars": sum(len(c["text"]) for c in chunks)}
            if name == "baseline":
                scores_for_threshold.append((item["category"], best))
            if judge:
                # same model and prompt as the generation service, with the evaluator's rate limiting
                reply = await judge.call(prompts.build_messages(item["question"], chunks))
                row["e2e_ms"] = ms + reply["seconds"] * 1000
                row["cost_usd"] = reply["cost_usd"]
                if prompts.is_abstention(reply["text"]):
                    row.update(answer_relevancy=0.0, answer_correctness=0.0)
                else:
                    judged = await score_answer(judge, lambda t: models.embed_dense(t, "passage"),
                                                item, reply["text"], chunks)
                    row.update({f"llm_{k}": v for k, v in judged.items()
                                if k in ("context_precision", "context_recall")})
                    row.update({k: v for k, v in judged.items() if not k.startswith("context_")})
            per_question.append(row)
        if name == "baseline":
            for item in others:
                _, best, _ = retrieve(client, collection, models, item["question"], cfg)
                scores_for_threshold.append((item["category"], best))

        result = {
            "config": name, **cfg, "chunks": n_chunks, "index_seconds": round(index_seconds, 1),
            "evidence_context_precision": mean(r["context_precision"] for r in per_question),
            "evidence_context_recall": mean(r["context_recall"] for r in per_question),
            "hit_rate": mean(r["hit"] for r in per_question),
            "retrieval_ms_avg": round(statistics.mean(r["ms"] for r in per_question), 1),
            "context_chars_avg": round(statistics.mean(r["context_chars"] for r in per_question)),
        }
        if judge:
            for metric in JUDGE_METRICS:
                source = f"llm_{metric}" if metric.startswith("context_") else metric
                result[metric] = mean(r.get(source) for r in per_question)
            result["e2e_ms_avg"] = round(statistics.mean(r["e2e_ms"] for r in per_question), 1)
            result["cost_usd_per_query"] = round(statistics.mean(r["cost_usd"] for r in per_question), 7)
        results.append(result)
        print(json.dumps(result))

    await client_http.aclose()
    suffix = "llm" if args.llm else "retrieval"
    if not args.only and results:
        with open(out / f"experiments_{suffix}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        columns = ["config", "chunks", "evidence_context_precision", "evidence_context_recall", "hit_rate",
                   "retrieval_ms_avg", "context_chars_avg"]
        if judge:
            columns += [*JUDGE_METRICS, "e2e_ms_avg", "cost_usd_per_query"]
        table = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        table += ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in results]
        (out / f"experiments_{suffix}.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    if scores_for_threshold:
        by_category: dict[str, list] = {}
        for category, score in scores_for_threshold:
            group = category if category in ("unanswerable", "irrelevant") else "answerable"
            by_category.setdefault(group, []).append(score)
        calibration = {g: {"min": round(min(v), 3), "mean": round(statistics.mean(v), 3), "max": round(max(v), 3),
                           "scores": [round(s, 3) for s in sorted(v)]} for g, v in by_category.items()}
        (out / "abstention_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        print(json.dumps({g: {k: c[k] for k in ("min", "mean", "max")} for g, c in calibration.items()}))
    if args.gate is not None and results[0]["evidence_context_recall"] < args.gate:
        raise SystemExit(f"retrieval regression: recall {results[0]['evidence_context_recall']} < {args.gate}")
    if args.gate_faithfulness is not None and (results[0].get("faithfulness") or 0) < args.gate_faithfulness:
        raise SystemExit(f"quality regression: faithfulness {results[0].get('faithfulness')}")


if __name__ == "__main__":
    asyncio.run(main())
