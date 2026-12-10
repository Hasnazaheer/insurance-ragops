"""End-to-end evaluation of the deployed system through its public API.

    python -m evaluation.run_eval --api http://localhost:8080 --workers 4
    python -m evaluation.run_eval --api http://localhost:8080 --no-judge   # skip LLM-as-judge metrics

Latency comes from the service's own instrumentation (timings_ms in each response).
"""
import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from evaluation import metrics
from evaluation.judge import Judge, mean, score_answer
from rag.models import Models

HERE = Path(__file__).parent
JUDGE_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def load_dataset(limit: int | None = None) -> list[dict]:
    items = [json.loads(line) for line in (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return items[:limit] if limit else items


async def ask(client: httpx.AsyncClient, api: str, item: dict, options: dict) -> dict:
    payload = {"question": item["question"], "include_contexts": True, **options}
    for attempt in range(4):
        started = time.perf_counter()
        try:
            response = await client.post(f"{api}/query", json=payload, timeout=150)
        except httpx.HTTPError as exc:
            error = type(exc).__name__
        else:
            if response.status_code == 200:
                return {**response.json(), "client_ms": (time.perf_counter() - started) * 1000}
            error = f"HTTP {response.status_code} {response.json().get('reason', '')}"
            if response.status_code not in (429, 503):
                break
        await asyncio.sleep(15 * (attempt + 1))  # usually the LLM provider's per-minute limit
    return {"error": error}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--workers", type=int, default=2, help="parallel evaluation workers")
    parser.add_argument("--rpm", type=float, default=25, help="max judge requests per minute (0 = unlimited)")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--rerank", action="store_true", default=None)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", default="e2e")
    parser.add_argument("--min-faithfulness", type=float, help="exit non-zero below this (quality gate)")
    args = parser.parse_args()
    options = {k: v for k, v in {"top_k": args.top_k, "rerank": args.rerank}.items() if v is not None}

    items = load_dataset(args.limit)
    embedder = None if args.no_judge else Models()
    gate = asyncio.Semaphore(args.workers)

    async with httpx.AsyncClient() as client:
        judge = None if args.no_judge else Judge(client, args.rpm)

        async def evaluate(item: dict) -> dict:
            async with gate:
                reply = await ask(client, args.api, item, options)
                row = {"id": item["id"], "category": item["category"], "question": item["question"]}
                if "error" in reply:
                    print(f"{item['id']} FAILED {reply['error']}")
                    return {**row, "error": reply["error"]}
                row.update(answer=reply["answer"], abstained=reply["abstained"],
                           latency_ms=reply["timings_ms"]["total"],
                           cost_usd=(reply.get("usage") or {}).get("cost_usd", 0))
                if item["answerable"]:
                    evidence = metrics.evidence_scores(reply["contexts"], item)
                    row.update({f"evidence_{k}": v for k, v in evidence.items()})
                    if judge:
                        if reply["abstained"]:  # a wrong refusal earns nothing on the answer metrics
                            row.update(answer_relevancy=0.0, answer_correctness=0.0)
                        else:
                            row.update(await score_answer(
                                judge, lambda t: embedder.embed_dense(t, "passage"),
                                item, reply["answer"], reply["contexts"]))
                print(f"{item['id']} {item['category']:<12} abstained={reply['abstained']} "
                      f"{reply['timings_ms']['total']:.0f}ms")
                return row

        rows = await asyncio.gather(*(evaluate(i) for i in items))

    ok = [r for r in rows if "error" not in r]
    answerable = [r for r in ok if r["category"] not in ("unanswerable", "irrelevant")]
    latencies = sorted(r["latency_ms"] for r in ok)
    summary = {
        "questions": len(rows), "failed": len(rows) - len(ok),
        **{m: mean(r.get(m) for r in answerable) for m in JUDGE_METRICS},
        "evidence_context_precision": mean(r.get("evidence_context_precision") for r in answerable),
        "evidence_context_recall": mean(r.get("evidence_context_recall") for r in answerable),
        "false_abstention_rate": mean(float(r["abstained"]) for r in answerable),
        "abstention_accuracy": {
            c: mean(float(r["abstained"]) for r in ok if r["category"] == c)
            for c in ("unanswerable", "irrelevant")},
        "latency_ms_avg": round(statistics.mean(latencies), 1) if latencies else None,
        "latency_ms_p95": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
        "llm_cost_usd": round(sum(r.get("cost_usd", 0) for r in ok), 6),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "id", k))
    with open(out / f"{args.name}_rows.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    if args.min_faithfulness and (summary["faithfulness"] or 0) < args.min_faithfulness:
        sys.exit("faithfulness below quality gate")


if __name__ == "__main__":
    asyncio.run(main())
