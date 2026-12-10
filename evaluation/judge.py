"""Rate-limit aware, cached LLM judge, plus the per-question scoring routine."""
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

from evaluation import metrics
from rag import llm

CACHE = Path(__file__).parent / "results" / "judge_cache"


class Judge:
    def __init__(self, client: httpx.AsyncClient, requests_per_minute: float):
        self.client = client
        self.interval = 60 / requests_per_minute if requests_per_minute else 0
        self.lock = asyncio.Lock()
        self.next_slot = 0.0
        self.model = os.getenv("JUDGE_MODEL") or llm.config()["model"]
        CACHE.mkdir(parents=True, exist_ok=True)

    async def throttle(self):
        async with self.lock:
            delay = self.next_slot - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_slot = time.monotonic() + self.interval

    async def call(self, messages: list[dict]) -> dict:
        """Wait out rate limits (evaluation is offline), but give up eventually."""
        for attempt in range(6):
            await self.throttle()
            try:
                started = time.perf_counter()
                reply = await llm.chat(self.client, messages, model=self.model, max_tokens=3000)
                reply["seconds"] = time.perf_counter() - started  # excludes rate-limit waiting
                return reply
            except llm.LLMError as exc:
                if attempt == 5 or exc.reason in ("HTTP 400", "HTTP 401", "HTTP 403", "HTTP 404") \
                        or exc.reason == "LLM_API_KEY is not set":
                    raise
                await asyncio.sleep(exc.retry_after or 5 * (attempt + 1))

    async def __call__(self, system: str, user: str) -> dict:
        key = hashlib.sha256(json.dumps([self.model, system, user]).encode()).hexdigest()
        path = CACHE / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        reply = await self.call([{"role": "system", "content": system}, {"role": "user", "content": user}])
        result = metrics.parse_json(reply["text"])
        path.write_text(json.dumps(result), encoding="utf-8")
        return result


async def score_answer(judge: Judge, embed, item: dict, answer: str, chunks: list[dict]) -> dict:
    """All five judge metrics for one answerable question. A failed metric is recorded as None."""
    question, reference = item["question"], item["reference_answer"]
    jobs = {
        "faithfulness": metrics.judge_faithfulness(judge, question, answer, chunks),
        "answer_relevancy": metrics.judge_relevancy(judge, embed, question, answer),
        "context_precision": metrics.judge_context_precision(judge, question, reference, chunks),
        "context_recall": metrics.judge_context_recall(judge, reference, chunks),
        "answer_correctness": metrics.judge_correctness(judge, embed, question, answer, reference),
    }
    values = await asyncio.gather(*jobs.values(), return_exceptions=True)
    scores = {}
    for name, value in zip(jobs, values):
        if isinstance(value, Exception):
            print(f"  {item['id']} {name}: {type(value).__name__}: {value}")
            value = None
        scores[name] = value
    return scores


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None
