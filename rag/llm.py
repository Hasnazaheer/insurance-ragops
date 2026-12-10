"""Client for any OpenAI-compatible chat API (Groq, OpenAI, Gemini, the local mock)."""
import asyncio
import logging
import os
import random
import time
from pathlib import Path

import httpx
from prometheus_client import Counter

from .obs import STAGE_LATENCY, log

logger = logging.getLogger("llm")

REQUESTS = Counter("llm_requests_total", "LLM API calls", ["outcome"])
TOKENS = Counter("llm_tokens_total", "Tokens consumed", ["direction"])
COST = Counter("llm_cost_usd_total", "Estimated LLM spend in USD")


class LLMError(Exception):
    def __init__(self, reason: str, retry_after: float | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def api_key() -> str:
    key_file = os.getenv("LLM_API_KEY_FILE")  # Docker secrets
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text().strip()
    return os.getenv("LLM_API_KEY", "")


def config() -> dict:
    return {
        "base_url": os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        "model": os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        "timeout": float(os.getenv("LLM_TIMEOUT", "30")),
        "retries": int(os.getenv("LLM_MAX_RETRIES", "2")),
        "max_retry_wait": float(os.getenv("LLM_MAX_RETRY_WAIT", "8")),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "1024")),
        "price_in": float(os.getenv("LLM_PRICE_INPUT_PER_1M", "0.17")),
        "price_out": float(os.getenv("LLM_PRICE_OUTPUT_PER_1M", "0.36")),
        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", ""),
    }


async def chat(client: httpx.AsyncClient, messages: list[dict], model: str | None = None,
               max_tokens: int | None = None) -> dict:
    """Return {text, input_tokens, output_tokens, cost_usd, model}. Retries are bounded."""
    cfg = config()
    key = api_key()
    local = cfg["base_url"].startswith(("http://mock-llm", "http://localhost", "http://127.0.0.1"))
    if not key and not local:
        REQUESTS.labels("not_configured").inc()
        raise LLMError("LLM_API_KEY is not set")
    payload = {"model": model or cfg["model"], "messages": messages, "temperature": 0,
               "max_tokens": max_tokens or cfg["max_tokens"]}
    if cfg["reasoning_effort"]:
        payload["reasoning_effort"] = cfg["reasoning_effort"]
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    reason, retry_after = "unknown", None
    for attempt in range(cfg["retries"] + 1):
        started = time.perf_counter()
        retry_after = None
        try:
            response = await client.post(f"{cfg['base_url']}/chat/completions", json=payload,
                                         headers=headers, timeout=cfg["timeout"])
        except httpx.TimeoutException:
            reason = "timeout"
        except httpx.TransportError as exc:
            reason = f"unreachable ({type(exc).__name__})"
        else:
            if response.status_code == 200:
                body = response.json()
                usage = body.get("usage") or {}
                tokens_in = int(usage.get("prompt_tokens", 0))
                tokens_out = int(usage.get("completion_tokens", 0))
                cost = tokens_in * cfg["price_in"] / 1e6 + tokens_out * cfg["price_out"] / 1e6
                STAGE_LATENCY.labels("llm").observe(time.perf_counter() - started)
                REQUESTS.labels("success").inc()
                TOKENS.labels("input").inc(tokens_in)
                TOKENS.labels("output").inc(tokens_out)
                COST.inc(cost)
                return {"text": body["choices"][0]["message"].get("content") or "", "model": payload["model"],
                        "input_tokens": tokens_in, "output_tokens": tokens_out, "cost_usd": cost}
            reason = f"HTTP {response.status_code}"
            if response.status_code == 429:
                try:
                    retry_after = float(response.headers.get("retry-after", ""))
                except ValueError:
                    retry_after = None
            elif response.status_code < 500:
                break  # bad key, bad model name, bad request: retrying cannot help
        REQUESTS.labels("error").inc()
        log(logger, "llm call failed", logging.WARNING, reason=reason, attempt=attempt + 1)
        if attempt < cfg["retries"]:
            wait = retry_after if retry_after is not None else 0.5 * 2 ** attempt + random.uniform(0, 0.2)
            if wait > cfg["max_retry_wait"]:
                break
            await asyncio.sleep(wait)
    REQUESTS.labels("exhausted").inc()
    raise LLMError(reason, retry_after)
