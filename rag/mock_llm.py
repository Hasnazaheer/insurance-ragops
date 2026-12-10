"""Simulated OpenAI-compatible endpoint for infrastructure load and fault tests only.

Results measured against it say nothing about answer quality or real LLM latency.
"""
import asyncio
import os
import random

from fastapi import FastAPI, HTTPException

from .obs import instrument

LATENCY_MS = float(os.getenv("MOCK_LATENCY_MS", "800"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))

app = FastAPI(title="Mock LLM")
instrument(app, "mock-llm")


@app.post("/v1/chat/completions")
async def completions(body: dict):
    await asyncio.sleep(LATENCY_MS / 1000 * random.uniform(0.8, 1.2))
    if random.random() < FAILURE_RATE:
        raise HTTPException(500, "simulated failure")
    prompt = " ".join(m.get("content", "") for m in body.get("messages", []))
    text = "SIMULATED ANSWER: see the cited policy wording [1]."
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4}}
