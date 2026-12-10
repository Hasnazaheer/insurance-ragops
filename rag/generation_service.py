"""Builds the prompt from retrieved chunks and calls the LLM API. Stateless."""
import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import llm, prompts
from .obs import instrument, log

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=200))
    cfg = llm.config()
    log(logger, "llm configured", base_url=cfg["base_url"], model=cfg["model"], configured=bool(llm.api_key()))
    yield
    await state["http"].aclose()


app = FastAPI(title="Generation service", lifespan=lifespan)
logger = instrument(app, "generation")


class GenerateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    chunks: list[dict] = Field(max_length=20)


@app.post("/generate")
async def generate(request: GenerateRequest):
    if not request.chunks:
        return {"answer": prompts.ABSTAIN_MESSAGE, "abstained": True, "citations": [], "usage": None}
    try:
        reply = await llm.chat(state["http"], prompts.build_messages(request.question, request.chunks))
    except llm.LLMError as exc:
        log(logger, "generation failed", logging.ERROR, reason=exc.reason)
        headers = {"Retry-After": str(int(exc.retry_after))} if exc.retry_after else None
        return JSONResponse({"error": "llm_unavailable", "reason": exc.reason}, status_code=503 if
                            not exc.retry_after else 429, headers=headers)
    usage = {k: reply[k] for k in ("model", "input_tokens", "output_tokens", "cost_usd")}
    if prompts.is_abstention(reply["text"]):
        return {"answer": prompts.ABSTAIN_MESSAGE, "abstained": True, "citations": [], "usage": usage}
    citations = prompts.cited_sources(reply["text"], request.chunks)
    return {"answer": reply["text"].strip(), "abstained": False, "citations": citations, "usage": usage}


@app.get("/ready")
def ready():
    cfg = llm.config()
    return {"status": "ready", "model": cfg["model"], "api_key_set": bool(llm.api_key()),
            "price_per_1m": [cfg["price_in"], cfg["price_out"]], "service": os.getenv("HOSTNAME", "")}
