"""Service-to-service calls with timeouts and bounded retries."""
import asyncio
import logging
import random
import time

import httpx

from .obs import UPSTREAM_ERRORS, log, request_id_var

logger = logging.getLogger("http")
RETRYABLE_STATUS = {502, 503, 504}


class UpstreamError(Exception):
    def __init__(self, dependency: str, detail: str, status: int | None = None, body: dict | None = None):
        super().__init__(f"{dependency}: {detail}")
        self.dependency = dependency
        self.detail = detail
        self.status = status
        self.body = body or {}


def _backoff(attempt: int) -> float:
    return min(2.0, 0.2 * (2 ** attempt)) + random.uniform(0, 0.1)


def _headers() -> dict:
    return {"x-request-id": request_id_var.get()}


def _failure(dependency: str, response: httpx.Response) -> UpstreamError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    UPSTREAM_ERRORS.labels(dependency, str(response.status_code)).inc()
    return UpstreamError(dependency, f"HTTP {response.status_code}", response.status_code, body)


async def post_json(client: httpx.AsyncClient, dependency: str, url: str, payload: dict,
                    timeout: float, retries: int = 2) -> dict:
    """POST and decode JSON. Retries connection errors and 502/503/504; never retries read timeouts."""
    for attempt in range(retries + 1):
        try:
            response = await client.post(url, json=payload, timeout=timeout, headers=_headers())
        except httpx.ReadTimeout as exc:
            UPSTREAM_ERRORS.labels(dependency, "timeout").inc()
            raise UpstreamError(dependency, "timed out") from exc
        except httpx.TransportError as exc:
            if attempt == retries:
                UPSTREAM_ERRORS.labels(dependency, "connection").inc()
                raise UpstreamError(dependency, f"unreachable ({type(exc).__name__})") from exc
        else:
            if response.status_code < 400:
                return response.json()
            if response.status_code not in RETRYABLE_STATUS or attempt == retries:
                raise _failure(dependency, response)
        log(logger, "retrying dependency call", logging.WARNING, dependency=dependency, attempt=attempt + 1)
        await asyncio.sleep(_backoff(attempt))
    raise AssertionError("unreachable")


def post_json_sync(client: httpx.Client, dependency: str, url: str, payload: dict,
                   timeout: float, retries: int = 4) -> dict:
    """Blocking variant for offline workers, which can afford to wait longer for a busy service."""
    for attempt in range(retries + 1):
        try:
            response = client.post(url, json=payload, timeout=timeout, headers=_headers())
        except httpx.TransportError as exc:
            if attempt == retries:
                UPSTREAM_ERRORS.labels(dependency, "connection").inc()
                raise UpstreamError(dependency, f"unreachable ({type(exc).__name__})") from exc
        else:
            if response.status_code < 400:
                return response.json()
            if response.status_code not in RETRYABLE_STATUS or attempt == retries:
                raise _failure(dependency, response)
        log(logger, "retrying dependency call", logging.WARNING, dependency=dependency, attempt=attempt + 1)
        time.sleep(_backoff(attempt) * 2)
    raise AssertionError("unreachable")
