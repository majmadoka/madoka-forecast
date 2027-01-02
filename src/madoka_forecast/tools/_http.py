"""Shared resilient HTTP helper with TLS/EOF & transient error retry (pure stdlib)."""

from __future__ import annotations

import http.client
import json
import random
import ssl
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_UA = "Mozilla/5.0 (compatible; madoka-forecast/0.5; +https://github.com/majmadoka/madoka-forecast)"

RETRYABLE_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    ssl.SSLError,
    TimeoutError,
    OSError,
)


def _is_retryable_http_status(code: int) -> bool:
    return code in (408, 425, 429, 500, 502, 503, 504)


def fetch_bytes(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 20,
    retries: int = 4,
    backoff_base: float = 0.8,
    max_bytes: int | None = None,
) -> tuple[bytes, dict[str, str]]:
    """Fetch raw bytes + lowercase response headers with exponential jittered retries."""
    req_headers = {"User-Agent": DEFAULT_UA}
    if headers:
        req_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(max_bytes) if max_bytes is not None else resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return raw, resp_headers
        except urllib.error.HTTPError as exc:
            last_err = exc
            if _is_retryable_http_status(exc.code) and attempt + 1 < retries:
                delay = backoff_base * (2**attempt) + random.uniform(0.0, 0.35)
                ra = exc.headers.get("Retry-After") if exc.headers else None
                if ra:
                    try:
                        delay = max(delay, min(float(ra.strip()), 30.0))
                    except ValueError:
                        pass
                time.sleep(delay)
                continue
            raise
        except RETRYABLE_ERRORS as exc:
            last_err = exc
            if attempt + 1 < retries:
                delay = backoff_base * (2**attempt) + random.uniform(0.0, 0.35)
                time.sleep(delay)
                continue
            raise
    assert last_err is not None
    raise last_err


def fetch_text(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 20,
    retries: int = 4,
    max_bytes: int | None = None,
) -> tuple[str, dict[str, str]]:
    raw, resp_headers = fetch_bytes(
        url, headers=headers, timeout=timeout, retries=retries, max_bytes=max_bytes
    )
    return raw.decode("utf-8", errors="replace"), resp_headers


def fetch_json(
    url: str,
    *,
    method: str = "GET",
    payload: Any = None,
    headers: dict[str, str] | None = None,
    timeout: int = 20,
    retries: int = 4,
) -> Any:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    raw, _ = fetch_bytes(
        url,
        method=method,
        data=data,
        headers=req_headers,
        timeout=timeout,
        retries=retries,
    )
    text = raw.decode("utf-8")
    return json.loads(text) if text.strip() else {}
