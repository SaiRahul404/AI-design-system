"""Connectors: get the raw bytes of a document from wherever it lives.

Every source kind (uploaded file, pasted text, web URL) goes through `fetch(kind, uri)`, so the
ingestion pipeline never cares where a document came from. Adding a source kind = adding a branch here.

Errors are split in two:
  * PermanentError: retrying cannot help (404, file too large, unsupported type). The job fails at once.
  * Anything else (timeouts, 5xx): may be temporary. The job queue retries it with backoff.
"""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

ALLOWED_URL_TYPES = {"text/html", "application/pdf", "text/plain", "text/markdown"}
_EXT_FOR_TYPE = {"text/html": ".html", "application/pdf": ".pdf", "text/plain": ".txt", "text/markdown": ".md"}


class PermanentError(Exception):
    """An ingestion error that retrying will not fix."""


@dataclass
class RawDoc:
    data: bytes
    filename: str
    mime: str | None


def fetch_file(path: Path) -> RawDoc:
    path = Path(path)
    if not path.exists():
        raise PermanentError(f"file not found: {path.name}")
    return RawDoc(path.read_bytes(), path.name, None)


def fetch_url(url: str, client: httpx.Client | None = None, timeout_s: float = 15,
              max_bytes: int = 5_000_000) -> RawDoc:
    own_client = client is None
    client = client or httpx.Client(timeout=timeout_s, follow_redirects=True)
    try:
        resp = client.get(url, timeout=timeout_s)
    finally:
        if own_client:
            client.close()
    if 400 <= resp.status_code < 500:
        raise PermanentError(f"url returned {resp.status_code}: {url}")
    resp.raise_for_status()  # 5xx -> httpx.HTTPStatusError, retried by the queue
    mime = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime not in ALLOWED_URL_TYPES:
        raise PermanentError(f"unsupported content type {mime or 'unknown'}: {url}")
    if len(resp.content) > max_bytes:
        raise PermanentError(f"too large ({len(resp.content)} bytes > {max_bytes}): {url}")
    name = Path(urlparse(url).path).name or "index"
    if not Path(name).suffix:
        name += _EXT_FOR_TYPE[mime]
    return RawDoc(resp.content, name, mime)


def fetch(kind: str, uri: str) -> RawDoc:
    if kind in ("file", "text"):
        return fetch_file(Path(uri))
    if kind == "url":
        return fetch_url(uri)
    raise PermanentError(f"unknown source kind: {kind}")
