"""Connectors: get the raw bytes of a document from wherever it lives.

Every source kind (uploaded file, pasted text, web URL) goes through `fetch(kind, uri)`, so the
ingestion pipeline never cares where a document came from. Adding a source kind = adding a branch here.

Errors are split in two:
  * PermanentError: retrying cannot help (404, file too large, unsupported type). The job fails at once.
  * Anything else (timeouts, 5xx): may be temporary. The job queue retries it with backoff.
"""

import ipaddress
import socket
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


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


def _check_public(url: str) -> None:
    """Refuse URLs that point inside our network: a tenant must not make the worker fetch (and then index
    and answer from) localhost services, cloud metadata (169.254.169.254) or private hosts."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise PermanentError(f"url scheme not allowed: {parsed.scheme or 'none'}")
    if not parsed.hostname:
        raise PermanentError(f"url has no host: {url}")
    try:
        addresses = _resolve(parsed.hostname)
    except OSError as exc:
        raise PermanentError(f"cannot resolve host {parsed.hostname}: {exc}") from exc
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise PermanentError(f"address not allowed ({ip}) for host {parsed.hostname}")


def fetch_url(url: str, client: httpx.Client | None = None, timeout_s: float = 15,
              max_bytes: int = 5_000_000, max_redirects: int = 5) -> RawDoc:
    """Redirects are followed by hand so every hop is checked; the body is streamed and reading stops as
    soon as it passes max_bytes, so a huge or endless response cannot exhaust the worker's memory."""
    own_client = client is None
    client = client or httpx.Client(timeout=timeout_s, follow_redirects=False)
    try:
        for _ in range(max_redirects + 1):
            _check_public(url)
            with client.stream("GET", url, timeout=timeout_s, follow_redirects=False) as resp:
                if resp.is_redirect:
                    url = str(resp.url.join(resp.headers.get("location", "")))
                    continue
                if 400 <= resp.status_code < 500:
                    raise PermanentError(f"url returned {resp.status_code}: {url}")
                resp.raise_for_status()  # 5xx -> httpx.HTTPStatusError, retried by the queue
                mime = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if mime not in ALLOWED_URL_TYPES:
                    raise PermanentError(f"unsupported content type {mime or 'unknown'}: {url}")
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise PermanentError(f"too large ({declared} bytes > {max_bytes}): {url}")
                body = bytearray()
                for piece in resp.iter_bytes():
                    body += piece
                    if len(body) > max_bytes:
                        raise PermanentError(f"too large (over {max_bytes} bytes): {url}")
                break
        else:
            raise PermanentError(f"too many redirects (> {max_redirects}): {url}")
    finally:
        if own_client:
            client.close()
    name = Path(urlparse(url).path).name or "index"
    if not Path(name).suffix:
        name += _EXT_FOR_TYPE[mime]
    return RawDoc(bytes(body), name, mime)


def fetch(kind: str, uri: str) -> RawDoc:
    if kind in ("file", "text"):
        return fetch_file(Path(uri))
    if kind == "url":
        return fetch_url(uri)
    raise PermanentError(f"unknown source kind: {kind}")
