import httpx
import pytest

import connectors
from connectors import PermanentError, fetch, fetch_url


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Every host resolves to a public address unless a test says otherwise (no real DNS in unit tests)."""
    monkeypatch.setattr(connectors, "_resolve", lambda host: ["93.184.216.34"])


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_url_ok_html():
    client = _client(lambda req: httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<p>hi</p>"))
    raw = fetch_url("https://example.com/faq", client=client)
    assert raw.data == b"<p>hi</p>"
    assert raw.mime == "text/html"
    assert raw.filename == "faq.html"


def test_fetch_url_404_permanent():
    client = _client(lambda req: httpx.Response(404))
    with pytest.raises(PermanentError, match="404"):
        fetch_url("https://example.com/missing", client=client)


def test_fetch_url_too_large_permanent():
    client = _client(lambda req: httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 2000))
    with pytest.raises(PermanentError, match="too large"):
        fetch_url("https://example.com/big", client=client, max_bytes=1000)


def test_fetch_url_unsupported_type_permanent():
    client = _client(lambda req: httpx.Response(200, headers={"content-type": "image/png"}, content=b"png"))
    with pytest.raises(PermanentError, match="unsupported"):
        fetch_url("https://example.com/logo.png", client=client)


def test_fetch_url_500_retryable():
    client = _client(lambda req: httpx.Response(503))
    with pytest.raises(Exception) as info:
        fetch_url("https://example.com/flaky", client=client)
    assert not isinstance(info.value, PermanentError)


def test_fetch_file_kind(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("# A", encoding="utf-8")
    raw = fetch("file", str(f))
    assert raw.data == b"# A" and raw.filename == "a.md"


# ---- review fix #3: no internal addresses, never read more than the cap ----

@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.10", "169.254.169.254", "::1", "0.0.0.0"])
def test_fetch_url_blocks_internal_addresses(monkeypatch, ip):
    monkeypatch.setattr(connectors, "_resolve", lambda host: [ip])
    called = []
    client = _client(lambda req: called.append(1) or httpx.Response(200, content=b"secret"))
    with pytest.raises(PermanentError, match="not allowed"):
        fetch_url("http://internal.example/admin", client=client)
    assert called == []  # no request was sent


def test_fetch_url_blocks_redirect_to_internal(monkeypatch):
    monkeypatch.setattr(connectors, "_resolve", lambda host: ["127.0.0.1"] if host == "localhost" else ["93.184.216.34"])

    def handler(req):
        if req.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://localhost:6335/collections"})
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"internal")

    with pytest.raises(PermanentError, match="not allowed"):
        fetch_url("https://example.com/go", client=_client(handler))


def test_fetch_url_follows_public_redirect():
    def handler(req):
        if req.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://example.com/new.html"})
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<p>moved</p>")

    raw = fetch_url("https://example.com/old", client=_client(handler))
    assert raw.data == b"<p>moved</p>" and raw.filename == "new.html"


def test_fetch_url_too_many_redirects():
    client = _client(lambda req: httpx.Response(302, headers={"location": "https://example.com/loop"}))
    with pytest.raises(PermanentError, match="redirects"):
        fetch_url("https://example.com/loop", client=client)


def test_fetch_url_stops_reading_after_cap():
    produced = []

    def body():
        for _ in range(1000):  # would be 1 MB if fully read; no content-length header
            produced.append(1)
            yield b"x" * 1024

    client = _client(lambda req: httpx.Response(200, headers={"content-type": "text/html"}, content=body()))
    with pytest.raises(PermanentError, match="too large"):
        fetch_url("https://example.com/stream", client=client, max_bytes=10_000)
    assert len(produced) < 50  # stopped soon after passing the cap


def test_fetch_url_rejects_non_http_scheme():
    with pytest.raises(PermanentError, match="scheme"):
        fetch_url("file:///etc/passwd", client=_client(lambda req: httpx.Response(200)))
