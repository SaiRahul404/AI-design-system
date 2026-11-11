import httpx
import pytest

from connectors import PermanentError, fetch, fetch_url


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
