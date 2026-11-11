import io

import docx
import pymupdf
import pytest

from connectors import PermanentError, RawDoc
from parsing import parse


def _docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Benefits", level=1)
    d.add_paragraph("Employees get health insurance from day one. " * 10)
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Plan"
    table.cell(0, 1).text = "Cost"
    table.cell(1, 0).text = "Gold"
    table.cell(1, 1).text = "120 USD"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_parse_markdown_title():
    body = "# Leave Policy\n\n" + "Employees get 24 days of annual leave. " * 10
    p = parse(RawDoc(body.encode("utf-8"), "leave.md", "text/markdown"))
    assert p.title == "Leave Policy"
    assert p.parser == "text"
    assert p.markdown.startswith("# Leave Policy")
    assert p.warnings == []


def test_parse_docx_headings_and_table():
    p = parse(RawDoc(_docx_bytes(), "benefits.docx", None))
    assert p.parser == "python-docx"
    assert "# Benefits" in p.markdown
    assert any("|" in line and "Gold" in line for line in p.markdown.splitlines())
    assert p.title == "Benefits"


def test_parse_pdf_text():
    p = parse(RawDoc(_pdf_bytes("Invoice INV-20931 total 4,200 USD"), "inv.pdf", "application/pdf"))
    assert p.parser == "pymupdf4llm"
    assert "INV-20931" in p.markdown


def test_parse_html_strips_nav():
    html = (
        "<html><head><title>Product FAQ</title></head><body>"
        "<nav>Home | Pricing | Careers navigation menu</nav>"
        "<article><h1>Product FAQ</h1><p>" + "The Northwind sensor measures air quality every minute. " * 8 + "</p></article>"
        "</body></html>"
    )
    p = parse(RawDoc(html.encode("utf-8"), "faq.html", "text/html"))
    assert p.parser == "trafilatura"
    assert "measures air quality" in p.markdown
    assert "navigation menu" not in p.markdown
    assert p.title == "Product FAQ"


def test_low_text_warning():
    p = parse(RawDoc(b"tiny", "t.txt", "text/plain"))
    assert "low_text" in p.warnings


def test_unsupported_format_permanent():
    with pytest.raises(PermanentError, match="unsupported format"):
        parse(RawDoc(b"\x00\x01", "photo.xyz", "application/octet-stream"))


def test_title_falls_back_to_filename():
    p = parse(RawDoc(("no heading here. " * 20).encode(), "meeting-notes.txt", "text/plain"))
    assert p.title == "meeting-notes"
