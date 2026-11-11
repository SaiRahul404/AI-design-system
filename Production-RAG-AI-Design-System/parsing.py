"""Parsers: turn raw bytes into clean Markdown, keeping headings and tables where the format has them.

  PDF   -> pymupdf4llm  (headings from font sizes, tables as Markdown)
  DOCX  -> python-docx  (Heading N styles become # lines, tables become pipe tables)
  HTML  -> trafilatura  (main content only: navigation, footers and ads are dropped)
  MD/TXT-> as is

Every result says which parser was used and carries warnings (e.g. `low_text`, which usually means a
scanned PDF; v1 has no OCR). Markdown matters because the chunker splits on its headings.
"""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from chunking import normalize
from connectors import PermanentError, RawDoc

LOW_TEXT_CHARS = 200


@dataclass
class Parsed:
    markdown: str
    title: str
    parser: str
    warnings: list[str] = field(default_factory=list)


def _kind(raw: RawDoc) -> str:
    ext = Path(raw.filename).suffix.lower()
    if ext == ".pdf" or raw.mime == "application/pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in (".html", ".htm") or raw.mime == "text/html":
        return "html"
    if ext in (".md", ".markdown", ".txt") or raw.mime in ("text/plain", "text/markdown"):
        return "text"
    raise PermanentError(f"unsupported format: {raw.filename} ({raw.mime or 'unknown type'})")


def _parse_pdf(data: bytes) -> str:
    import pymupdf
    import pymupdf4llm

    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        return pymupdf4llm.to_markdown(doc, show_progress=False)
    finally:
        doc.close()


def _docx_table(table) -> str:
    rows = [[cell.text.strip().replace("|", "/") for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _parse_docx(data: bytes) -> str:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    parts = []
    for element in document.element.body.iterchildren():  # keep paragraphs and tables in document order
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(element, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            level = re.match(r"Heading (\d)", style)
            parts.append(f"{'#' * int(level.group(1))} {text}" if level else text)
        elif tag == "tbl":
            parts.append(_docx_table(Table(element, document)))
    return "\n\n".join(parts)


def _parse_html(data: bytes) -> tuple[str, str | None]:
    import trafilatura

    html = data.decode("utf-8", errors="replace")
    text = trafilatura.extract(html, output_format="markdown", include_tables=True, include_comments=False) or ""
    title = None
    meta = trafilatura.extract_metadata(html)
    if meta is not None and meta.title:
        title = meta.title.strip()
    return text, title


def _first_heading(markdown: str) -> str | None:
    match = re.search(r"^#{1,6}\s+(.+?)\s*#*\s*$", markdown, flags=re.MULTILINE)
    return match.group(1).strip().strip("*").strip() if match else None


def parse(raw: RawDoc) -> Parsed:
    kind = _kind(raw)
    html_title = None
    if kind == "pdf":
        markdown, parser = _parse_pdf(raw.data), "pymupdf4llm"
    elif kind == "docx":
        markdown, parser = _parse_docx(raw.data), "python-docx"
    elif kind == "html":
        (markdown, html_title), parser = _parse_html(raw.data), "trafilatura"
    else:
        markdown, parser = raw.data.decode("utf-8", errors="replace"), "text"

    markdown = normalize(markdown)
    title = _first_heading(markdown) or html_title or Path(raw.filename).stem
    warnings = ["low_text"] if len(markdown) < LOW_TEXT_CHARS else []
    return Parsed(markdown=markdown, title=title, parser=parser, warnings=warnings)
