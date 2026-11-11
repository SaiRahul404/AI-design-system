"""Text cleanup and structure-aware chunking.

Rules (see the spec, "Chunker"):
  * A Markdown heading starts a new section; the section path is the chain of headings ("HR > Leave").
  * A heading is glued to the text that follows it, so a chunk never ends with a lone heading.
  * A block with two or more different "Label:" lines is a record (a person, an invoice). A record is
    always its own chunk, so a search for it returns the whole entry.
  * Ordinary paragraphs are packed together until the next one would pass `max_tokens`.
  * A paragraph that is too long is split at sentence ends; a sentence that is too long is split
    between words. Nothing is ever cut in the middle of a word, and no words are dropped.

Sizes are counted in tokens (tiktoken cl100k_base), the unit embedding models and prompts use.
The same `max_tokens` bounds the context sent to the LLM, so chunks are never clipped later.
"""

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LABEL = re.compile(r"^\s*([A-Z][\w ]{0,30}):\s")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    ordinal: int
    section_path: str
    text: str
    token_count: int


# ---------- cleanup ----------

def normalize(text: str) -> str:
    """Tidy layout only: line endings, tabs, runs of spaces, at most two blank lines. Words are untouched."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = re.sub(r" {2,}", " ", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


@lru_cache(maxsize=1)
def _encoder():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


def chunk_id(doc_id: str, section_path: str, text: str) -> str:
    """Content-derived ID: the same text in the same place keeps its ID across re-ingestion."""
    return hashlib.sha256(f"{doc_id}\n{section_path}\n{text}".encode("utf-8")).hexdigest()[:32]


def embedding_text(title: str, chunk: Chunk, headers: bool) -> str:
    """What gets embedded: the chunk, optionally prefixed with where it lives (a context header)."""
    if not headers:
        return chunk.text
    if chunk.section_path:
        return f"{title} > {chunk.section_path}\n\n{chunk.text}"
    return f"{title}\n\n{chunk.text}"


# ---------- splitting helpers ----------

def _split_words(sentence: str, max_tokens: int) -> list[str]:
    pieces, current = [], ""
    for word in sentence.split():
        candidate = f"{current} {word}" if current else word
        if current and count_tokens(candidate) > max_tokens:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split an over-long paragraph at sentence ends, then between words if one sentence is still too long."""
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(text):
        if count_tokens(sentence) > max_tokens:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_split_words(sentence, max_tokens))
            continue
        candidate = f"{current} {sentence}" if current else sentence
        if current and count_tokens(candidate) > max_tokens:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _is_record(lines: list[str]) -> bool:
    labels = {m.group(1).strip().lower() for line in lines if (m := _LABEL.match(line))}
    return len(labels) >= 2


def _blocks(markdown: str):
    """Yield ("heading", level, title, line) or ("block", lines) in document order."""
    current: list[str] = []
    for line in markdown.split("\n"):
        heading = _HEADING.match(line)
        if heading:
            if current:
                yield ("block", current)
                current = []
            title = heading.group(2).strip().strip("*_").strip()  # PDF parsers emit "## **Title**"
            yield ("heading", len(heading.group(1)), title, line)
        elif line.strip() == "" or line.strip() in {"---", "***", "___"}:
            if current:
                yield ("block", current)
                current = []
        else:
            current.append(line)
    if current:
        yield ("block", current)


# ---------- the chunker ----------

def chunk_markdown(doc_id: str, markdown: str, max_tokens: int) -> list[Chunk]:
    texts: list[tuple[str, str]] = []  # (section_path, text)
    stack: list[tuple[int, str]] = []  # (level, title)
    pending_headings: list[str] = []  # heading lines waiting for their text
    current = ""
    current_path = ""

    def path() -> str:
        return " > ".join(title for _, title in stack)

    def flush():
        nonlocal current
        if current:
            texts.append((current_path, current))
            current = ""

    def take_headings(text: str) -> str:
        if not pending_headings:
            return text
        joined = "\n\n".join(pending_headings + [text])
        pending_headings.clear()
        return joined

    for item in _blocks(markdown):
        if item[0] == "heading":
            _, level, title, line = item
            flush()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            pending_headings.append(line.strip())
            current_path = path()
            continue

        lines = item[1]
        body = "\n".join(lines)
        if _is_record(lines):
            flush()
            record = take_headings(body)
            if count_tokens(record) <= max_tokens:
                texts.append((current_path, record))
            else:
                texts.extend((current_path, piece) for piece in _split_long(record, max_tokens))
            continue

        pieces = [body] if count_tokens(body) <= max_tokens else _split_long(body, max_tokens)
        for piece in pieces:
            if pending_headings:
                with_heading = "\n\n".join(pending_headings + [piece])
                if count_tokens(with_heading) <= max_tokens:
                    flush()
                    current = with_heading
                    pending_headings.clear()
                    continue
                # heading + piece too big: heading goes with the first part of the piece
                flush()
                parts = _split_long(piece, max_tokens - count_tokens("\n\n".join(pending_headings)) - 2)
                current = take_headings(parts[0])
                flush()
                for part in parts[1:]:
                    texts.append((current_path, part))
                continue
            candidate = f"{current}\n\n{piece}" if current else piece
            if current and count_tokens(candidate) > max_tokens:
                flush()
                current = piece
            else:
                current = candidate

    flush()
    if pending_headings:  # headings at the very end with no text: keep them rather than lose words
        texts.append((current_path, "\n\n".join(pending_headings)))

    return [
        Chunk(id=chunk_id(doc_id, sp, t), ordinal=i, section_path=sp, text=t, token_count=count_tokens(t))
        for i, (sp, t) in enumerate(texts)
    ]
