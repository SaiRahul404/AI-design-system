"""What each stage actually does to a document. The plumbing around them is in pipeline.py.

  extract  read the uploaded file, check it's text, clean it up        (instant)
  embed    split into chunks, turn each chunk into a vector (AI call)  (slow: the bottleneck)
  index    make the chunks searchable                                  (instant)
  summary  fan-out add-on: a one-line summary of the document (AI call)
"""

import random
import re
import time
from pathlib import Path

from pipeline import Context, Handler, PermanentError
from store import add_to_index, chunk_key, get_doc, get_text, save_chunk, save_text, update_doc

CHUNK_SIZE = 800     # characters per chunk
CHUNK_OVERLAP = 100  # characters shared with the previous chunk, so no idea is cut in half
MAX_CHUNKS = 20      # about 14,000 characters: keeps one document's embed time bounded


class ChaosError(Exception):
    """A deliberately injected embedding failure, standing in for a rate limit or outage."""


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text) and not text[end].isspace():
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start:
                end = cut  # end the chunk at a word boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1  # start the next chunk at the beginning of a word
        start = next_start
    return chunks


def extract(r, doc_id: str, ctx: Context) -> None:
    data = Path(get_doc(r, doc_id)["path"]).read_bytes()
    try:
        if b"\x00" in data:
            raise UnicodeDecodeError("utf-8", data, 0, 1, "NUL byte")
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise PermanentError("This file isn't readable text.") from None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n")).strip()
    if not text:
        raise PermanentError("The file is empty.")
    if len(chunk_text(text)) > MAX_CHUNKS:
        raise PermanentError("The file is too long (about 14,000 characters max).")
    save_text(r, doc_id, text)


def make_embed(embed_fn, *, chaos_rate: float = 0.0, extra_delay_ms: int = 0, sleep_fn=time.sleep,
               rand=random.random) -> Handler:
    def embed_stage(r, doc_id: str, ctx: Context) -> None:
        chunks = chunk_text(get_text(r, doc_id) or "")
        for n, chunk in enumerate(chunks):
            def one_chunk(chunk=chunk):
                if extra_delay_ms:
                    sleep_fn(extra_delay_ms / 1000)
                if rand() < chaos_rate:
                    raise ChaosError("chaos: simulated embedding failure")
                return embed_fn(chunk)

            vector = ctx.retry(one_chunk)  # retried per chunk: one hiccup doesn't redo the whole document
            save_chunk(r, doc_id, n, chunk, vector)  # same key on a re-run: overwrites, never duplicates
            ctx.heartbeat()
        update_doc(r, doc_id, chunk_count=len(chunks))

    return embed_stage


def index(r, doc_id: str, ctx: Context) -> None:
    count = int(get_doc(r, doc_id).get("chunk_count", 0))
    add_to_index(r, [chunk_key(doc_id, n) for n in range(count)])  # the moment it becomes searchable


def make_summary(summarize_fn) -> Handler:
    def summary_stage(r, doc_id: str, ctx: Context) -> None:
        text = get_text(r, doc_id) or ""
        update_doc(r, doc_id, summary=ctx.retry(lambda: summarize_fn(text[:4000])))

    return summary_stage
