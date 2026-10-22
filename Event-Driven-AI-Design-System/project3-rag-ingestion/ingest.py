"""Upload N sample documents at once and report how the pipeline handled them.

Run (API and workers already running):
    .venv\\Scripts\\python ingest.py              # all 21 samples (incl. the broken file)
    .venv\\Scripts\\python ingest.py --docs 5
"""

import argparse
import asyncio
import base64
import sys
import time
from pathlib import Path

import httpx

from scoreboard import format_scoreboard, summarize
from store import utf8_console

utf8_console()

# Readable .md samples first, the deliberately broken .txt last: --docs 20 is the clean set, the default adds it.
SAMPLES = sorted((p for p in (Path(__file__).parent / "samples").iterdir() if p.suffix.lower() in (".md", ".txt")),
                 key=lambda p: (p.suffix.lower() == ".txt", p.name))


async def upload_all(url: str, files: list[Path]) -> list[str]:
    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        async def one(path: Path) -> str:
            body = {"filename": path.name, "content_b64": base64.b64encode(path.read_bytes()).decode()}
            response = await client.post("/documents", json=body)
            response.raise_for_status()
            return response.json()["doc_id"]

        return await asyncio.gather(*(one(p) for p in files))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=len(SAMPLES), help="how many sample files to upload")
    parser.add_argument("--url", default="http://localhost:8203")
    parser.add_argument("--timeout", type=float, default=600, help="seconds to wait for every document")
    args = parser.parse_args()
    files = SAMPLES[: args.docs]

    start = time.time()
    t0 = time.perf_counter()
    try:
        ids = set(asyncio.run(upload_all(args.url, files)))
    except httpx.HTTPError as exc:
        sys.exit(f"Upload failed ({exc}). Is the API running? .venv\\Scripts\\uvicorn api:app --port 8203")
    accepted_in_s = round(time.perf_counter() - t0, 2)
    print(f"{len(ids)} documents accepted in {accepted_in_s} s - now waiting for the pipeline...")

    with httpx.Client(base_url=args.url, timeout=30) as client:
        while True:
            docs = [d for d in client.get("/documents").json()["documents"] if d["doc_id"] in ids]
            done = sum(d["status"] in ("searchable", "failed") for d in docs)
            print(f"\r  {done}/{len(ids)} finished", end="", flush=True)
            if done == len(ids) or time.time() - start > args.timeout:
                break
            time.sleep(1)
    print()
    print(format_scoreboard(summarize(docs, start, accepted_in_s)))


if __name__ == "__main__":
    main()
