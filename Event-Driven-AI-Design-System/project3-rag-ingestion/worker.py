"""Project 3 worker: runs ONE stage of the pipeline. Start one or more per stage, each in its own terminal:

    .venv\\Scripts\\python worker.py --stage extract
    .venv\\Scripts\\python worker.py --stage embed --name embed1
    .venv\\Scripts\\python worker.py --stage embed --name embed2     <- scale just the slow stage
    .venv\\Scripts\\python worker.py --stage index
    .venv\\Scripts\\python worker.py --stage summary                 <- fan-out add-on, can start any time
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Mapping

import redis
from dotenv import load_dotenv

from embeddings import embed
from llm import get_settings, one_line_summary
from pipeline import STAGES, Handler, check_reclaim_is_safe, make_context, process_event, read_next
from stages import extract, index, make_embed, make_summary
from store import ensure_groups, get_doc, get_redis, utf8_console

utf8_console()

REDIS_DOWN = "Redis unavailable - run: docker compose up -d"


def build_handler(stage_name: str, env: Mapping[str, str]) -> tuple[Handler, float]:
    """The stage's handler, plus the longest one call may take (for the reclaim safety check)."""
    if stage_name == "extract":
        return extract, 5.0
    if stage_name == "index":
        return index, 5.0
    if stage_name == "embed":
        handler = make_embed(lambda text: embed(text),  # looked up at call time, so tests can swap it
                             chaos_rate=float(env.get("CHAOS_FAILURE_RATE", "0")),
                             extra_delay_ms=int(env.get("EMBED_EXTRA_DELAY_MS", "0")))
        return handler, float(env.get("EMBED_TIMEOUT_S", "30"))
    if stage_name == "summary":
        return make_summary(lambda text: one_line_summary(text)), float(env.get("LLM_TIMEOUT_S", "30"))
    raise ValueError(f"unknown stage: {stage_name}")


def run_worker(stage_name: str, name: str) -> None:
    load_dotenv(Path(__file__).parent / ".env")
    env = os.environ
    stage = STAGES[stage_name]
    handler, call_timeout_s = build_handler(stage_name, env)
    if stage_name == "summary":
        get_settings()  # fail fast if the chat model isn't configured
    max_attempts = int(env.get("MAX_ATTEMPTS", "3"))
    base_delay_s = float(env.get("RETRY_BASE_DELAY_S", "1"))
    reclaim_idle_ms = int(env.get("RECLAIM_IDLE_MS", "120000"))
    extra_delay_s = int(env.get("EMBED_EXTRA_DELAY_MS", "0")) / 1000 if stage_name == "embed" else 0.0
    check_reclaim_is_safe(reclaim_idle_ms, max_attempts, base_delay_s, call_timeout_s, extra_delay_s)

    r = get_redis()
    try:
        ensure_groups(r)
    except redis.exceptions.ConnectionError:
        sys.exit(REDIS_DOWN)

    extra = (f" (chaos={env.get('CHAOS_FAILURE_RATE', '0')}, extra_delay_ms={env.get('EMBED_EXTRA_DELAY_MS', '0')})"
             if stage_name == "embed" else "")
    print(f"[{name}] stage '{stage_name}' waiting for events on '{stage.input_stream}'{extra}", flush=True)
    while True:
        for message_id, doc_id in read_next(r, stage, name, reclaim_idle_ms):
            start = time.perf_counter()
            ctx = make_context(r, stage, name, message_id, doc_id, max_attempts=max_attempts,
                               base_delay_s=base_delay_s)
            outcome = process_event(r, stage, doc_id, handler, ctx)
            r.xack(stage.input_stream, stage.name, message_id)  # only now is the event considered handled
            title = (get_doc(r, doc_id) or {}).get("title", doc_id[:8])
            print(f"[{name}] {title} -> {outcome} {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=sorted(STAGES), help="which pipeline stage to run")
    parser.add_argument("--name", help="unique worker name within the stage (default: <stage>1)")
    args = parser.parse_args()
    run_worker(args.stage, args.name or f"{args.stage}1")
