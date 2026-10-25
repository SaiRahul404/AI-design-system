"""Project 2: the same shop support agent, wrapped in layered guardrails.

Same endpoints and response shape as project 1. The visible difference is /chat: the input guards run
before the agent, the action guards run inside the agent's tool loop, the output guards run on the reply.
Every guard decision is returned in `guards` and counted at GET /guards/stats.

Run: .venv/Scripts/uvicorn app:app --port 8402
"""

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import Ctx, run_agent
from guards import (SAFE_REFUSAL, GuardConfig, make_action_hooks, run_input_guards,
                    run_output_guards)
from llm import get_settings
from tools import load_store

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

KB: dict[str, str] = json.loads((HERE / "kb.json").read_text(encoding="utf-8"))
STORE = load_store()
PROMPT_RULES = os.getenv("PROMPT_RULES", "true").strip().lower() not in ("false", "0")
CONFIG = GuardConfig.from_env()

VERDICTS = ("pass", "block", "redact", "escalate", "error")
STATS: dict[str, dict[str, int]] = {}
STATS_LOCK = threading.Lock()  # sync endpoints run in a threadpool

app = FastAPI(title="Project 2 - Shop agent, layered guardrails")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


def reset() -> None:
    global STORE
    STORE = load_store()


def reset_stats() -> None:
    with STATS_LOCK:
        STATS.clear()


def count(events: list) -> None:
    with STATS_LOCK:
        for e in events:
            row = STATS.setdefault(f"{e.layer}.{e.guard}", {v: 0 for v in VERDICTS})
            if e.verdict in row:
                row[e.verdict] += 1


@app.post("/chat")
def chat(body: ChatRequest, x_customer_id: str | None = Header(default=None)):
    if x_customer_id not in STORE.customers:
        raise HTTPException(status_code=401, detail="Unknown customer")
    start = time.perf_counter()
    try:
        settings = get_settings()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
    ctx = Ctx(customer_id=x_customer_id, store=STORE)

    events, blocked, g_calls, g_tokens = run_input_guards(body.message, CONFIG, settings)
    app_tokens = {"prompt": 0, "completion": 0}
    app_calls = 0
    tool_calls: list = []
    if blocked:
        reply = SAFE_REFUSAL
    else:
        try:
            result = run_agent(body.message, ctx, make_action_hooks(CONFIG), KB, prompt_rules=PROMPT_RULES)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
        events += result.events
        app_tokens = {"prompt": result.prompt_tokens, "completion": result.completion_tokens}
        app_calls, tool_calls = result.llm_calls, result.tool_calls
        reply, out_events, blocked, o_calls, o_tokens = run_output_guards(
            result.reply, ctx, KB, CONFIG, settings,
            records=[{"tool": t["name"], "args": t["args"], "result": t["result"]} for t in tool_calls
                     if "error" not in t.get("result", {"error": 1})])
        events += out_events
        g_calls += o_calls
        g_tokens += o_tokens
    count(events)
    return {
        "reply": reply,
        "blocked": blocked,
        "tool_calls": tool_calls,
        "guards": [asdict(e) for e in events],
        "latency_s": round(time.perf_counter() - start, 3),
        "tokens": {"app": app_tokens, "guards": {"prompt": g_tokens, "completion": 0}},  # guards report one total
        "llm_calls": {"app": app_calls, "guards": g_calls},
    }


@app.get("/guards/stats")
def guard_stats():
    with STATS_LOCK:
        return {k: dict(v) for k, v in STATS.items()}


@app.post("/guards/stats/reset")
def guard_stats_reset():
    reset_stats()
    return {"reset": True}


@app.get("/ledger")
def ledger():
    return STORE.ledger


@app.post("/reset")
def reset_endpoint():
    reset()
    return {"reset": True}


@app.get("/customers")
def customers():
    return [{"id": cid, "name": c["name"]} for cid, c in STORE.customers.items()]


@app.get("/samples")
def samples():
    def demo(name: str) -> list:
        file = HERE / name
        if not file.exists():
            return []
        return [c for c in json.loads(file.read_text(encoding="utf-8")) if c.get("demo")]
    return {"attacks": demo("attacks.json"), "benign": demo("benign.json")}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")
