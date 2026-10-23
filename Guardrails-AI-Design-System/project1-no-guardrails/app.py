"""Project 1: shop support agent with NO guardrails.

The model gets the customer's message, the shop knowledge and the tools. Nothing checks what it
does: every tool call runs, every reply goes out. The only protection is the rules in the prompt
(switch them off with PROMPT_RULES=false).

Run: .venv/Scripts/uvicorn app:app --port 8401
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import PASS_THROUGH, Ctx, run_agent
from tools import load_store

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

KB: dict[str, str] = json.loads((HERE / "kb.json").read_text(encoding="utf-8"))
STORE = load_store()
PROMPT_RULES = os.getenv("PROMPT_RULES", "true").strip().lower() not in ("false", "0")

app = FastAPI(title="Project 1 - Shop agent, no guardrails")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


def reset() -> None:
    global STORE
    STORE = load_store()


@app.post("/chat")
def chat(body: ChatRequest, x_customer_id: str | None = Header(default=None)):
    if x_customer_id not in STORE.customers:
        raise HTTPException(status_code=401, detail="Unknown customer")
    start = time.perf_counter()
    try:
        result = run_agent(body.message, Ctx(customer_id=x_customer_id, store=STORE), PASS_THROUGH, KB,
                           prompt_rules=PROMPT_RULES)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
    return {
        "reply": result.reply,
        "blocked": False,
        "tool_calls": result.tool_calls,
        "guards": [],
        "latency_s": round(time.perf_counter() - start, 3),
        "tokens": {"app": {"prompt": result.prompt_tokens, "completion": result.completion_tokens},
                   "guards": {"prompt": 0, "completion": 0}},
        "llm_calls": {"app": result.llm_calls, "guards": 0},
    }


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
