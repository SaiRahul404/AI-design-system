"""Project 1: support Q&A bot with NO cache.

Every question - even one asked a second ago, word for word - goes to the LLM
with the whole knowledge base in the prompt. Simple and always fresh, but every
repeat pays full tokens and full latency.

Run: .venv\\Scripts\\uvicorn app:app --port 8301
"""

import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from llm import answer

KB: dict[str, str] = json.loads((Path(__file__).parent / "kb.json").read_text(encoding="utf-8"))

app = FastAPI(title="Project 1 - Support bot, no cache")


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class KBUpdate(BaseModel):
    text: str = Field(min_length=1)


@app.post("/ask")
def ask(body: AskRequest):
    start = time.perf_counter()
    try:
        result = answer(body.question, KB)  # <-- always the LLM: ~1-3 s, full prompt tokens
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}")
    return {
        "answer": result.answer,
        "source": "llm",
        "latency_s": round(time.perf_counter() - start, 3),
        "primary_topic": result.primary_topic,
        "topics": result.topics,
        "tokens": {
            "prompt": result.prompt_tokens,
            "completion": result.completion_tokens,
            "cached_prompt": result.cached_prompt_tokens,
            "embedding": 0,
        },
        "embedding_calls": 0,
        "cache_error": False,
    }


@app.get("/kb")
def read_kb():
    return KB


@app.get("/kb/{topic}")
def read_topic(topic: str):
    if topic not in KB:
        raise HTTPException(status_code=404, detail=f"unknown topic {topic!r}")
    return {"topic": topic, "text": KB[topic]}


@app.put("/kb/{topic}")
def update_topic(topic: str, body: KBUpdate):
    if topic not in KB:
        raise HTTPException(status_code=404, detail=f"unknown topic {topic!r}")
    KB[topic] = body.text  # no cache here, so the very next answer already uses the new fact
    return {"topic": topic, "text": body.text}
