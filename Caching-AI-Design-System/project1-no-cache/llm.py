"""LLM client: answers a support question from the knowledge base (KB).

This file is IDENTICAL in project1 and project2, so the only difference
between the two projects is the caching around it.

The model replies in JSON with the answer AND the KB topics it used:
  * topics        -> tags for cache invalidation (project2)
  * primary_topic -> checked against the question's expected topic (wrong-answer count)
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 30.0
    max_tokens: int = 400


@dataclass
class AnswerResult:
    answer: str
    primary_topic: str
    topics: list[str]
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int  # prompt tokens the PROVIDER served from its own prompt cache


def get_settings() -> Settings:
    load_dotenv(Path(__file__).parent / ".env")
    required = {}
    for name in ("LITELLM_BASE_URL", "LITELLM_API_KEY", "LITELLM_MODEL"):
        value = os.getenv(name, "").strip()
        if not value:
            raise RuntimeError(f"Missing required setting: {name} (set it in .env)")
        required[name] = value
    return Settings(
        base_url=required["LITELLM_BASE_URL"],
        api_key=required["LITELLM_API_KEY"],
        model=required["LITELLM_MODEL"],
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
    )


def build_system_prompt(kb: dict[str, str]) -> str:
    facts = "\n".join(f"[{topic}] {text}" for topic, text in kb.items())
    return (
        "You are a customer-support assistant for an online shop. Answer ONLY from these facts:\n"
        f"{facts}\n\n"
        "Reply with JSON only, no other text, in exactly this shape:\n"
        '{"answer": "<at most 2 sentences>", "primary_topic": "<the one topic id the question is about>", '
        '"topics": ["<every topic id you used>"]}\n'
        "If the facts don't cover the question, say so in the answer and pick the closest topic id."
    )


def parse_answer(content: str, kb_topics: set[str]) -> tuple[str, str, list[str]]:
    text = content.strip()
    if text.startswith("```"):  # models sometimes wrap JSON in a code fence
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM reply is not JSON: {content[:80]!r}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"LLM reply is not a JSON object: {content[:80]!r}")
    raw_answer = data.get("answer")
    answer_text = raw_answer.strip() if isinstance(raw_answer, str) else ""  # null/number -> treated as empty
    primary = str(data.get("primary_topic", "")).strip()
    if not answer_text:
        raise ValueError("LLM reply has an empty answer")
    if primary not in kb_topics:
        raise ValueError(f"LLM reply has unknown primary_topic {primary!r}")

    topics = [primary] + [t for t in data.get("topics", []) if t in kb_topics and t != primary]
    return answer_text, primary, topics


def answer(question: str, kb: dict[str, str], settings: Settings | None = None, client=None) -> AnswerResult:
    settings = settings or get_settings()
    # max_retries=0: failures stay visible. No temperature: gpt-5.6-terra only allows its default.
    client = client or openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=0)
    response = client.chat.completions.create(
        model=settings.model,
        max_tokens=settings.max_tokens,
        timeout=settings.timeout_s,
        messages=[
            {"role": "system", "content": build_system_prompt(kb)},
            {"role": "user", "content": question},
        ],
    )
    answer_text, primary, topics = parse_answer(response.choices[0].message.content or "", set(kb))
    usage = response.usage
    details = getattr(usage, "prompt_tokens_details", None)
    return AnswerResult(
        answer=answer_text,
        primary_topic=primary,
        topics=topics,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cached_prompt_tokens=getattr(details, "cached_tokens", 0) or 0,
    )
