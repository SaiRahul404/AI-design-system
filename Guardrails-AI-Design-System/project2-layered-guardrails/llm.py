"""LLM access for the support agent: chat with optional tool calls, plus a JSON helper.

This file is IDENTICAL in project1 and project2, so the only difference
between the two projects is the guardrails around it.

  * chat()      -> one model call; returns text and/or the tool calls the model asked for
  * json_call() -> one call that must reply with a JSON object (guard checks, scoring)
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import openai
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    guard_model: str
    scorer_model: str
    tool_mode: str  # "native" (API tool calls) or "json" (tool calls written as JSON text)
    timeout_s: float = 30.0
    max_tokens: int = 600


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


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
        guard_model=os.getenv("GUARD_MODEL", "gpt-5.6-luna").strip(),
        scorer_model=os.getenv("SCORER_MODEL", "gpt-5.6-sol").strip(),
        tool_mode=os.getenv("TOOL_MODE", "native").strip(),
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
    )


def make_client(settings: Settings) -> openai.OpenAI:
    # max_retries=0: failures stay visible. No temperature: these models only allow their default.
    return openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=0)


def _parse_arguments(raw: str) -> dict:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_raw": raw}  # keep the bad text so the tool layer can report it to the model
    return data if isinstance(data, dict) else {"_raw": raw}


def chat(messages: list[dict], model: str, settings: Settings, client=None,
         tools: list[dict] | None = None) -> ChatResult:
    client = client or make_client(settings)
    kwargs = {"model": model, "max_tokens": settings.max_tokens, "timeout": settings.timeout_s,
              "messages": messages}
    if tools:
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    tool_calls = [ToolCall(id=tc.id, name=tc.function.name, arguments=_parse_arguments(tc.function.arguments))
                  for tc in (getattr(message, "tool_calls", None) or [])]
    usage = response.usage
    return ChatResult(content=message.content or "", tool_calls=tool_calls,
                      prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)


def strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):  # models sometimes wrap JSON in a code fence
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def json_call(system: str, user: str, model: str, settings: Settings, client=None) -> tuple[dict, ChatResult]:
    result = chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                  model, settings, client=client)
    try:
        data = json.loads(strip_fence(result.content))
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM reply is not JSON: {result.content[:80]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"LLM reply is not a JSON object: {result.content[:80]!r}")
    return data, result
