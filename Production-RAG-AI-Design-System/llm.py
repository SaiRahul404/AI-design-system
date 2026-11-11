"""Chat models through the LiteLLM proxy (OpenAI-compatible API).

Two calls only:
  * chat()      -> text reply plus token counts (for the trace and cost estimate)
  * json_call() -> a reply that must be a JSON object (question rewrite judge, eval judge)

`temperature` is never sent: the proxy's models reject it.
"""

import json
import re
from dataclasses import dataclass

import openai


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int


def _text(content) -> str:
    """Reasoning models may return content as a list of parts; join the text parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, dict):
            parts.append(part.get("text") or "")
        else:
            parts.append(getattr(part, "text", "") or "")
    return "".join(parts)


class LLM:
    def __init__(self, settings, client=None):
        self.settings = settings
        self.client = client or openai.OpenAI(
            base_url=settings.litellm_base_url, api_key=settings.litellm_api_key,
            max_retries=0, timeout=settings.llm_timeout_s,
        )

    def chat(self, model: str, messages: list[dict], max_tokens: int = 600, **extra) -> ChatResult:
        resp = self.client.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, **extra)
        usage = getattr(resp, "usage", None)
        return ChatResult(
            content=_text(resp.choices[0].message.content),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def json_call(self, model: str, messages: list[dict], max_tokens: int = 400) -> tuple[dict, ChatResult]:
        result = self.chat(model, messages, max_tokens, response_format={"type": "json_object"})
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", result.content.strip())
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"model did not return JSON: {result.content[:120]!r}") from exc
        if not isinstance(data, dict):
            raise ValueError("model JSON is not an object")
        return data, result
