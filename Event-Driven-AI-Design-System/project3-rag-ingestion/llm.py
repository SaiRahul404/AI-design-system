"""Chat model client: the one place that talks to the LiteLLM proxy.

Used for two things:
  * answer_from_context -> the synchronous /ask endpoint (someone is watching the screen)
  * one_line_summary    -> the "summary" add-on stage (fan-out consumer)
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv

NOT_YET = "I don't have that in the documents yet."

ANSWER_PROMPT = (
    "You answer questions about a company's internal documents. Use ONLY the numbered context passages. "
    "Answer in one to three sentences. Then, on a last line of its own, write 'Used: ' followed by the numbers "
    "of the passages that contain the answer, for example 'Used: 2' or 'Used: 1, 3'. "
    "If the answer is not in the context, reply exactly: " + NOT_YET
)
USED_LINE = re.compile(r"^\s*used:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
SUMMARY_PROMPT = "Summarize this document in one short sentence (at most 20 words)."


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 30.0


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


def _chat(system: str, user: str, max_tokens: int, settings: Settings | None, client) -> str:
    settings = settings or get_settings()
    # max_retries=0: the SDK would otherwise silently retry. Retries happen only where the
    # architecture puts them (the pipeline's worker plumbing).
    client = client or openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=0)
    response = client.chat.completions.create(
        model=settings.model,
        max_tokens=max_tokens,
        timeout=settings.timeout_s,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return response.choices[0].message.content.strip()


def answer_from_context(question: str, chunks: list[str], settings: Settings | None = None,
                        client=None) -> tuple[str, list[int]]:
    """The answer, plus the (1-based) numbers of the passages the model says it used."""
    context = "\n\n".join(f"[{i}] {chunk}" for i, chunk in enumerate(chunks, start=1))
    reply = _chat(ANSWER_PROMPT, f"Context:\n{context}\n\nQuestion: {question}", 300, settings, client)
    used = []
    for match in USED_LINE.finditer(reply):
        for number in map(int, re.findall(r"\d+", match.group(1))):
            if 1 <= number <= len(chunks) and number not in used:
                used.append(number)
    return USED_LINE.sub("", reply).strip(), used


def one_line_summary(text: str, settings: Settings | None = None, client=None) -> str:
    return _chat(SUMMARY_PROMPT, text, 60, settings, client)


# Errors that will fail again no matter how often we retry (bad key, bad request, unknown model).
NON_RETRYABLE = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.BadRequestError,
    openai.NotFoundError,
)


def is_retryable(exc: Exception) -> bool:
    return not isinstance(exc, NON_RETRYABLE)
