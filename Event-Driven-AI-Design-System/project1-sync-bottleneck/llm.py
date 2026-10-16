"""LLM client: one place that talks to the LiteLLM proxy.

This file is IDENTICAL in project1 and project2, so the only difference
between the two projects is the architecture around it.
"""

import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv

SYSTEM_PROMPT = "Summarize the user's text in one short sentence."


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 30.0
    max_tokens: int = 80
    chaos_failure_rate: float = 0.0
    chaos_extra_latency_ms: int = 0


class ChaosError(Exception):
    """A deliberately injected failure, standing in for a rate limit or outage."""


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
        chaos_failure_rate=float(os.getenv("CHAOS_FAILURE_RATE", "0")),
        chaos_extra_latency_ms=int(os.getenv("CHAOS_EXTRA_LATENCY_MS", "0")),
    )


def summarize(text: str, settings: Settings | None = None, client=None) -> str:
    settings = settings or get_settings()

    # Chaos switch: make the LLM slower / flakier on purpose for experiments.
    if settings.chaos_extra_latency_ms:
        time.sleep(settings.chaos_extra_latency_ms / 1000)
    if random.random() < settings.chaos_failure_rate:
        raise ChaosError("chaos: simulated LLM failure")

    # max_retries=0: the SDK would otherwise silently retry. We want every failure visible,
    # so retries happen only where the architecture puts them (project2 worker).
    client = client or openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=0)
    response = client.chat.completions.create(
        model=settings.model,
        max_tokens=settings.max_tokens,
        timeout=settings.timeout_s,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    return response.choices[0].message.content.strip()


# Errors that will fail again no matter how often we retry (bad key, bad request).
NON_RETRYABLE = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.BadRequestError,
    openai.NotFoundError,
)


def is_retryable(exc: Exception) -> bool:
    return not isinstance(exc, NON_RETRYABLE)
