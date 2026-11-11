"""Deterministic stand-ins for the external models, so unit and integration tests need no network."""

import hashlib
import math
import re
from types import SimpleNamespace

from llm import ChatResult

_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class FakeDense:
    """Bag-of-words hashed into `dim` buckets and L2-normalised: shared words -> similar vectors."""

    def __init__(self, dim: int = 1536):
        self.dim = dim
        self.model = f"fake-dense-{dim}"
        self.last_tokens = 0
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in _words(text):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        self.last_tokens = sum(len(_words(t)) for t in texts)
        return out


class FakeReranker:
    """Fixed scores by text, or the share of query words found in the text."""

    def __init__(self, scores: dict[str, float] | None = None):
        self.scores = scores
        self.calls = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        if self.scores is not None:
            return [self.scores.get(t, 0.0) for t in texts]
        q = set(_words(query))
        return [len(q & set(_words(t))) / (len(q) or 1) for t in texts]


class FakeLLM:
    """Returns queued replies in order; an Exception in the queue is raised instead."""

    def __init__(self, replies: list | None = None):
        self.replies = list(replies or [])
        self.calls: list[dict] = []

    def chat(self, model, messages, max_tokens=600) -> ChatResult:
        self.calls.append({"model": model, "messages": messages, "max_tokens": max_tokens})
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(content=reply, prompt_tokens=10, completion_tokens=5)

    def json_call(self, model, messages, max_tokens=400):
        import json
        result = self.chat(model, messages, max_tokens)
        return json.loads(result.content), result


class FakeCache:
    def __init__(self):
        self.data: dict[tuple[str, str], list[float]] = {}

    def get_many(self, model, keys):
        return {k: self.data[(model, k)] for k in keys if (model, k) in self.data}

    def put_many(self, model, items):
        for k, v in items.items():
            self.data[(model, k)] = v


def fake_openai_embeddings(dim: int = 4):
    """A fake OpenAI client whose embeddings.create records each call's inputs."""
    calls: list[list[str]] = []

    def create(model, input):
        calls.append(list(input))
        data = [SimpleNamespace(embedding=[float(len(t))] * dim, index=i) for i, t in enumerate(input)]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=len(input)))

    return SimpleNamespace(embeddings=SimpleNamespace(create=create)), calls


class FakeSparse:
    """Sparse vectors from hashed words (no model download); enough for unit tests."""

    def _vec(self, text):
        from embeddings import Sparse
        counts: dict[int, float] = {}
        for word in _words(text):
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % 100_000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return Sparse(sorted(counts), [counts[i] for i in sorted(counts)])

    def embed(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeStore:
    """Returns fixed hit lists and records the filters it was searched with."""

    def __init__(self, dense_hits=(), sparse_hits=()):
        self.dense_hits = list(dense_hits)
        self.sparse_hits = list(sparse_hits)
        self.dense_calls: list = []
        self.sparse_calls: list = []

    def search_dense(self, vector, flt, limit):
        self.dense_calls.append(flt)
        return self.dense_hits[:limit]

    def search_sparse(self, sparse, flt, limit):
        self.sparse_calls.append(flt)
        return self.sparse_hits[:limit]
