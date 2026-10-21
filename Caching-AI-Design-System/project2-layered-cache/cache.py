"""The cache layers, in plain Redis so every step is visible.

Redis keys:
  cache:exact:<id>   JSON entry {question, answer, primary_topic, topics}, expires after TTL   (layer 1)
  cache:vec:<id>     JSON {question, vector} for the semantic search, same TTL                (layer 2)
  cache:vec_ids      SET of ids that have a vector (the "index" the semantic search scans)
  cache:tag:<topic>  SET of ids whose answer used that KB topic                            (layer 3)
  cache:lock:<id>    "I'm asking the LLM for this question right now" (stampede protection), auto-expires
  cache:stats        HASH of counters (exact_hits, semantic_hits, misses, coalesced, invalidated_entries, errors)

<id> = sha256 of the normalized question, so "What is X?" and "  what is x " share one entry.
"""

import hashlib
import json
import re
import time
import uuid

import numpy as np
import redis


def normalize(question: str) -> str:
    text = re.sub(r"\s+", " ", question.lower()).strip()
    return text.rstrip("?!.").strip()


def entry_id(question: str) -> str:
    return hashlib.sha256(normalize(question).encode("utf-8")).hexdigest()


# ---------- layer 1: exact match ----------

def exact_get(r: redis.Redis, question: str) -> dict | None:
    raw = r.get(f"cache:exact:{entry_id(question)}")
    return json.loads(raw) if raw else None


def store(r: redis.Redis, question: str, entry: dict, ttl_s: int, vector: list[float] | None = None) -> str:
    eid = entry_id(question)
    r.set(f"cache:exact:{eid}", json.dumps(entry), ex=ttl_s)  # EX = TTL: Redis deletes it for us
    if vector is not None:
        r.set(f"cache:vec:{eid}", json.dumps({"question": question, "vector": vector}), ex=ttl_s)
        r.sadd("cache:vec_ids", eid)
    for topic in entry["topics"]:
        r.sadd(f"cache:tag:{topic}", eid)  # remember which entries depend on which KB topic
    return eid


def record(r: redis.Redis, field: str) -> None:
    r.hincrby("cache:stats", field, 1)


# ---------- layer 2: semantic match ----------

def cosine(a: list[float], b: list[float]) -> float:
    """1.0 = same direction (same meaning), 0.0 = unrelated."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def semantic_get(r: redis.Redis, vector: list[float], threshold: float) -> tuple[dict, float] | None:
    """Compare against EVERY cached question vector (brute force) and return the best match if it's close enough."""
    best_id, best_score = None, -1.0
    for eid in r.smembers("cache:vec_ids"):
        raw = r.get(f"cache:vec:{eid}")
        if raw is None:  # expired via TTL: drop it from the index
            r.srem("cache:vec_ids", eid)
            continue
        score = cosine(vector, json.loads(raw)["vector"])
        if score > best_score:
            best_id, best_score = eid, score
    if best_id is None or best_score < threshold:
        return None
    raw = r.get(f"cache:exact:{best_id}")
    return (json.loads(raw), best_score) if raw else None


# ---------- layer 3: invalidation ----------

def invalidate_topic(r: redis.Redis, topic: str) -> int:
    """A KB topic changed: delete every cached answer that used it."""
    ids = r.smembers(f"cache:tag:{topic}")
    deleted = 0
    for eid in ids:
        deleted += r.delete(f"cache:exact:{eid}") > 0  # count only entries that hadn't already expired
        r.delete(f"cache:vec:{eid}")
        r.srem("cache:vec_ids", eid)
    if ids:
        # Remove only the ids we just handled: an entry tagged a moment ago by another request stays tagged.
        r.srem(f"cache:tag:{topic}", *ids)
    return deleted


# ---------- housekeeping ----------

def clear(r: redis.Redis) -> None:
    keys = list(r.scan_iter("cache:*"))
    if keys:
        r.delete(*keys)


STAT_FIELDS = ("exact_hits", "semantic_hits", "misses", "coalesced", "invalidated_entries", "errors")


def stats(r: redis.Redis) -> dict:
    counters = r.hgetall("cache:stats")
    result = {field: int(counters.get(field, 0)) for field in STAT_FIELDS}
    result["entries"] = sum(1 for _ in r.scan_iter("cache:exact:*"))
    return result


# ---------- stampede protection (single-flight across processes) ----------

def acquire_lock(r: redis.Redis, question: str, ttl_ms: int) -> str | None:
    """Try to become THE request that asks the LLM for this question. Returns a token, or None if taken.

    SET ... NX = only if nobody holds it; PX = auto-expire, so a crashed holder can't block forever.
    """
    token = uuid.uuid4().hex
    return token if r.set(f"cache:lock:{entry_id(question)}", token, nx=True, px=ttl_ms) else None


def release_lock(r: redis.Redis, question: str, token: str) -> None:
    """Release only our own lock (it may have expired and been taken by someone else meanwhile).

    Production code does this check-and-delete atomically with a small Lua script; get + delete is
    kept here for readability (the gap between them is tiny).
    """
    key = f"cache:lock:{entry_id(question)}"
    if r.get(key) == token:
        r.delete(key)


def wait_for_entry(r: redis.Redis, question: str, timeout_s: float, poll_s: float = 0.05) -> dict | None:
    """Someone else is asking the LLM: poll the exact cache until their answer appears, or give up.

    Stops early if the lock disappears without an answer (the holder's LLM call failed).
    """
    lock_key = f"cache:lock:{entry_id(question)}"
    # perf_counter, not monotonic: on Windows monotonic ticks every ~16 ms, so deadlines ended early.
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        entry = exact_get(r, question)
        if entry:
            return entry
        if not r.exists(lock_key):
            return exact_get(r, question)  # one last look: the holder stores first, then releases
        time.sleep(poll_s)
    return None
