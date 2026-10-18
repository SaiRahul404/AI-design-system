"""The cache layers, in plain Redis so every step is visible.

Redis keys:
  cache:exact:<id>   JSON entry {question, answer, primary_topic, topics}, expires after TTL   (layer 1)
  cache:vec:<id>     JSON {question, vector} for the semantic search, same TTL                (layer 2)
  cache:vec_ids      SET of ids that have a vector (the "index" the semantic search scans)
  cache:tag:<topic>  SET of ids whose answer used that KB topic                            (layer 3)
  cache:stats        HASH of counters (exact_hits, semantic_hits, misses, invalidated_entries, errors)

<id> = sha256 of the normalized question, so "What is X?" and "  what is x " share one entry.
"""

import hashlib
import json
import re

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
