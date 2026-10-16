"""Peek inside the queue: what's waiting, what's in progress, what's dead-lettered.

Run: .venv\\Scripts\\python queue_status.py
"""

from jobs import DLQ_STREAM, GROUP, STREAM, ensure_group, get_redis, queue_stats

r = get_redis()
ensure_group(r)
stats = queue_stats(r)
group = next((g for g in r.xinfo_groups(STREAM) if g["name"] == GROUP), {})

print(f"events ever published     : {stats['stream_length']}")
print(f"waiting (not yet picked)  : {group.get('lag', '?')}")
print(f"in progress (not acked)   : {stats['pending']}")
print(f"dead-lettered             : {stats['dlq_length']}")
for consumer in r.xinfo_consumers(STREAM, GROUP):
    print(f"  worker {consumer['name']:<6} holding {consumer['pending']} job(s), idle {consumer['idle'] / 1000:.0f}s")

if stats["dlq_length"]:
    print("\nlast dead-lettered jobs:")
    for _id, fields in r.xrevrange(DLQ_STREAM, count=5):
        print(f"  {fields['job_id'][:8]}  attempts={fields['attempts']}  {fields['error']}")
