"""
Job/batch state store.

State lives in Redis (TTL'd), NOT Postgres: it contains raw prompts and
responses, and this project deliberately never persists prompt text in
Postgres (see models/requests.py). Enable Redis AOF so a restart doesn't drop
in-flight jobs.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

_P = "autopilot:batch"


class JobStore(Protocol):
    def get_job(self, rid: str) -> dict[str, Any] | None: ...
    def save_job(self, job: dict[str, Any]) -> None: ...
    def delete_job(self, rid: str) -> None: ...
    def enqueue(self, queue_key: str, custom_id: str, score: float) -> None: ...
    def queue_keys(self) -> list[str]: ...
    def queue_len(self, queue_key: str) -> int: ...
    def oldest_score(self, queue_key: str) -> float | None: ...
    def pop_queue(self, queue_key: str, n: int) -> list[str]: ...
    def save_batch(self, rec: dict[str, Any]) -> None: ...
    def get_batch(self, bid: str) -> dict[str, Any] | None: ...
    def delete_batch(self, bid: str) -> None: ...
    def add_open(self, bid: str) -> None: ...
    def open_batches(self) -> list[str]: ...
    def remove_open(self, bid: str) -> None: ...
    def acquire_lock(self, name: str, ttl: int) -> bool: ...
    def release_lock(self, name: str) -> None: ...


class RedisStore:
    def __init__(self, client: Any, ttl_seconds: int) -> None:
        self._r = client  # sync redis.Redis(decode_responses=True)
        self._ttl = ttl_seconds

    def get_job(self, rid: str) -> dict[str, Any] | None:
        raw = self._r.get(f"{_P}:job:{rid}")
        return json.loads(raw) if raw else None

    def save_job(self, job: dict[str, Any]) -> None:
        self._r.set(f"{_P}:job:{job['request_id']}", json.dumps(job), ex=self._ttl)

    def delete_job(self, rid: str) -> None:
        self._r.delete(f"{_P}:job:{rid}")

    def enqueue(self, queue_key: str, custom_id: str, score: float) -> None:
        self._r.zadd(f"{_P}:q:{queue_key}", {custom_id: score})
        self._r.sadd(f"{_P}:queues", queue_key)

    def queue_keys(self) -> list[str]:
        return sorted(self._r.smembers(f"{_P}:queues"))

    def queue_len(self, queue_key: str) -> int:
        return int(self._r.zcard(f"{_P}:q:{queue_key}"))

    def oldest_score(self, queue_key: str) -> float | None:
        head = self._r.zrange(f"{_P}:q:{queue_key}", 0, 0, withscores=True)
        return float(head[0][1]) if head else None

    def pop_queue(self, queue_key: str, n: int) -> list[str]:
        return [m for m, _ in self._r.zpopmin(f"{_P}:q:{queue_key}", n)]

    def save_batch(self, rec: dict[str, Any]) -> None:
        self._r.set(f"{_P}:b:{rec['id']}", json.dumps(rec), ex=self._ttl)

    def get_batch(self, bid: str) -> dict[str, Any] | None:
        raw = self._r.get(f"{_P}:b:{bid}")
        return json.loads(raw) if raw else None

    def delete_batch(self, bid: str) -> None:
        self._r.delete(f"{_P}:b:{bid}")

    def add_open(self, bid: str) -> None:
        self._r.sadd(f"{_P}:open", bid)

    def open_batches(self) -> list[str]:
        return sorted(self._r.smembers(f"{_P}:open"))

    def remove_open(self, bid: str) -> None:
        self._r.srem(f"{_P}:open", bid)

    def acquire_lock(self, name: str, ttl: int) -> bool:
        return bool(self._r.set(f"{_P}:lock:{name}", "1", nx=True, ex=ttl))

    def release_lock(self, name: str) -> None:
        self._r.delete(f"{_P}:lock:{name}")


class InMemoryStore:
    """Test double with the same surface as RedisStore."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.batches: dict[str, dict[str, Any]] = {}
        self.queues: dict[str, dict[str, float]] = {}
        self.open: set[str] = set()
        self.locks: set[str] = set()

    def get_job(self, rid):  # type: ignore[no-untyped-def]
        j = self.jobs.get(rid)
        return json.loads(json.dumps(j)) if j else None

    def save_job(self, job):  # type: ignore[no-untyped-def]
        self.jobs[job["request_id"]] = json.loads(json.dumps(job))

    def delete_job(self, rid):  # type: ignore[no-untyped-def]
        self.jobs.pop(rid, None)

    def enqueue(self, queue_key, custom_id, score):  # type: ignore[no-untyped-def]
        self.queues.setdefault(queue_key, {})[custom_id] = score

    def queue_keys(self):  # type: ignore[no-untyped-def]
        return sorted(self.queues)

    def queue_len(self, queue_key):  # type: ignore[no-untyped-def]
        return len(self.queues.get(queue_key, {}))

    def oldest_score(self, queue_key):  # type: ignore[no-untyped-def]
        q = self.queues.get(queue_key)
        return min(q.values()) if q else None

    def pop_queue(self, queue_key, n):  # type: ignore[no-untyped-def]
        q = self.queues.get(queue_key, {})
        ids = [c for c, _ in sorted(q.items(), key=lambda kv: kv[1])[:n]]
        for c in ids:
            del q[c]
        return ids

    def save_batch(self, rec):  # type: ignore[no-untyped-def]
        self.batches[rec["id"]] = json.loads(json.dumps(rec))

    def get_batch(self, bid):  # type: ignore[no-untyped-def]
        return self.batches.get(bid)

    def delete_batch(self, bid):  # type: ignore[no-untyped-def]
        self.batches.pop(bid, None)

    def add_open(self, bid):  # type: ignore[no-untyped-def]
        self.open.add(bid)

    def open_batches(self):  # type: ignore[no-untyped-def]
        return sorted(self.open)

    def remove_open(self, bid):  # type: ignore[no-untyped-def]
        self.open.discard(bid)

    def acquire_lock(self, name, ttl):  # type: ignore[no-untyped-def]
        if name in self.locks:
            return False
        self.locks.add(name)
        return True

    def release_lock(self, name):  # type: ignore[no-untyped-def]
        self.locks.discard(name)
