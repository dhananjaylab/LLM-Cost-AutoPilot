"""
Workstream C — Batch API execution for async verification/escalation.

Judge and escalation calls are overhead nobody is waiting on, so they go
through provider Batch APIs (50% off; usually minutes, worst case 24h).

Lifecycle of one verification job (state in Redis, see batch/store.py):
  start_batched_verification -> advance_job runs the verification logic under
  ReplaySender; the first call without a recorded result raises PendingCall:
    * batchable model  -> queued; flush_batches submits it; poll_batches
      records the result and calls advance_job again (replay from the top)
    * anything else    -> executed inline immediately, then replay continues
  When the logic completes, the Verification row is persisted once, the
  semantic cache is corrected (if escalated), and the job is deleted.

Failure policy: a failed/expired batch item gets ONE inline retry. A failed
escalation call -> FAILED verification (same as the inline path); a failed
judge call -> job dropped, outcome="error" metric (inline path would Celery-retry).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from typing import Any

import redis
import structlog
from llm_autopilot_core.batch.clients import get_batch_client, is_batchable
from llm_autopilot_core.batch.replay import (
    PendingCall,
    ReplaySender,
    find_model,
)
from llm_autopilot_core.batch.store import JobStore, RedisStore
from llm_autopilot_core.batch.types import BatchRequest, CallResult, CallSpec
from llm_autopilot_core.config import get_settings
from llm_autopilot_core.metrics import (
    batch_items_total,
    batch_jobs_total,
    batch_queue_depth,
    batch_savings_usd_total,
    escalations_total,
    verifications_total,
)
from llm_autopilot_core.metrics import quality_score as quality_score_metric
from llm_autopilot_core.providers.dispatcher import send_request
from llm_autopilot_core.registry import compute_cost
from llm_autopilot_core.routing import (
    RoutingConfig,
    refresh_routing_config_from_db,
    select_model_for_tier,
)
from llm_autopilot_core.schemas import ComplexityTier, Provider, VerificationStatus
from llm_autopilot_core.verification.replay_verify import VerificationOutcome, run_verification
from llm_autopilot_worker.main import celery_app
from llm_autopilot_worker.tasks.verification import (
    _persist_verification,
    _write_back_escalated_response,
)

logger = structlog.get_logger(__name__)
_MAX_SUBMIT_ATTEMPTS = 3

__all__ = [
    "get_settings",
    "get_batch_client",
    "is_batchable",
    "refresh_routing_config_from_db",
    "send_request",
    "_persist_verification",
    "_write_back_escalated_response",
    "get_store",
    "advance_job",
    "start_batched_verification",
    "flush_once",
    "poll_once",
    "flush_batches",
    "poll_batches",
]


def get_store() -> JobStore:
    s = get_settings()
    client = redis.Redis.from_url(s.redis_url, decode_responses=True)
    return RedisStore(client, s.batch_job_ttl_seconds)


# ── inline fallback ───────────────────────────────────────────────────────────


async def _sync_call(spec: CallSpec) -> CallResult:
    model_config = find_model(spec.provider, spec.model_id)
    if model_config is None:
        return CallResult(ok=False, error=f"unknown model {spec.queue_key}")
    try:
        r = await send_request(
            spec.to_messages(),
            model_config,
            max_tokens=spec.max_tokens,
            temperature=spec.temperature,
        )
    except Exception as exc:  # noqa: BLE001 — recorded, replay re-raises as ProviderError
        return CallResult(ok=False, error=str(exc))
    return CallResult(
        content=r.content,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        cached_input_tokens=r.cached_input_tokens,
        cache_write_tokens=r.cache_write_tokens,
    )


def _record(job: dict[str, Any], spec: CallSpec, result: CallResult) -> None:
    job["results"].append({"spec_hash": spec.spec_hash(), "result": asdict(result)})
    job["pending"] = None


# ── core state machine ────────────────────────────────────────────────────────


async def _finalize(job: dict[str, Any], outcome: VerificationOutcome) -> None:
    r, ctx = outcome.result, job["ctx"]
    await _persist_verification(r)
    verifications_total.labels(status=r.status.value).inc()
    if r.status != VerificationStatus.SKIPPED:
        quality_score_metric.labels(
            complexity_tier=ctx["complexity_tier"], model_id=ctx["model_id"]
        ).observe(r.quality_score)
    if r.status == VerificationStatus.ESCALATED:
        escalations_total.labels(
            original_model=ctx["model_id"],
            escalated_model=r.escalated_model_id or "unknown",
            reason="quality_gap",
        ).inc()
        if ctx.get("cache_key") and r.escalated_content:
            await _write_back_escalated_response(
                cache_key=ctx["cache_key"],
                escalated_content=r.escalated_content,
                escalated_model_id=r.escalated_model_id,
                escalated_provider=outcome.escalated_provider,
                classifier_confidence=ctx["classifier_confidence"],
                request_id=job["request_id"],
            )


async def advance_job(store: JobStore, job: dict[str, Any]) -> str:
    """Run until the job finishes ("done"), parks on a batch ("queued"), or dies ("error")."""
    rid, ctx, frozen = job["request_id"], job["ctx"], job["frozen"]
    routing_config = RoutingConfig.model_validate(frozen["routing_config"])
    default_threshold = get_settings().escalation_quality_threshold
    while True:
        try:
            outcome = await run_verification(
                request_id=rid,
                prompt=ctx["prompt"],
                original_response=ctx["original_response"],
                model_id=ctx["model_id"],
                provider=ctx["provider"],
                complexity_tier=ctx["complexity_tier"],
                classifier_confidence=ctx["classifier_confidence"],
                routing_config=routing_config,
                judge_model_key=frozen["judge_model_key"],
                default_threshold=default_threshold,
                send_fn=ReplaySender(job["results"]),
            )
        except PendingCall as pc:
            spec = pc.spec
            model_config = find_model(spec.provider, spec.model_id)
            if model_config is not None and is_batchable(model_config):
                cid = f"{rid}_{spec.index}"
                now = time.time()
                job["pending"] = {
                    "custom_id": cid,
                    "spec": spec.to_dict(),
                    "queued_at": now,
                    "batch_id": None,
                    "attempts": 0,
                }
                store.save_job(job)
                store.enqueue(spec.queue_key, cid, now)
                return "queued"
            _record(job, spec, await _sync_call(spec))  # non-batchable: run inline
            continue
        except Exception as exc:  # noqa: BLE001 — drop the job, never wedge the queue
            logger.error("batch_job_error", request_id=rid, error=str(exc), exc_info=True)
            batch_jobs_total.labels(outcome="error").inc()
            store.delete_job(rid)
            return "error"
        await _finalize(job, outcome)
        batch_jobs_total.labels(outcome="done").inc()
        store.delete_job(rid)
        return "done"


async def start_batched_verification(
    *,
    request_id: str,
    prompt: str,
    original_response: str,
    model_id: str,
    provider: str,
    complexity_tier: str,
    classifier_confidence: float,
    cache_key: str | None = None,
) -> str:
    routing_config = await refresh_routing_config_from_db()
    # Freeze every non-deterministic choice (breaker-dependent model selection)
    # so replays always build identical calls: pin COMPLEX to one model.
    d = select_model_for_tier(ComplexityTier.COMPLEX, 1.0, routing_config)
    complex_key = f"{d.selected_provider.value}/{d.selected_model_id}"
    frozen_cfg = routing_config.model_copy(deep=True)
    frozen_cfg.tiers[ComplexityTier.COMPLEX] = frozen_cfg.tiers[ComplexityTier.COMPLEX].model_copy(
        update={"models": [complex_key]}
    )
    job: dict[str, Any] = {
        "request_id": request_id,
        "created_at": time.time(),
        "ctx": {
            "prompt": prompt,
            "original_response": original_response,
            "model_id": model_id,
            "provider": provider,
            "complexity_tier": complexity_tier,
            "classifier_confidence": classifier_confidence,
            "cache_key": cache_key,
        },
        "frozen": {
            "routing_config": frozen_cfg.model_dump(mode="json"),
            "judge_model_key": routing_config.verification.judge_model,
        },
        "results": [],
        "pending": None,
    }
    return await advance_job(get_store(), job)


# ── flush: queue -> provider batch ────────────────────────────────────────────


async def _resolve_pending_inline(store: JobStore, job: dict[str, Any]) -> None:
    spec = CallSpec.from_dict(job["pending"]["spec"])
    batch_items_total.labels(provider=spec.provider, outcome="fallback_sync").inc()
    _record(job, spec, await _sync_call(spec))
    await advance_job(store, job)


async def flush_once(store: JobStore, *, now: float | None = None) -> dict[str, int]:
    s, now = get_settings(), now or time.time()
    stats = {"batches": 0, "items": 0}
    for qkey in store.queue_keys():
        depth = store.queue_len(qkey)
        batch_queue_depth.labels(queue=qkey).set(depth)
        if depth == 0:
            continue
        oldest = store.oldest_score(qkey) or now
        if depth < s.batch_max_items and now - oldest < s.batch_flush_max_wait_seconds:
            continue
        provider_s, model_id = qkey.split("/", 1)
        model_config, client = (
            find_model(provider_s, model_id),
            get_batch_client(Provider(provider_s)),
        )
        live: list[tuple[str, dict[str, Any]]] = []
        for cid in store.pop_queue(qkey, s.batch_max_items):
            job = store.get_job(cid.rsplit("_", 1)[0])
            if job and job.get("pending") and job["pending"]["custom_id"] == cid:
                live.append((cid, job))
        if not live or model_config is None or client is None:
            continue
        reqs = [
            BatchRequest(
                cid,
                model_config,
                CallSpec.from_dict(j["pending"]["spec"]).to_messages(),
                j["pending"]["spec"]["max_tokens"],
                j["pending"]["spec"]["temperature"],
            )
            for cid, j in live
        ]
        try:
            bid = await client.submit(reqs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("batch_submit_failed", queue=qkey, error=str(exc))
            for cid, job in live:
                job["pending"]["attempts"] += 1
                if job["pending"]["attempts"] >= _MAX_SUBMIT_ATTEMPTS:
                    await _resolve_pending_inline(store, job)
                else:
                    store.save_job(job)
                    store.enqueue(qkey, cid, now)
            continue
        store.save_batch(
            {
                "id": bid,
                "provider": provider_s,
                "model_id": model_id,
                "custom_ids": [c for c, _ in live],
                "submitted_at": now,
            }
        )
        store.add_open(bid)
        for _, job in live:
            job["pending"]["batch_id"] = bid
            store.save_job(job)
        batch_items_total.labels(provider=provider_s, outcome="submitted").inc(len(live))
        stats["batches"] += 1
        stats["items"] += len(live)
        logger.info("batch_submitted", batch_id=bid, queue=qkey, items=len(live))
    return stats


# ── poll: provider batch -> advance jobs ──────────────────────────────────────


async def poll_once(store: JobStore, *, now: float | None = None) -> dict[str, int]:
    s, now = get_settings(), now or time.time()
    stats = {"finished": 0, "advanced": 0}
    for bid in store.open_batches():
        rec = store.get_batch(bid)
        if rec is None:  # TTL'd away
            store.remove_open(bid)
            continue
        client = get_batch_client(Provider(rec["provider"]))
        if client is None:
            continue
        try:
            done, results = await client.poll(bid)
        except Exception as exc:  # noqa: BLE001 — transient; retry next tick
            logger.warning("batch_poll_failed", batch_id=bid, error=str(exc))
            continue
        if not done and now - rec["submitted_at"] > s.batch_max_age_hours * 3600:
            done, results = True, {}  # provider SLA blown: fail items over to inline
        if not done:
            continue
        model_config = find_model(rec["provider"], rec["model_id"])
        for cid in rec["custom_ids"]:
            job = store.get_job(cid.rsplit("_", 1)[0])
            # Idempotency: only apply if this exact call is still the job's pending one.
            if not job or not job.get("pending") or job["pending"]["custom_id"] != cid:
                continue
            res = results.get(cid) or CallResult(ok=False, error="missing from batch results")
            if res.ok:
                spec = CallSpec.from_dict(job["pending"]["spec"])
                _record(job, spec, res)
                if model_config is not None:
                    std = compute_cost(
                        model_config,
                        res.input_tokens,
                        res.output_tokens,
                        res.cached_input_tokens,
                        res.cache_write_tokens,
                    )
                    batch_savings_usd_total.labels(provider=rec["provider"]).inc(std * 0.5)
                batch_items_total.labels(provider=rec["provider"], outcome="succeeded").inc()
                await advance_job(store, job)
            else:
                batch_items_total.labels(provider=rec["provider"], outcome="failed").inc()
                await _resolve_pending_inline(store, job)
            stats["advanced"] += 1
        store.remove_open(bid)
        store.delete_batch(bid)
        stats["finished"] += 1
        logger.info("batch_finished", batch_id=bid, items=len(rec["custom_ids"]))
    return stats


# ── celery entrypoints (beat, every 60s) ──────────────────────────────────────


def _locked(name: str, coro_fn: Any) -> dict[str, int]:
    store = get_store()
    if not store.acquire_lock(name, ttl=240):
        return {"skipped": 1}
    try:
        return asyncio.run(coro_fn(store))  # type: ignore[no-any-return]
    finally:
        store.release_lock(name)


@celery_app.task(name="llm_autopilot_worker.tasks.batch.flush_batches", queue="verification")
def flush_batches() -> dict[str, int]:
    return _locked("flush", flush_once)


@celery_app.task(name="llm_autopilot_worker.tasks.batch.poll_batches", queue="verification")
def poll_batches() -> dict[str, int]:
    return _locked("poll", poll_once)
