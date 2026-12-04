"""Celery-facing Batch API task module."""

from typing import Any

from llm_autopilot_core.batch.store import JobStore
from llm_autopilot_core.tasks import batch as _batch

get_store = _batch.get_store
_sync_call = _batch._sync_call
_record = _batch._record
_finalize = _batch._finalize
_resolve_pending_inline = _batch._resolve_pending_inline
flush_batches = _batch.flush_batches
poll_batches = _batch.poll_batches

get_settings = _batch.get_settings
get_batch_client = _batch.get_batch_client
is_batchable = _batch.is_batchable
refresh_routing_config_from_db = _batch.refresh_routing_config_from_db
send_request = _batch.send_request
_persist_verification = _batch._persist_verification
_write_back_escalated_response = _batch._write_back_escalated_response


def _sync_core_globals() -> None:
    _batch.get_store = get_store
    _batch.get_settings = get_settings
    _batch.get_batch_client = get_batch_client
    _batch.is_batchable = is_batchable
    _batch.refresh_routing_config_from_db = refresh_routing_config_from_db
    _batch.send_request = send_request
    _batch._persist_verification = _persist_verification
    _batch._write_back_escalated_response = _write_back_escalated_response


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
    _sync_core_globals()
    return await _batch.start_batched_verification(
        request_id=request_id,
        prompt=prompt,
        original_response=original_response,
        model_id=model_id,
        provider=provider,
        complexity_tier=complexity_tier,
        classifier_confidence=classifier_confidence,
        cache_key=cache_key,
    )


async def advance_job(store: JobStore, job: dict[str, Any]) -> str:
    _sync_core_globals()
    return await _batch.advance_job(store, job)


async def flush_once(store: JobStore, *, now: float | None = None) -> dict[str, int]:
    _sync_core_globals()
    return await _batch.flush_once(store, now=now)


async def poll_once(store: JobStore, *, now: float | None = None) -> dict[str, int]:
    _sync_core_globals()
    return await _batch.poll_once(store, now=now)
