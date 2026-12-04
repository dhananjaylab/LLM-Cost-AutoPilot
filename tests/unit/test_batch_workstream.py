"""Workstream C — Batch API verification: replay, state machine, clients' parsing."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from llm_autopilot_core.batch.replay import (
    PendingCall,
    ReplayDivergenceError,
    ReplaySender,
)
from llm_autopilot_core.batch.store import InMemoryStore
from llm_autopilot_core.batch.types import BatchRequest, CallResult, CallSpec
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.registry import MODEL_REGISTRY, compute_cost
from llm_autopilot_core.routing import (
    CostBaselineConfig,
    RoutingConfig,
    TierRoute,
    VerificationRoutingConfig,
)
from llm_autopilot_core.schemas import ComplexityTier, Provider, VerificationStatus
from llm_autopilot_core.verification.replay_verify import run_verification
from llm_autopilot_worker.tasks import batch as engine

HAIKU = MODEL_REGISTRY["anthropic/claude-haiku-4-5"]
SONNET = MODEL_REGISTRY["anthropic/claude-sonnet-5-5"]


def _cfg() -> RoutingConfig:
    return RoutingConfig(
        version="1",
        tiers={
            ComplexityTier.SIMPLE: TierRoute(
                description="", models=["groq/llama-3.3-70b-versatile"], max_latency_ms=3000
            ),
            ComplexityTier.MODERATE: TierRoute(
                description="", models=["openai/gpt-4o-mini"], max_latency_ms=5000
            ),
            ComplexityTier.COMPLEX: TierRoute(
                description="", models=["anthropic/claude-sonnet-5-5"], max_latency_ms=15000
            ),
        },
        verification=VerificationRoutingConfig(
            judge_model="anthropic/claude-haiku-4-5", judge_max_tokens=512
        ),
        cost_baseline=CostBaselineConfig(model="openai/gpt-4o"),
    )


def _rec(spec: CallSpec, content: str, *, batched: bool = True, ok: bool = True) -> dict:
    r = CallResult(
        content=content,
        input_tokens=1000,
        output_tokens=100,
        batched=batched,
        ok=ok,
        error=None if ok else "boom",
    )
    return {"spec_hash": spec.spec_hash(), "result": r.__dict__}


class TestBatchDiscount:
    def test_batch_is_half_price(self) -> None:
        std = compute_cost(HAIKU, 1000, 100)
        assert compute_cost(HAIKU, 1000, 100, batch=True) == pytest.approx(std * 0.5)


class TestReplaySender:
    async def test_pending_then_replay(self) -> None:
        with pytest.raises(PendingCall) as ei:
            await ReplaySender([])("hi", HAIKU, max_tokens=8, temperature=0.0)
        spec = ei.value.spec
        assert spec.index == 0
        assert spec.queue_key == "anthropic/claude-haiku-4-5"
        resp = await ReplaySender([_rec(spec, "hello")])("hi", HAIKU, max_tokens=8, temperature=0.0)
        assert resp.content == "hello"
        assert resp.cost_usd == pytest.approx(compute_cost(HAIKU, 1000, 100, batch=True))

    async def test_divergence_detected(self) -> None:
        with pytest.raises(PendingCall) as ei:
            await ReplaySender([])("hi", HAIKU, max_tokens=8, temperature=0.0)
        with pytest.raises(ReplayDivergenceError):
            await ReplaySender([_rec(ei.value.spec, "x")])(
                "DIFFERENT", HAIKU, max_tokens=8, temperature=0.0
            )

    async def test_failed_record_raises_provider_error(self) -> None:
        with pytest.raises(PendingCall) as ei:
            await ReplaySender([])("hi", HAIKU, max_tokens=8, temperature=0.0)
        with pytest.raises(ProviderError):
            await ReplaySender([_rec(ei.value.spec, "", ok=False)])(
                "hi", HAIKU, max_tokens=8, temperature=0.0
            )


async def _drive(responder, **ctx):
    """Run verification to completion, answering each pending call; returns (outcome, calls)."""
    recorded: list[dict] = []
    calls: list[CallSpec] = []
    while True:
        try:
            out = await run_verification(
                routing_config=_cfg(),
                judge_model_key="anthropic/claude-haiku-4-5",
                default_threshold=0.75,
                send_fn=ReplaySender(recorded),
                request_id=str(uuid.uuid4()),
                classifier_confidence=0.5,
                **ctx,
            )
            return out, calls
        except PendingCall as pc:
            calls.append(pc.spec)
            recorded.append(_rec(pc.spec, responder(pc.spec)))


class TestRunVerification:
    async def test_classification_fail_escalates_via_second_call(self) -> None:
        def responder(spec: CallSpec) -> str:
            return "negative" if spec.model_id == "claude-haiku-4-5" else "corrected label"

        out, calls = await _drive(
            responder,
            prompt="Classify this sentiment: great product",
            original_response="positive",
            model_id="gpt-4o-mini",
            provider="openai",
            complexity_tier="moderate",
        )
        assert out.result.status == VerificationStatus.ESCALATED
        assert out.result.escalated_content == "corrected label"
        assert [c.model_id for c in calls] == ["claude-haiku-4-5", "claude-sonnet-5-5"]
        assert out.result.cost_delta_usd == pytest.approx(
            compute_cost(SONNET, 1000, 100, batch=True)
        )

    async def test_pairwise_loss_reuses_comparison_no_rerun(self) -> None:
        answers = iter(["better poem", "B", "A"])
        out, calls = await _drive(
            lambda s: next(answers),
            prompt="Write a poem about autumn",
            original_response="meh",
            model_id="llama-3.1-8b-instant",
            provider="groq",
            complexity_tier="simple",
        )
        assert out.result.status == VerificationStatus.ESCALATED
        assert len(calls) == 3  # comparison + two judge passes; no extra rerun
        assert out.result.escalated_content == "better poem"

    async def test_self_judge_makes_no_calls(self) -> None:
        out, calls = await _drive(
            lambda s: "",
            prompt="x",
            original_response="y",
            model_id="claude-haiku-4-5",
            provider="anthropic",
            complexity_tier="moderate",
        )
        assert out.result.status == VerificationStatus.SKIPPED
        assert calls == []

    async def test_complex_tier_failure_does_not_escalate(self) -> None:
        answers = iter(["comparison", "B", "A"])
        out, _ = await _drive(
            lambda s: next(answers),
            prompt="Analyze the tradeoffs",
            original_response="bad",
            model_id="claude-sonnet-4-6",
            provider="anthropic",
            complexity_tier="complex",
        )
        assert out.result.status == VerificationStatus.FAILED
        assert out.result.corrected_tier is None


# ── engine ────────────────────────────────────────────────────────────────────


class FakeBatchClient:
    provider = Provider.ANTHROPIC

    def __init__(self) -> None:
        self.submitted: list[list[BatchRequest]] = []
        self.answers: dict[str, str] = {}
        self.fail_ids: set[str] = set()

    async def submit(self, requests: list[BatchRequest]) -> str:
        self.submitted.append(requests)
        return f"batch_{len(self.submitted)}"

    async def poll(self, batch_id: str):  # type: ignore[no-untyped-def]
        reqs = self.submitted[int(batch_id.split("_")[1]) - 1]
        out = {}
        for r in reqs:
            if r.custom_id in self.fail_ids:
                continue  # missing => treated as failed
            text = "negative" if r.model_config.model_id == "claude-haiku-4-5" else "corrected"
            out[r.custom_id] = CallResult(
                content=text, input_tokens=1000, output_tokens=100, batched=True
            )
        return True, out


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    store, client = InMemoryStore(), FakeBatchClient()
    persisted = AsyncMock()
    monkeypatch.setattr(engine, "get_store", lambda: store)
    monkeypatch.setattr(
        engine, "get_batch_client", lambda p: client if p == Provider.ANTHROPIC else None
    )
    monkeypatch.setattr(
        "llm_autopilot_core.batch.clients.get_batch_client",
        lambda p: client if p == Provider.ANTHROPIC else None,
    )
    monkeypatch.setattr(engine, "refresh_routing_config_from_db", AsyncMock(return_value=_cfg()))
    monkeypatch.setattr(engine, "_persist_verification", persisted)
    monkeypatch.setattr(engine, "_write_back_escalated_response", AsyncMock())
    monkeypatch.setattr(
        engine,
        "get_settings",
        lambda: SimpleNamespace(
            escalation_quality_threshold=0.75,
            batch_max_items=1000,
            batch_flush_max_wait_seconds=0,
            batch_max_age_hours=26,
            redis_url="",
            batch_job_ttl_seconds=3600,
        ),
    )
    return SimpleNamespace(store=store, client=client, persisted=persisted)


_CTX = {
    "prompt": "Classify this sentiment: great product",
    "original_response": "positive",
    "model_id": "gpt-4o-mini",
    "provider": "openai",
    "complexity_tier": "moderate",
    "classifier_confidence": 0.5,
    "cache_key": "cache:k",
}


class TestEngine:
    async def test_full_lifecycle_two_batches(self, env) -> None:
        rid = str(uuid.uuid4())
        assert await engine.start_batched_verification(request_id=rid, **_CTX) == "queued"
        assert env.store.queue_len("anthropic/claude-haiku-4-5") == 1

        assert (await engine.flush_once(env.store))["items"] == 1  # judge batch
        await engine.poll_once(env.store)  # -> queues escalation
        assert env.store.queue_len("anthropic/claude-sonnet-5-5") == 1
        await engine.flush_once(env.store)  # escalation batch
        await engine.poll_once(env.store)  # -> finalize

        env.persisted.assert_awaited_once()
        result = env.persisted.await_args.args[0]
        assert result.status == VerificationStatus.ESCALATED
        assert result.escalated_content == "corrected"
        assert result.cost_delta_usd == pytest.approx(compute_cost(SONNET, 1000, 100, batch=True))
        assert env.store.get_job(rid) is None
        assert env.store.open_batches() == []

    async def test_poll_is_idempotent(self, env) -> None:
        rid = str(uuid.uuid4())
        await engine.start_batched_verification(request_id=rid, **_CTX)
        await engine.flush_once(env.store)
        env.store.open.add("batch_1")  # simulate a duplicate poll of the same batch
        await engine.poll_once(env.store)
        await engine.poll_once(env.store)
        assert len(env.store.get_job(rid)["results"]) == 1

    async def test_failed_batch_item_falls_back_inline(self, env, monkeypatch) -> None:
        sync = AsyncMock(
            return_value=SimpleNamespace(
                content="negative",
                input_tokens=10,
                output_tokens=2,
                cached_input_tokens=0,
                cache_write_tokens=0,
            )
        )
        monkeypatch.setattr(engine, "send_request", sync)
        rid = str(uuid.uuid4())
        await engine.start_batched_verification(request_id=rid, **_CTX)
        env.client.fail_ids = {f"{rid}_0"}
        await engine.flush_once(env.store)
        await engine.poll_once(env.store)
        sync.assert_awaited_once()
        assert env.store.get_job(rid)["results"][0]["result"]["batched"] is False

    async def test_no_batchable_provider_completes_inline(self, env, monkeypatch) -> None:
        monkeypatch.setattr("llm_autopilot_worker.tasks.batch.is_batchable", lambda m: False)
        sync = AsyncMock(
            return_value=SimpleNamespace(
                content="negative",
                input_tokens=10,
                output_tokens=2,
                cached_input_tokens=0,
                cache_write_tokens=0,
            )
        )
        monkeypatch.setattr(engine, "send_request", sync)
        status = await engine.start_batched_verification(request_id=str(uuid.uuid4()), **_CTX)
        assert status == "done"
        env.persisted.assert_awaited_once()
        assert env.client.submitted == []

    async def test_submit_failure_requeues_then_falls_back(self, env, monkeypatch) -> None:
        env.client.submit = AsyncMock(side_effect=RuntimeError("api down"))  # type: ignore[method-assign]
        monkeypatch.setattr(
            engine,
            "send_request",
            AsyncMock(
                return_value=SimpleNamespace(
                    content="negative",
                    input_tokens=1,
                    output_tokens=1,
                    cached_input_tokens=0,
                    cache_write_tokens=0,
                )
            ),
        )
        rid = str(uuid.uuid4())
        await engine.start_batched_verification(request_id=rid, **_CTX)
        await engine.flush_once(env.store)
        assert env.store.queue_len("anthropic/claude-haiku-4-5") == 1  # re-queued, attempt 1
        await engine.flush_once(env.store)
        await engine.flush_once(env.store)  # attempt 3 -> inline fallback, job advances
        assert env.store.queue_len("anthropic/claude-haiku-4-5") == 0
