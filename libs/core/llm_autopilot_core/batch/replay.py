"""
Resumable execution via replay.

verification/scoring.py already takes an injectable `send_fn`. ReplaySender is
a send_fn that serves recorded results in call order and raises PendingCall at
the first call that has no result yet. The caller queues that call to a Batch
API, and when the result lands re-runs the SAME code from the top — recorded
calls replay instantly. No scoring logic is duplicated or modified.

Replay only works if the code path is deterministic given the recorded
results; each call's spec_hash is checked on replay to catch divergence.
"""

from __future__ import annotations

from typing import Any

from llm_autopilot_core.batch.types import CallResult, CallSpec
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.registry import MODEL_REGISTRY, compute_cost
from llm_autopilot_core.schemas import Message, ModelConfig, ProviderResponse


class PendingCall(Exception):  # noqa: N818 — control-flow signal, not an error
    def __init__(self, spec: CallSpec) -> None:
        self.spec = spec
        super().__init__(f"pending call #{spec.index} -> {spec.queue_key}")


class ReplayDivergenceError(Exception):
    pass


def find_model(provider: str, model_id: str) -> ModelConfig | None:
    for m in MODEL_REGISTRY.values():
        if m.provider.value == provider and m.model_id == model_id:
            return m
    return None


class ReplaySender:
    def __init__(self, recorded: list[dict[str, Any]]) -> None:
        self._recorded = recorded
        self._i = 0

    async def __call__(
        self,
        prompt: str | list[Message],
        model_config: ModelConfig,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> ProviderResponse:
        messages = [Message(role="user", content=prompt)] if isinstance(prompt, str) else prompt
        spec = CallSpec(
            index=self._i,
            provider=model_config.provider.value,
            model_id=model_config.model_id,
            messages=[{"role": m.role, "content": m.content, "cache": m.cache} for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if self._i >= len(self._recorded):
            raise PendingCall(spec)
        rec = self._recorded[self._i]
        if rec["spec_hash"] != spec.spec_hash():
            raise ReplayDivergenceError(
                f"call #{self._i} diverged on replay (recorded {rec['spec_hash']}, "
                f"now {spec.spec_hash()})"
            )
        self._i += 1
        r = CallResult(**rec["result"])
        if not r.ok:
            raise ProviderError(
                model_config.provider.value, model_config.model_id, r.error or "call failed"
            )
        cost = compute_cost(
            model_config,
            r.input_tokens,
            r.output_tokens,
            cached_input_tokens=r.cached_input_tokens,
            cache_write_tokens=r.cache_write_tokens,
            batch=r.batched,
        )
        return ProviderResponse(
            content=r.content,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            cached_input_tokens=r.cached_input_tokens,
            cache_write_tokens=r.cache_write_tokens,
            latency_ms=0.0,
            cost_usd=cost,
            model_id=model_config.model_id,
            provider=model_config.provider,
        )
