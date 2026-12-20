"""Hotfix — Sonnet 5.5 rejects sampling params and thinks by default."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from llm_autopilot_core.batch.clients import AnthropicBatchClient
from llm_autopilot_core.batch.types import BatchRequest
from llm_autopilot_core.config import get_settings
from llm_autopilot_core.providers.anthropic_adapter import model_request_params
from llm_autopilot_core.providers.dispatcher import _ADAPTERS
from llm_autopilot_core.registry import MODEL_REGISTRY, compute_cost
from llm_autopilot_core.schemas import Message, Provider

SONNET5 = MODEL_REGISTRY["anthropic/claude-sonnet-5-5"]
HAIKU = MODEL_REGISTRY["anthropic/claude-haiku-4-5"]


class TestModelRequestParams:
    def test_sonnet_5_5_sends_no_sampling_params(self) -> None:
        p = model_request_params(SONNET5, 0.7)
        assert "temperature" not in p
        assert "top_p" not in p
        assert p["thinking"] == {"type": "between_tools"}
        assert p["output_config"] == {"effort": "medium"}

    def test_haiku_still_gets_temperature_and_nothing_else(self) -> None:
        assert model_request_params(HAIKU, 0.0) == {"temperature": 0.0}

    def test_global_kill_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_SEND_SAMPLING_PARAMS", "false")
        get_settings.cache_clear()
        assert "temperature" not in model_request_params(HAIKU, 0.7)
        get_settings.cache_clear()

    def test_every_non_sampling_model_is_flagged(self) -> None:
        for key, m in MODEL_REGISTRY.items():
            if m.provider == Provider.ANTHROPIC and "5-5" in m.model_id:
                assert not m.supports_sampling_params, key


class TestAdapterAndBatchPayloads:
    async def test_adapter_has_no_temperature_kwarg_for_sonnet_5_5(self) -> None:
        captured: dict = {}

        async def _create(**kw: object) -> SimpleNamespace:
            captured.update(kw)
            return SimpleNamespace(
                id="m",
                content=[SimpleNamespace(type="text", text="ok")],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=_create)))
        adapter = _ADAPTERS[Provider.ANTHROPIC]
        with patch.object(adapter, "_get_client", return_value=client):
            await adapter.send(
                [Message(role="user", content="q")], SONNET5, max_tokens=64, temperature=0.7
            )
        assert "temperature" not in captured
        assert captured["extra_body"]["thinking"] == {"type": "between_tools"}

    async def test_batch_params_omit_temperature_for_sonnet_5_5(self) -> None:
        sent: dict = {}

        async def _create(requests: list) -> SimpleNamespace:  # type: ignore[type-arg]
            sent["reqs"] = requests
            return SimpleNamespace(id="b1")

        fake = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(create=_create)))

        class _Ctx:
            async def __aenter__(self) -> SimpleNamespace:
                return fake

            async def __aexit__(self, *a: object) -> None:
                return None

        c = AnthropicBatchClient()
        with patch.object(c, "_client", return_value=_Ctx()):
            await c.submit(
                [
                    BatchRequest("a_0", SONNET5, [Message(role="user", content="q")], 64, 0.7),
                    BatchRequest("b_0", HAIKU, [Message(role="user", content="q")], 64, 0.0),
                ]
            )
        s_params, h_params = (r["params"] for r in sent["reqs"])
        assert "temperature" not in s_params
        assert s_params["thinking"] == {"type": "between_tools"}
        assert h_params["temperature"] == 0.0
        assert "thinking" not in h_params


def test_sonnet_5_5_cache_read_is_ten_cents_per_mtok() -> None:
    assert SONNET5.cache_input_cost_per_token == pytest.approx(1e-7)
    assert compute_cost(SONNET5, 1_000_000, 0, cached_input_tokens=1_000_000) == pytest.approx(0.10)
