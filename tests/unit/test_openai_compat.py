"""Workstream E — OpenAI-compatible /v1/chat/completions."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from httpx import ASGITransport, AsyncClient
from llm_autopilot_api.main import app
from llm_autopilot_core.config import get_settings
from llm_autopilot_core.openai_compat import (
    ChatCompletionsRequest,
    OpenAICompatError,
    to_completion_request,
)
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.routing import RoutingConfigError
from llm_autopilot_core.schemas import (
    CompletionResponse,
    ComplexityTier,
    Provider,
)

_PATH = "llm_autopilot_api.routers.openai_compat.handle_completion_request"


def _resp(**kw) -> CompletionResponse:  # type: ignore[no-untyped-def]
    base = {
        "id": uuid.uuid4(),
        "content": "Paris",
        "model_id": "gpt-4o-mini",
        "provider": Provider.OPENAI,
        "input_tokens": 12,
        "output_tokens": 3,
        "cost_usd": 0.0001,
        "latency_ms": 40.0,
        "complexity_tier": ComplexityTier.SIMPLE,
        "classifier_confidence": 0.93,
    }
    base.update(kw)
    return CompletionResponse(**base)


def _req(**kw) -> ChatCompletionsRequest:  # type: ignore[no-untyped-def]
    kw.setdefault("messages", [{"role": "user", "content": "hi"}])
    return ChatCompletionsRequest(**kw)


class TestTranslation:
    def test_basic_mapping_and_unknown_params_ignored(self) -> None:
        r = to_completion_request(
            _req(top_p=0.9, stop=["x"], seed=1, temperature=0.2, max_tokens=50)
        )
        assert r.max_tokens == 50
        assert r.temperature == 0.2
        assert r.force_tier is None

    def test_max_completion_tokens_wins(self) -> None:
        assert to_completion_request(_req(max_tokens=10, max_completion_tokens=99)).max_tokens == 99

    def test_content_parts_flattened_and_developer_role_mapped(self) -> None:
        r = to_completion_request(
            _req(
                messages=[
                    {"role": "developer", "content": "be terse"},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                    },
                ]
            )
        )
        assert [(m.role, m.content) for m in r.messages] == [("system", "be terse"), ("user", "ab")]

    def test_tier_alias_forces_tier_and_user_goes_to_metadata(self) -> None:
        r = to_completion_request(_req(model="autopilot-complex", user="u1"))
        assert r.force_tier == ComplexityTier.COMPLEX
        assert r.metadata == {"user": "u1"}

    def test_real_model_name_is_just_auto(self) -> None:
        assert to_completion_request(_req(model="gpt-4o")).force_tier is None

    @pytest.mark.parametrize(
        ("kw", "code"),
        [
            ({"stream": True}, "streaming_not_supported"),
            ({"n": 2}, "unsupported_n"),
            ({"messages": [{"role": "tool", "content": "x"}]}, "unsupported_role"),
            (
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
                    ]
                },
                "unsupported_content_type",
            ),
            ({"messages": [{"role": "assistant", "content": None}]}, "empty_content"),
            ({"temperature": 5}, "invalid_value"),
        ],
    )
    def test_unsupported_inputs_raise_openai_errors(self, kw: dict, code: str) -> None:
        with pytest.raises(OpenAICompatError) as ei:
            to_completion_request(_req(**kw))
        assert ei.value.code == code
        assert ei.value.status == 400


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        yield ac


class TestRoute:
    async def test_success_shape(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock = AsyncMock(return_value=_resp())
        monkeypatch.setattr(_PATH, mock)
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "capital of France?"}]},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["object"] == "chat.completion"
        assert d["id"].startswith("chatcmpl-")
        assert d["model"] == "gpt-4o-mini"
        assert d["choices"][0]["message"] == {"role": "assistant", "content": "Paris"}
        assert d["choices"][0]["finish_reason"] == "stop"
        assert d["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        assert d["x_autopilot"]["complexity_tier"] == "simple"
        assert r.headers["x-autopilot-model-requested"] == "auto"

    async def test_finish_reason_length(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_PATH, AsyncMock(return_value=_resp(output_tokens=5)))
        r = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 5},
        )
        assert r.json()["choices"][0]["finish_reason"] == "length"

    async def test_upstream_errors_are_openai_shaped(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = {"messages": [{"role": "user", "content": "x"}]}
        monkeypatch.setattr(
            _PATH, AsyncMock(side_effect=ProviderError("openai", "m", "boom", retryable=True))
        )
        r = await client.post("/v1/chat/completions", json=body)
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "api_error"
        monkeypatch.setattr(_PATH, AsyncMock(side_effect=RoutingConfigError("no model")))
        r = await client.post("/v1/chat/completions", json=body)
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "routing_unavailable"

    async def test_stream_true_returns_400_error_object(self, client: AsyncClient) -> None:
        r = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}], "stream": True},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "streaming_not_supported"

    async def test_models_endpoint_lists_virtual_models(self, client: AsyncClient) -> None:
        d = (await client.get("/v1/models")).json()
        assert d["object"] == "list"
        assert {m["id"] for m in d["data"]} == {
            "auto",
            "autopilot-simple",
            "autopilot-moderate",
            "autopilot-complex",
        }
        assert d["models"]  # registry detail is still there


class TestGatewayAuth:
    async def test_enforced_when_configured(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GATEWAY_API_KEYS", "k1, k2")
        get_settings.cache_clear()
        monkeypatch.setattr(_PATH, AsyncMock(return_value=_resp()))
        body = {"messages": [{"role": "user", "content": "x"}]}
        bad = await client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"}
        )
        assert bad.status_code == 401
        assert bad.json()["error"]["code"] == "invalid_api_key"
        assert (await client.post("/v1/chat/completions", json=body)).status_code == 401
        ok = await client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": "Bearer k2"}
        )
        assert ok.status_code == 200
        get_settings.cache_clear()


class TestRealOpenAISDK:
    """The point of the feature: the unmodified OpenAI client works against the app."""

    async def test_sdk_roundtrip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_PATH, AsyncMock(return_value=_resp()))
        http = httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver/v1")
        sdk = openai.AsyncOpenAI(
            api_key="anything", base_url="http://testserver/v1", http_client=http
        )
        out = await sdk.chat.completions.create(
            model="autopilot-simple", messages=[{"role": "user", "content": "capital of France?"}]
        )
        assert out.choices[0].message.content == "Paris"
        assert out.usage
        assert out.usage.total_tokens == 15
        models = await sdk.models.list()
        assert "auto" in [m.id for m in models.data]
        with pytest.raises(openai.BadRequestError):
            await sdk.chat.completions.create(
                model="auto", stream=True, messages=[{"role": "user", "content": "x"}]
            )
