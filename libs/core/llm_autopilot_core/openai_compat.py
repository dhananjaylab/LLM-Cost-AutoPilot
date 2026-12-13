"""
OpenAI-compatible surface (Workstream E): lets any OpenAI SDK / LangChain /
LiteLLM client use the router by changing only `base_url`.

`model` is a routing hint, not a model pick:
  "auto" (or anything unrecognised) -> classifier decides
  "autopilot-simple|moderate|complex" -> force that tier
The model that actually answered is reported in the response's `model` field
and in the `x_autopilot` extension block.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_autopilot_core.schemas import (
    CompletionRequest,
    CompletionResponse,
    ComplexityTier,
    Message,
)

VIRTUAL_MODELS: tuple[str, ...] = (
    "auto",
    *(f"autopilot-{t.value}" for t in ComplexityTier),
)
_TIER_BY_MODEL = {f"autopilot-{t.value}": t for t in ComplexityTier}
_ROLE_MAP = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}


class OpenAICompatError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status: int = 400,
        type_: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        self.message, self.status, self.type = message, status, type_
        self.param, self.code = param, code
        super().__init__(message)

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }


class OpenAIMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionsRequest(BaseModel):
    # Unknown OpenAI params (top_p, stop, seed, ...) are accepted and ignored.
    model_config = ConfigDict(extra="allow")
    model: str = "auto"
    messages: list[OpenAIMessage] = Field(..., min_length=1)
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    n: int | None = 1
    stream: bool | None = False
    user: str | None = None


def _flatten_content(content: str | list[dict[str, Any]] | None, idx: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if part.get("type") != "text":
                raise OpenAICompatError(
                    f"messages[{idx}]: only text content parts are supported "
                    f"(got '{part.get('type')}')",
                    param=f"messages[{idx}].content",
                    code="unsupported_content_type",
                )
            parts.append(str(part.get("text", "")))
        return "".join(parts)
    return ""


def to_completion_request(req: ChatCompletionsRequest) -> CompletionRequest:
    if req.stream:
        raise OpenAICompatError(
            "Streaming is not supported yet; send stream=false.",
            param="stream",
            code="streaming_not_supported",
        )
    if req.n not in (None, 1):
        raise OpenAICompatError("Only n=1 is supported.", param="n", code="unsupported_n")

    messages: list[Message] = []
    for i, m in enumerate(req.messages):
        role = _ROLE_MAP.get(m.role)
        if role is None:
            raise OpenAICompatError(
                f"messages[{i}].role '{m.role}' is not supported (tool/function calling "
                "is not implemented).",
                param=f"messages[{i}].role",
                code="unsupported_role",
            )
        text = _flatten_content(m.content, i)
        if not text:
            raise OpenAICompatError(
                f"messages[{i}].content must be non-empty text.",
                param=f"messages[{i}].content",
                code="empty_content",
            )
        messages.append(Message(role=role, content=text))

    kwargs: dict[str, Any] = {"messages": messages}
    max_tokens = req.max_completion_tokens or req.max_tokens
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if req.temperature is not None:
        kwargs["temperature"] = req.temperature
    if req.model in _TIER_BY_MODEL:
        kwargs["force_tier"] = _TIER_BY_MODEL[req.model]
    if req.user:
        kwargs["metadata"] = {"user": req.user}
    try:
        return CompletionRequest(**kwargs)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise OpenAICompatError(
            f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}",
            param=str(first["loc"][0]) if first["loc"] else None,
            code="invalid_value",
        ) from exc


def to_chat_completion(resp: CompletionResponse, *, max_tokens: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{resp.id.hex}",
        "object": "chat.completion",
        "created": int(resp.created_at.timestamp()) if resp.created_at else int(time.time()),
        "model": resp.model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": resp.content},
                "finish_reason": "length" if resp.output_tokens >= max_tokens else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": resp.input_tokens,
            "completion_tokens": resp.output_tokens,
            "total_tokens": resp.input_tokens + resp.output_tokens,
        },
        "system_fingerprint": None,
        "x_autopilot": {
            "request_id": str(resp.id),
            "provider": resp.provider.value,
            "complexity_tier": resp.complexity_tier.value,
            "classifier_confidence": resp.classifier_confidence,
            "cache_hit": resp.cache_hit,
            "cost_usd": resp.cost_usd,
            "latency_ms": resp.latency_ms,
        },
    }


def model_list() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": 0, "owned_by": "llm-cost-autopilot"}
            for m in VIRTUAL_MODELS
        ],
    }
