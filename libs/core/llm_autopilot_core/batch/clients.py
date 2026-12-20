"""
Provider Batch API clients (Anthropic Message Batches, OpenAI Batch).

A fresh SDK client is created per operation: these run inside short-lived
`asyncio.run()` calls in Celery tasks, and cached async HTTP clients are bound
to the event loop that created them.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

import anthropic
import openai

from llm_autopilot_core.batch.types import BatchRequest, CallResult
from llm_autopilot_core.config import get_settings
from llm_autopilot_core.providers.anthropic_adapter import (
    _build_request_parts,
    model_request_params,
)
from llm_autopilot_core.providers.base import ProviderError
from llm_autopilot_core.providers.caching import mark_cache_breakpoints
from llm_autopilot_core.schemas import ModelConfig, Provider


class BatchClient(Protocol):
    provider: Provider

    async def submit(self, requests: list[BatchRequest]) -> str: ...

    async def poll(self, batch_id: str) -> tuple[bool, dict[str, CallResult]]:
        """(finished, results by custom_id). Missing ids on a finished batch = failed."""
        ...


def _fail(msg: str) -> CallResult:
    return CallResult(ok=False, error=msg, batched=True)


class AnthropicBatchClient:
    provider = Provider.ANTHROPIC

    def _client(self) -> anthropic.AsyncAnthropic:
        key = get_settings().anthropic_api_key
        if not key:
            raise ProviderError("anthropic", "batch", "ANTHROPIC_API_KEY is not configured")
        return anthropic.AsyncAnthropic(api_key=key.get_secret_value())

    async def submit(self, requests: list[BatchRequest]) -> str:
        reqs: list[dict[str, Any]] = []
        for r in requests:
            msgs = (
                mark_cache_breakpoints(r.messages)
                if r.model_config.supports_prompt_caching
                else r.messages
            )
            system, conversation = _build_request_parts(msgs, r.model_config)
            params: dict[str, Any] = {
                "model": r.model_config.model_id,
                "max_tokens": r.max_tokens,
                "messages": conversation,
                **model_request_params(r.model_config, r.temperature),
            }
            if system is not anthropic.omit:
                params["system"] = system
            reqs.append({"custom_id": r.custom_id, "params": params})
        async with self._client() as client:
            batch = await client.messages.batches.create(requests=reqs)  # type: ignore[arg-type]
        return str(batch.id)

    async def poll(self, batch_id: str) -> tuple[bool, dict[str, CallResult]]:
        out: dict[str, CallResult] = {}
        async with self._client() as client:
            b = await client.messages.batches.retrieve(batch_id)
            if b.processing_status != "ended":
                return False, out
            async for entry in await client.messages.batches.results(batch_id):
                res = entry.result
                if res.type != "succeeded":
                    out[entry.custom_id] = _fail(f"{res.type}: {getattr(res, 'error', '')}")
                    continue
                msg = res.message
                u = msg.usage
                read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
                write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
                out[entry.custom_id] = CallResult(
                    content="".join(b.text for b in msg.content if b.type == "text"),
                    input_tokens=u.input_tokens + read + write,
                    output_tokens=u.output_tokens,
                    cached_input_tokens=read,
                    cache_write_tokens=write,
                    batched=True,
                )
        return True, out


_OPENAI_TERMINAL = {"completed", "failed", "expired", "cancelled"}


class OpenAIBatchClient:
    provider = Provider.OPENAI

    def _client(self) -> openai.AsyncOpenAI:
        key = get_settings().openai_api_key
        if not key:
            raise ProviderError("openai", "batch", "OPENAI_API_KEY is not configured")
        return openai.AsyncOpenAI(api_key=key.get_secret_value())

    async def submit(self, requests: list[BatchRequest]) -> str:
        lines = [
            json.dumps(
                {
                    "custom_id": r.custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": r.model_config.model_id,
                        "messages": [{"role": m.role, "content": m.content} for m in r.messages],
                        "max_tokens": r.max_tokens,
                        "temperature": r.temperature,
                    },
                }
            )
            for r in requests
        ]
        async with self._client() as client:
            f = await client.files.create(
                file=("batch.jsonl", "\n".join(lines).encode()), purpose="batch"
            )
            batch = await client.batches.create(
                input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h"
            )
        return str(batch.id)

    @staticmethod
    def _parse_line(line: dict[str, Any]) -> CallResult:
        resp = line.get("response") or {}
        if line.get("error") or resp.get("status_code") != 200:
            return _fail(str(line.get("error") or resp.get("body")))
        body = resp["body"]
        usage = body.get("usage") or {}
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return CallResult(
            content=body["choices"][0]["message"].get("content") or "",
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cached_input_tokens=cached,
            batched=True,
        )

    async def poll(self, batch_id: str) -> tuple[bool, dict[str, CallResult]]:
        out: dict[str, CallResult] = {}
        async with self._client() as client:
            b = await client.batches.retrieve(batch_id)
            if b.status not in _OPENAI_TERMINAL:
                return False, out
            for file_id in (b.output_file_id, b.error_file_id):
                if not file_id:
                    continue
                text = (await client.files.content(file_id)).text
                for raw in text.splitlines():
                    if raw.strip():
                        line = json.loads(raw)
                        out.setdefault(line["custom_id"], self._parse_line(line))
        return True, out


_CLIENTS: dict[Provider, BatchClient] = {
    Provider.ANTHROPIC: AnthropicBatchClient(),
    Provider.OPENAI: OpenAIBatchClient(),
}


def get_batch_client(provider: Provider) -> BatchClient | None:
    return _CLIENTS.get(provider)


def is_batchable(model_config: ModelConfig) -> bool:
    return model_config.supports_batch_api and get_batch_client(model_config.provider) is not None
