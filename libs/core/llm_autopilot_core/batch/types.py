from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from llm_autopilot_core.schemas import Message, ModelConfig


@dataclass(frozen=True)
class CallSpec:
    """One LLM call a verification run wants to make, in call order."""

    index: int
    provider: str
    model_id: str
    messages: list[dict[str, Any]]  # {"role","content","cache"}
    max_tokens: int
    temperature: float

    @property
    def queue_key(self) -> str:
        return f"{self.provider}/{self.model_id}"

    def spec_hash(self) -> str:
        payload = json.dumps(
            [self.provider, self.model_id, self.messages, self.max_tokens, self.temperature],
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CallSpec:
        return cls(**d)

    def to_messages(self) -> list[Message]:
        return [
            Message(role=m["role"], content=m["content"], cache=m.get("cache", False))
            for m in self.messages
        ]


@dataclass
class CallResult:
    content: str = ""
    input_tokens: int = 0  # total prompt (incl. cache buckets)
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    ok: bool = True
    error: str | None = None
    batched: bool = False  # True => billed at the batch discount


@dataclass
class BatchRequest:
    custom_id: str
    model_config: ModelConfig
    messages: list[Message]
    max_tokens: int
    temperature: float
