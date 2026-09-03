"""LLM Provider interface and Protocol for provider-agnostic verification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable


@dataclass
class LLMResponse:
    content: str
    parsed: Optional[Any] = None
    raw: Optional[Any] = None
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0


@runtime_checkable
class LLMProvider(Protocol):
    """Standard Protocol for LLM Providers (OpenAI, Gemini, Anthropic, Ollama, Mock)."""

    async def generate_async(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        schema: Any | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        ...
