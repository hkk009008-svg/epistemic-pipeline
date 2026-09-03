"""OpenAI LLM provider adapter using native AsyncOpenAI client."""
from __future__ import annotations

import os
import time
from typing import Any, Optional

from pipeline.providers.base import LLMProvider, LLMResponse


class OpenAIProvider:
    """Adapter for OpenAI models (gpt-4o, gpt-4o-mini)."""

    def __init__(self, api_key: Optional[str] = None, default_model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.default_model = default_model

    async def generate_async(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        schema: Any | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        target_model = model or self.default_model

        from pipeline.helpers import get_async_openai_client, call_llm_structured, call_openai_async
        if schema:
            parsed = await call_llm_structured(
                system=system,
                user=prompt,
                response_model=schema,
                model=target_model,
                temperature=temperature,
            )
            content = parsed.model_dump_json() if hasattr(parsed, "model_dump_json") else str(parsed)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=content,
                parsed=parsed,
                provider="openai",
                model=target_model,
                latency_ms=latency_ms,
            )
        else:
            client = get_async_openai_client()
            content = await call_openai_async(
                client=client,
                model=target_model,
                system=system,
                user=prompt,
                temperature=temperature,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=content,
                provider="openai",
                model=target_model,
                latency_ms=latency_ms,
            )
