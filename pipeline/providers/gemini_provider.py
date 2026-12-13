"""Google Gemini LLM provider adapter using the official google-genai SDK."""
from __future__ import annotations

import os
import time
from typing import Any, Optional

from pipeline.providers.base import LLMResponse


class GeminiProvider:
    """Adapter for Google Gemini models (gemini-2.5-flash, gemini-2.5-pro)."""

    def __init__(self, api_key: Optional[str] = None, default_model: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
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
        
        # If google-genai is installed, use native client
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self.api_key)
            
            config_kwargs = {"temperature": temperature}
            if system:
                config_kwargs["system_instruction"] = system
            if schema:
                config_kwargs["response_mime_type"] = "application/json"
                config_kwargs["response_schema"] = schema

            resp = await client.aio.models.generate_content(
                model=target_model,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
            )
            content = resp.text or ""
            parsed: Any = getattr(resp, "parsed", None)
            if schema is not None and parsed is None and content and hasattr(schema, "model_validate_json"):
                parsed = schema.model_validate_json(content)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=content,
                parsed=parsed,
                provider="gemini",
                model=target_model,
                latency_ms=latency_ms,
                raw=resp,
            )
        except ImportError:
            # Fallback when google-genai is not installed
            raise RuntimeError(
                "google-genai is required for GeminiProvider. "
                "Install with: pip install google-genai"
            )
