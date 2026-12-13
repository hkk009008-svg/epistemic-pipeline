"""EpistemicPipeline: Top-level ergonomic SDK for epistemic verification in Python."""
from __future__ import annotations

from typing import Callable, List, Optional

from pipeline.core.engine import EpistemicEngine
from pipeline.models import (
    PipelineResponse,
    SearchSource,
)
from pipeline.shield.preflight import PreflightResult


class EpistemicPipeline:
    """Top-level developer interface for Epistemic Pipeline.

    Example:
        >>> from pipeline import EpistemicPipeline, SearchSource
        >>> pipeline = EpistemicPipeline(tier="strict")
        >>> result = await pipeline.run(
        ...     prompt="What is the efficacy of Paxlovid?",
        ...     sources=[SearchSource(title="FDA", url="...", snippet="...")]
        ... )
        >>> print(result.final_verdict, result.final_result)
    """

    def __init__(
        self,
        tier: str = "strict",
        emit_callback: Optional[Callable] = None,
    ):
        self.tier = tier
        self.engine = EpistemicEngine(default_tier=tier, emit_callback=emit_callback)

    @classmethod
    def create(cls, tier: str = "strict", emit_callback: Optional[Callable] = None) -> EpistemicPipeline:
        return cls(tier=tier, emit_callback=emit_callback)

    def verify_grounding(
        self,
        text: str,
        sources: Optional[List[SearchSource]] = None,
        prompt: Optional[str] = None,
    ) -> PreflightResult:
        """Deterministic, sub-millisecond shield check (<0.05ms) without LLM calls."""
        return self.engine.verify_grounding(text=text, sources=sources, prompt=prompt)

    async def run(
        self,
        prompt: str,
        sources: Optional[List[SearchSource]] = None,
        tier: Optional[str] = None,
        output_format: str = "auto",
        stream: bool = False,
        emit: Optional[Callable] = None,
    ) -> PipelineResponse:
        """Asynchronously run full epistemic generation and verification."""
        return await self.engine.run(
            prompt=prompt,
            sources=sources,
            tier=tier or self.tier,
            output_format=output_format,
            stream=stream,
            emit=emit,
        )
