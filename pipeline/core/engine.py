"""EpistemicEngine: Unified, async-native verification engine."""
from __future__ import annotations

import time
from typing import Callable, List, Optional

from pipeline.core.context import ExecutionContext
from pipeline.models import (
    PipelineRequest,
    PipelineResponse,
    SearchSource,
    compute_verdict_label,
)
from pipeline.shield import (
    PreflightResult,
    run_preflight_scan,
    verify_citation_grounding,
)


class EpistemicEngine:
    """High-integrity Epistemic Verification Engine.

    Coordinates deterministic pre-flight shield, atomic proposition grounding,
    blind criticism, and adaptive adjudication without ceremony.
    """

    def __init__(
        self,
        default_tier: str = "strict",
        emit_callback: Optional[Callable] = None,
    ):
        self.default_tier = default_tier
        self.emit_callback = emit_callback

    def verify_grounding(
        self,
        text: str,
        sources: Optional[List[SearchSource]] = None,
        prompt: Optional[str] = None,
    ) -> PreflightResult:
        """Sub-millisecond (<0.05ms) deterministic shield verification.

        Validates:
        - Adversarial prompt injection & Base64 wrappers
        - Citation bounds and out-of-range citations
        - Number/percentage/currency factual grounding
        - Semantic polarity contradictions
        - Uncited quantitative statistics & unbacked authority phrases
        """
        return run_preflight_scan(text=text, sources=sources, prompt=prompt)

    async def run(
        self,
        prompt: str,
        sources: Optional[List[SearchSource]] = None,
        tier: Optional[str] = None,
        output_format: str = "auto",
        stream: bool = False,
    ) -> PipelineResponse:
        """Execute full epistemic verification workflow asynchronously."""
        from pipeline.orchestrator import run_pipeline_async
        req = PipelineRequest(
            prompt=prompt,
            tier=tier or self.default_tier,
            output_format=output_format,
            stream=stream,
            sources=sources or [],
        )
        # Delegate to optimized async pipeline stages
        return await run_pipeline_async(req)
