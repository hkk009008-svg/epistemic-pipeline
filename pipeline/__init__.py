"""Epistemic Pipeline: Factual verification, citation grounding, and hallucination defense."""
from pipeline.client import EpistemicPipeline
from pipeline.core.engine import EpistemicEngine
from pipeline.core.context import ExecutionContext
from pipeline.models import (
    ClaimEntry,
    EditEntry,
    PipelineRequest,
    PipelineResponse,
    SearchSource,
    ConfidenceBreakdown,
)
from pipeline.shield import (
    PreflightResult,
    run_preflight_scan,
    verify_citation_grounding,
    scan_prompt_injection,
)
from pipeline.ast import (
    ClauseType,
    PropositionSpan,
    parse_clause_ast,
    disentangle_and_excise,
)
from pipeline.orchestrator import run_pipeline as run_pipeline, run_pipeline_async as run_pipeline_async

__all__ = [
    "EpistemicPipeline",
    "EpistemicEngine",
    "ExecutionContext",
    "PreflightResult",
    "ClaimEntry",
    "EditEntry",
    "PipelineRequest",
    "PipelineResponse",
    "SearchSource",
    "ConfidenceBreakdown",
    "ClauseType",
    "PropositionSpan",
    "run_preflight_scan",
    "verify_citation_grounding",
    "scan_prompt_injection",
    "parse_clause_ast",
    "disentangle_and_excise",
    "run_pipeline",
    "run_pipeline_async",
]
