"""Epistemic Pipeline: Factual verification, citation grounding, and hallucination defense."""
from pipeline.client import EpistemicPipeline
from pipeline.core.engine import EpistemicEngine
from pipeline.core.context import ExecutionContext
from pipeline.event_lock import (
    LockDiagnostic,
    LockTier,
    WorktreeEventLock,
    resolve_git_dir,
)
from pipeline.grounded_rag import (
    GroundedQueryRequest,
    GroundedRAGResponse,
    run_grounded_rag,
)
from pipeline.knowledge_store import KnowledgeStore
from pipeline.models import (
    ClaimEntry,
    EditEntry,
    PipelineRequest,
    PipelineResponse,
    SearchSource,
    ConfidenceBreakdown,
)
from pipeline.providers import (
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    OpenAIProvider,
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
    "WorktreeEventLock",
    "LockTier",
    "LockDiagnostic",
    "resolve_git_dir",
    "KnowledgeStore",
    "GroundedQueryRequest",
    "GroundedRAGResponse",
    "run_grounded_rag",
    "LLMProvider",
    "LLMResponse",
    "OpenAIProvider",
    "GeminiProvider",
    "run_preflight_scan",
    "verify_citation_grounding",
    "scan_prompt_injection",
    "parse_clause_ast",
    "disentangle_and_excise",
    "run_pipeline",
    "run_pipeline_async",
]
