"""Typed execution context for epistemic verification workflows."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from pipeline.models import (
    ClaimEntry,
    ConfidenceBreakdown,
    EditEntry,
    PipelineRequest,
    PipelineResponse,
    SearchSource,
)


@dataclass
class ExecutionContext:
    """Self-documenting, typed context flowing through the epistemic verification stages.

    Supports both attribute access (ctx.prompt) and dict-like subscript access (ctx["prompt"])
    for backward compatibility with legacy stages.
    """
    prompt: str = ""
    request: Optional[PipelineRequest] = None
    tier: str = "strict"
    output_format: str = "auto"
    stream: bool = False

    # Models / Providers config
    gpt1_cfg: dict = field(default_factory=dict)
    gpt2_cfg: dict = field(default_factory=dict)
    gpt3_cfg: dict = field(default_factory=dict)

    # Retrieval / Evidence
    sources: List[SearchSource] = field(default_factory=list)
    search_sources: List[SearchSource] = field(default_factory=list)
    search_context: str = ""
    search_performed: bool = False
    search_attempted: bool = False
    search_note: str = ""
    src_kw_sets: Optional[list] = None
    flags: dict = field(default_factory=dict)

    # Prompts & Augmentation
    gpt1_system: str = ""
    gpt2_system: str = ""
    gpt3_system: str = ""
    gpt1_user_content: str = ""

    # Stage 1: Proposer / Generator (GPT-1)
    gpt1_output: str = ""
    bypassed: bool = False
    sanitized_output: str = ""
    sanitizer_applied: bool = False

    # Pre-Flight Shield
    has_hard_preflight: bool = False
    preflight_findings: List[dict] = field(default_factory=list)
    preflight_latency_ms: float = 0.0

    # Claim Decomposition & NLI
    atomic_claims: List[dict] = field(default_factory=list)
    decomposed: bool = False
    grounding: Optional[Any] = None
    unsupported_spans: List[Any] = field(default_factory=list)

    # Stage 2: Critic / Blind Verifier (GPT-2)
    gpt2_raw: str = ""
    claim_table: List[ClaimEntry] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    gpt2_verdict: str = "PASS"
    gpt2_reasoning: List[str] = field(default_factory=list)

    # Stage 3: Arbiter / Adjudicator (GPT-3)
    arbiter_invoked: bool = False
    arbiter_decision: str = "ALLOW"
    arbiter_rationale: List[str] = field(default_factory=list)
    arbiter_edits: List[EditEntry] = field(default_factory=list)
    arbiter_policy_notes: List[str] = field(default_factory=list)
    arbiter_raw: str = ""

    # Closed-Loop Self-Repair
    rewrite_occurred: bool = False
    rewrite_output: str = ""
    rewrite_gpt2_raw: str = ""
    rewrite_claim_table: List[ClaimEntry] = field(default_factory=list)
    rewrite_violations: List[str] = field(default_factory=list)
    rewrite_verdict: str = ""
    rewrite_reasoning: List[str] = field(default_factory=list)
    negative_constraints: List[str] = field(default_factory=list)

    # Final Outcome
    final_verdict: str = "PASS"
    final_result: str = ""
    verdict_label: str = ""
    confidence: ConfidenceBreakdown = field(default_factory=ConfidenceBreakdown)

    # Telemetry & Callbacks
    early_return: Optional[PipelineResponse] = None
    emit: Optional[Callable] = None
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    # Dict-like compatibility interface
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            self.metadata[key] = value

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key) or (key in self.metadata)

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            return val if val is not None else default
        return self.metadata.get(key, default)

    def update(self, other: dict | ExecutionContext) -> None:
        if isinstance(other, ExecutionContext):
            for k, v in other.__dict__.items():
                setattr(self, k, v)
        elif isinstance(other, dict):
            for k, v in other.items():
                if hasattr(self, k):
                    setattr(self, k, v)
                else:
                    self.metadata[k] = v

    @classmethod
    def from_request(cls, req: PipelineRequest) -> ExecutionContext:
        ctx = cls(
            prompt=req.prompt,
            request=req,
            tier=req.tier,
            output_format=req.output_format,
            stream=req.stream,
        )
        return ctx
