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
    src_num_sets: Optional[list] = None
    flags: dict = field(default_factory=dict)

    # Response-builder kwargs
    search_kwargs: dict = field(default_factory=dict)
    decomp_kwargs: dict = field(default_factory=dict)
    empty_arbiter: dict = field(default_factory=dict)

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
    decomposition_ran: bool = False
    grounding: Optional[Any] = None
    unsupported_spans: List[Any] = field(default_factory=list)
    nli_grounding: dict = field(default_factory=dict)
    nli_unsupported_spans: List[Any] = field(default_factory=list)

    # Stage 2: Critic / Blind Verifier (GPT-2)
    gpt2_raw: str = ""
    claim_table: List[ClaimEntry] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    gpt2_verdict: str = "PASS"
    findings: List[dict] = field(default_factory=list)
    verification_findings: List[dict] = field(default_factory=list)
    gpt2_reasoning: List[str] = field(default_factory=list)

    # Stage 3: Arbiter / Adjudicator (GPT-3)
    arbiter_invoked: bool = False
    arbiter_decision: str = "ALLOW"
    arbiter_rationale: List[str] = field(default_factory=list)
    arbiter_edits: List[EditEntry] = field(default_factory=list)
    arbiter_policy_notes: List[str] = field(default_factory=list)
    arbiter_raw: str = ""
    gpt3_raw: str = ""

    # Closed-Loop Self-Repair
    enable_repair: bool = True
    rewrite_occurred: bool = False
    rewrite_output: str = ""
    rewrite_gpt2_raw: str = ""
    rewrite_claim_table: List[ClaimEntry] = field(default_factory=list)
    rewrite_violations: List[str] = field(default_factory=list)
    rewrite_verdict: str = ""
    rewrite_reasoning: List[str] = field(default_factory=list)
    findings_history: List[Any] = field(default_factory=list)
    max_rewrite_loops: int = 2
    negative_constraints: List[str] = field(default_factory=list)

    # Final Outcome
    final_verdict: str = "PASS"
    final_result: str = ""
    verdict_label: str = ""
    confidence: ConfidenceBreakdown = field(default_factory=ConfidenceBreakdown)
    meta_verification: Optional[dict] = None

    # Telemetry & Callbacks
    early_return: Optional[PipelineResponse] = None
    emit: Optional[Callable] = None
    metrics: Optional[Any] = None
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    # Dict-like compatibility interface
    def __getitem__(self, key: str) -> Any:
        if key in self.__dataclass_fields__ and key != "metadata":
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.__dataclass_fields__ and key != "metadata":
            setattr(self, key, value)
        else:
            self.metadata[key] = value

    def __contains__(self, key: str) -> bool:
        return (key in self.__dataclass_fields__ and key != "metadata") or (key in self.metadata)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self.__dataclass_fields__ and key != "metadata":
            val = getattr(self, key)
            return val if val is not None else default
        return self.metadata.get(key, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key in self:
            val = self[key]
            if val is not None:
                return val
        self[key] = default
        return default

    def pop(self, key: str, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        if key in self.metadata:
            return self.metadata.pop(key)
        if key in self.__dataclass_fields__ and key != "metadata":
            val = getattr(self, key)
            setattr(self, key, None)
            return val
        if args:
            return args[0]
        raise KeyError(key)

    def update(self, other: dict | ExecutionContext) -> None:
        if isinstance(other, ExecutionContext):
            for k in self.__dataclass_fields__:
                if k != "metadata":
                    setattr(self, k, getattr(other, k))
            self.metadata.update(other.metadata)
        elif isinstance(other, dict):
            for k, v in other.items():
                if k in self.__dataclass_fields__ and k != "metadata":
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
