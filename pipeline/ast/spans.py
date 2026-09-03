"""Syntactic clause taxonomy and PropositionSpan AST node definition."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
class ClauseType(str, Enum):
    """Syntactic clause taxonomy for proposition AST decomposition."""
    INDEPENDENT = "independent"
    CONCESSIVE = "concessive"
    CONDITIONAL = "conditional"
    TEMPORAL = "temporal"
    RELATIVE = "relative"
    COORDINATE = "coordinate"
    PARTICIPIAL = "participial"


@dataclass
class PropositionSpan:
    """Discrete proposition AST node extracted from complex sentence structure."""
    span_id: str
    clause_type: ClauseType
    raw_text: str
    cleaned_text: str
    start_char: int
    end_char: int
    subordinator: str | None = None
    citation_indices: list[int] = field(default_factory=list)
    parent_span_id: str | None = None
    is_matrix: bool = False
    nesting_level: int = 1


