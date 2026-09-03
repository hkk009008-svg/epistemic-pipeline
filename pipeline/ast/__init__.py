"""Syntactic AST and clause decomposition for proposition-level grounding."""
from pipeline.ast.spans import ClauseType, PropositionSpan
from pipeline.ast.parser import parse_clause_ast
from pipeline.ast.disentangler import disentangle_and_excise

__all__ = [
    "ClauseType",
    "PropositionSpan",
    "parse_clause_ast",
    "disentangle_and_excise",
]
