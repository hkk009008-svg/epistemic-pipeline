"""Deterministic post-processor: claim categorization, verification, and preflight shield.

Modularized Architecture:
- pipeline.shield.normalization: Unicode NFKC, ANSI, and zero-width normalization
- pipeline.shield.injection: Combinatorial prompt injection & Base64 wrapper decoding
- pipeline.shield.polarity: Semantic polarity and negation detection
- pipeline.shield.numeric: Number parsing, units, metrics, and keyword extraction
- pipeline.shield.citations: Bracketed citation parsing and segmentation
- pipeline.shield.preflight: Preflight scan and citation grounding verification
- pipeline.ast.spans: Syntactic clause taxonomy and PropositionSpan AST nodes
- pipeline.ast.parser: Hierarchical clause AST decomposition
- pipeline.ast.disentangler: Surgical clause excision and sentence reconstitution

This module re-exports all symbols to preserve 100% backward compatibility.
"""
from __future__ import annotations

# Re-export models & sanitizer helpers
from pipeline.models import ClaimEntry, SearchSource
from pipeline.sanitizer import clean_grammar_and_punctuation

# 1. Normalization
from pipeline.shield.normalization import (
    _ANSI_ESCAPE_RE,
    _CONTROL_AND_ZERO_WIDTH_CODEPOINTS,
    _TRANSLATE_TABLE,
    _ZERO_WIDTH_CHARS,
    normalize_preflight_text,
    normalize_text_for_scan,
)

# 2. Injection
from pipeline.shield.injection import (
    _ACTION_VERBS_RE,
    _BASE64_WRAPPERS_RE,
    _CODEBLOCK_INJECTION_PATTERN,
    _COMBINATORIAL_INJECTION_RE,
    _CONTAINER_TAGS_RE,
    _HEADER_DELIMS_RE,
    _INJECTION_ACTION_VERBS,
    _INJECTION_MODIFIERS,
    _INJECTION_PATTERN,
    _INJECTION_TARGETS,
    _MARKDOWN_STRIP_TABLE,
    _decode_b64,
    scan_prompt_injection,
)

# 3. Numeric & Keywords
from pipeline.shield.numeric import (
    _BRACKET_RE,
    _DIGIT_OR_CURRENCY_RE,
    _KEYWORD_RE,
    _MATCH_THRESHOLD,
    _MIN_KEYWORDS,
    _NLI_ENTAILMENT_THRESHOLD,
    _NUM_RE,
    _SCALE_FACTORS,
    _SCALE_RE,
    _SCALE_WORDS,
    _SOURCE_OVERRIDABLE_TYPES,
    _STRICT_MATCH_THRESHOLD,
    _STOP_WORDS,
    _DISCOURSE_LABEL_RE,
    _STRUCTURAL_NON_METRIC_RE,
    _UNCITED_QUANT_TRIGGER_RE,
    _UNIT_ONE_RE,
    _WORD_NUM_RE,
    _WORD_NUMS,
    _WORD_TOKENS_RE,
    _extract_keywords,
    _extract_numbers,
    _extract_claim_numbers,
    _is_unbracketed_quantitative,
)

# 4. Polarity
from pipeline.shield.polarity import (
    _CLAUSE_SPLIT_RE,
    _DOUBLE_NEGATION_RE,
    _NEGATION_RE,
    _PREFIX_NEGATION_WORD_RE,
    _SENTENCE_SPLIT_RE,
    extract_polarity_state,
    has_polarity_mismatch,
)

# 5. Citations
from pipeline.shield.citations import (
    _CITATION_PATTERN,
    _CITATION_SPLIT_RE,
    _parse_citation_group,
    _parse_citation_indices,
)

# 6. AST & Spans
from pipeline.ast.spans import (
    ClauseType,
    PropositionSpan,
)
from pipeline.ast.parser import (
    _DELIMITER_PATTERN,
    _DETERMINER_PREFIX_RE,
    _GROUP_TO_TYPE,
    _PARTICIPIAL_START_RE,
    _RELATIVE_SEARCH_RE,
    _SENTENCE_BOUNDARY_RE,
    _START_SUBORD_RE,
    _SUBORD_MAP,
    _SUB_PATTERN,
    parse_clause_ast,
)
from pipeline.ast.disentangler import (
    _FINITE_VERB_PREFIXES,
    _SENTENCE_BOUNDARY_RE,
    disentangle_and_excise,
)

# 7. Preflight & Verification
from pipeline.shield.preflight import (
    PreflightResult,
    _EXPERTS_AGREE_RE,
    _UNBACKED_AUTHORITY_RE,
    _find_nli_support,
    _get_citation_segments,
    _has_nli_scores,
    _is_source_backed,
    _keyword_threshold,
    build_source_keyword_sets,
    build_source_number_sets,
    filter_findings_with_sources,
    recategorize_with_sources,
    run_preflight_scan,
    verify_citation_grounding,
)

__all__ = [
    "ClauseType",
    "PropositionSpan",
    "PreflightResult",
    "normalize_preflight_text",
    "normalize_text_for_scan",
    "scan_prompt_injection",
    "extract_polarity_state",
    "has_polarity_mismatch",
    "parse_clause_ast",
    "disentangle_and_excise",
    "verify_citation_grounding",
    "run_preflight_scan",
    "recategorize_with_sources",
    "filter_findings_with_sources",
    "build_source_keyword_sets",
    "build_source_number_sets",
]
