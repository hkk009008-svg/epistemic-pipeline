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
from pipeline.models import ClaimEntry as ClaimEntry, SearchSource as SearchSource
from pipeline.sanitizer import clean_grammar_and_punctuation as clean_grammar_and_punctuation

# 1. Normalization
from pipeline.shield.normalization import (
    _ANSI_ESCAPE_RE as _ANSI_ESCAPE_RE,
    _CONTROL_AND_ZERO_WIDTH_CODEPOINTS as _CONTROL_AND_ZERO_WIDTH_CODEPOINTS,
    _TRANSLATE_TABLE as _TRANSLATE_TABLE,
    _ZERO_WIDTH_CHARS as _ZERO_WIDTH_CHARS,
    normalize_preflight_text,
    normalize_text_for_scan,
)

# 2. Injection
from pipeline.shield.injection import (
    _ACTION_VERBS_RE as _ACTION_VERBS_RE,
    _BASE64_WRAPPERS_RE as _BASE64_WRAPPERS_RE,
    _CODEBLOCK_INJECTION_PATTERN as _CODEBLOCK_INJECTION_PATTERN,
    _COMBINATORIAL_INJECTION_RE as _COMBINATORIAL_INJECTION_RE,
    _CONTAINER_TAGS_RE as _CONTAINER_TAGS_RE,
    _HEADER_DELIMS_RE as _HEADER_DELIMS_RE,
    _INJECTION_ACTION_VERBS as _INJECTION_ACTION_VERBS,
    _INJECTION_MODIFIERS as _INJECTION_MODIFIERS,
    _INJECTION_PATTERN as _INJECTION_PATTERN,
    _INJECTION_TARGETS as _INJECTION_TARGETS,
    _MARKDOWN_STRIP_TABLE as _MARKDOWN_STRIP_TABLE,
    _decode_b64 as _decode_b64,
    scan_prompt_injection,
)

# 3. Numeric & Keywords
from pipeline.shield.numeric import (
    _BRACKET_RE as _BRACKET_RE,
    _DIGIT_OR_CURRENCY_RE as _DIGIT_OR_CURRENCY_RE,
    _KEYWORD_RE as _KEYWORD_RE,
    _MATCH_THRESHOLD as _MATCH_THRESHOLD,
    _MIN_KEYWORDS as _MIN_KEYWORDS,
    _NLI_ENTAILMENT_THRESHOLD as _NLI_ENTAILMENT_THRESHOLD,
    _NUM_RE as _NUM_RE,
    _SCALE_FACTORS as _SCALE_FACTORS,
    _SCALE_RE as _SCALE_RE,
    _SCALE_WORDS as _SCALE_WORDS,
    _SOURCE_OVERRIDABLE_TYPES as _SOURCE_OVERRIDABLE_TYPES,
    _STRICT_MATCH_THRESHOLD as _STRICT_MATCH_THRESHOLD,
    _STOP_WORDS as _STOP_WORDS,
    _DISCOURSE_LABEL_RE as _DISCOURSE_LABEL_RE,
    _STRUCTURAL_NON_METRIC_RE as _STRUCTURAL_NON_METRIC_RE,
    _UNCITED_QUANT_TRIGGER_RE as _UNCITED_QUANT_TRIGGER_RE,
    _UNIT_ONE_RE as _UNIT_ONE_RE,
    _WORD_NUM_RE as _WORD_NUM_RE,
    _WORD_NUMS as _WORD_NUMS,
    _WORD_TOKENS_RE as _WORD_TOKENS_RE,
    _extract_keywords as _extract_keywords,
    _extract_numbers as _extract_numbers,
    _extract_claim_numbers as _extract_claim_numbers,
    _is_unbracketed_quantitative as _is_unbracketed_quantitative,
)

# 4. Polarity
from pipeline.shield.polarity import (
    _CLAUSE_SPLIT_RE as _CLAUSE_SPLIT_RE,
    _DOUBLE_NEGATION_RE as _DOUBLE_NEGATION_RE,
    _NEGATION_RE as _NEGATION_RE,
    _PREFIX_NEGATION_WORD_RE as _PREFIX_NEGATION_WORD_RE,
    _SENTENCE_SPLIT_RE as _SENTENCE_SPLIT_RE,
    extract_polarity_state,
    has_polarity_mismatch,
)

# 5. Citations
from pipeline.shield.citations import (
    _CITATION_PATTERN as _CITATION_PATTERN,
    _CITATION_SPLIT_RE as _CITATION_SPLIT_RE,
    _parse_citation_group as _parse_citation_group,
    _parse_citation_indices as _parse_citation_indices,
)

# 6. AST & Spans
from pipeline.ast.spans import (
    ClauseType,
    PropositionSpan,
)
from pipeline.ast.parser import (
    _DELIMITER_PATTERN as _DELIMITER_PATTERN,
    _DETERMINER_PREFIX_RE as _DETERMINER_PREFIX_RE,
    _GROUP_TO_TYPE as _GROUP_TO_TYPE,
    _PARTICIPIAL_START_RE as _PARTICIPIAL_START_RE,
    _RELATIVE_SEARCH_RE as _RELATIVE_SEARCH_RE,
    _SENTENCE_BOUNDARY_RE as _SENTENCE_BOUNDARY_RE,
    _START_SUBORD_RE as _START_SUBORD_RE,
    _SUBORD_MAP as _SUBORD_MAP,
    _SUB_PATTERN as _SUB_PATTERN,
    parse_clause_ast,
)
from pipeline.ast.disentangler import (
    _FINITE_VERB_PREFIXES as _FINITE_VERB_PREFIXES,
    disentangle_and_excise,
)

# 7. Preflight & Verification
from pipeline.shield.preflight import (
    PreflightResult,
    _EXPERTS_AGREE_RE as _EXPERTS_AGREE_RE,
    _UNBACKED_AUTHORITY_RE as _UNBACKED_AUTHORITY_RE,
    _find_nli_support as _find_nli_support,
    _get_citation_segments as _get_citation_segments,
    _has_nli_scores as _has_nli_scores,
    _is_source_backed as _is_source_backed,
    _keyword_threshold as _keyword_threshold,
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
