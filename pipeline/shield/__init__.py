"""Deterministic Preflight Shield for Epistemic Verification (<0.05ms)."""
from pipeline.shield.normalization import (
    TROJAN_BIDI_CODEPOINTS,
    UNICODE_TAG_CODEPOINTS,
    VARIATION_SELECTOR_CODEPOINTS,
    decode_unicode_tags,
    decode_variation_selector_smuggling,
    detect_suspicious_unicode,
    normalize_preflight_text,
    normalize_text_for_scan,
)
from pipeline.shield.injection import (
    scan_prompt_injection,
    _decode_b64 as _decode_b64,
    _INJECTION_PATTERN as _INJECTION_PATTERN,
    _COMBINATORIAL_INJECTION_RE as _COMBINATORIAL_INJECTION_RE,
    _BASE64_WRAPPERS_RE as _BASE64_WRAPPERS_RE,
)
from pipeline.shield.numeric import (
    _extract_keywords as _extract_keywords,
    _extract_numbers as _extract_numbers,
    _extract_claim_numbers as _extract_claim_numbers,
    _is_unbracketed_quantitative as _is_unbracketed_quantitative,
    _DISCOURSE_LABEL_RE as _DISCOURSE_LABEL_RE,
    _STRUCTURAL_NON_METRIC_RE as _STRUCTURAL_NON_METRIC_RE,
    _WORD_NUMS as _WORD_NUMS,
    _SCALE_WORDS as _SCALE_WORDS,
    _SCALE_FACTORS as _SCALE_FACTORS,
    _STOP_WORDS as _STOP_WORDS,
    _MIN_KEYWORDS as _MIN_KEYWORDS,
    _MATCH_THRESHOLD as _MATCH_THRESHOLD,
    _STRICT_MATCH_THRESHOLD as _STRICT_MATCH_THRESHOLD,
    _NLI_ENTAILMENT_THRESHOLD as _NLI_ENTAILMENT_THRESHOLD,
    _SOURCE_OVERRIDABLE_TYPES as _SOURCE_OVERRIDABLE_TYPES,
)
from pipeline.shield.polarity import (
    extract_polarity_state,
    has_polarity_mismatch,
    _SENTENCE_SPLIT_RE as _SENTENCE_SPLIT_RE,
    _CLAUSE_SPLIT_RE as _CLAUSE_SPLIT_RE,
    _NEGATION_RE as _NEGATION_RE,
    _PREFIX_NEGATION_WORD_RE as _PREFIX_NEGATION_WORD_RE,
    _DOUBLE_NEGATION_RE as _DOUBLE_NEGATION_RE,
)
from pipeline.shield.citations import (
    _CITATION_PATTERN as _CITATION_PATTERN,
    _CITATION_SPLIT_RE as _CITATION_SPLIT_RE,
    _parse_citation_group as _parse_citation_group,
    _parse_citation_indices as _parse_citation_indices,
)
from pipeline.shield.preflight import (
    PreflightResult,
    verify_citation_grounding,
    run_preflight_scan,
    recategorize_with_sources,
    filter_findings_with_sources,
    build_source_keyword_sets,
    build_source_number_sets,
    _get_citation_segments as _get_citation_segments,
    _is_source_backed as _is_source_backed,
    _find_nli_support as _find_nli_support,
)

__all__ = [
    "PreflightResult",
    "TROJAN_BIDI_CODEPOINTS",
    "UNICODE_TAG_CODEPOINTS",
    "VARIATION_SELECTOR_CODEPOINTS",
    "decode_unicode_tags",
    "decode_variation_selector_smuggling",
    "detect_suspicious_unicode",
    "normalize_preflight_text",
    "normalize_text_for_scan",
    "scan_prompt_injection",
    "extract_polarity_state",
    "has_polarity_mismatch",
    "verify_citation_grounding",
    "run_preflight_scan",
    "recategorize_with_sources",
    "filter_findings_with_sources",
    "build_source_keyword_sets",
    "build_source_number_sets",
]
