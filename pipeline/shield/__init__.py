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
    _decode_b64,
    _INJECTION_PATTERN,
    _COMBINATORIAL_INJECTION_RE,
    _BASE64_WRAPPERS_RE,
)
from pipeline.shield.numeric import (
    _extract_keywords,
    _extract_numbers,
    _extract_claim_numbers,
    _is_unbracketed_quantitative,
    _DISCOURSE_LABEL_RE,
    _STRUCTURAL_NON_METRIC_RE,
    _WORD_NUMS,
    _SCALE_WORDS,
    _SCALE_FACTORS,
    _STOP_WORDS,
    _MIN_KEYWORDS,
    _MATCH_THRESHOLD,
    _STRICT_MATCH_THRESHOLD,
    _NLI_ENTAILMENT_THRESHOLD,
    _SOURCE_OVERRIDABLE_TYPES,
)
from pipeline.shield.polarity import (
    extract_polarity_state,
    has_polarity_mismatch,
    _SENTENCE_SPLIT_RE,
    _CLAUSE_SPLIT_RE,
    _NEGATION_RE,
    _PREFIX_NEGATION_WORD_RE,
    _DOUBLE_NEGATION_RE,
)
from pipeline.shield.citations import (
    _CITATION_PATTERN,
    _CITATION_SPLIT_RE,
    _parse_citation_group,
    _parse_citation_indices,
)
from pipeline.shield.preflight import (
    PreflightResult,
    verify_citation_grounding,
    run_preflight_scan,
    recategorize_with_sources,
    filter_findings_with_sources,
    build_source_keyword_sets,
    build_source_number_sets,
    _get_citation_segments,
    _is_source_backed,
    _find_nli_support,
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
