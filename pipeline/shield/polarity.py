"""Semantic polarity and negation checking for claim and source alignment."""
from __future__ import annotations

import functools
import re

from pipeline.shield.normalization import normalize_preflight_text
from pipeline.shield.numeric import _extract_keywords
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<!\d)[,;:!?](?!\d)|(?<!\d)\.(?!\d)|\b(?:whereas|while|but|although|even though|though|despite|because|since|unless|and|or|nor|so|yet)\b)",
    re.IGNORECASE,
)

# Polarity and Negation Patterns
_NEGATION_RE = re.compile(
    r"\b(?:"
    r"does\s+not|did\s+not|do\s+not|cannot|can\s+not|is\s+not|are\s+not|was\s+not|were\s+not|"
    r"will\s+not|would\s+not|should\s+not|could\s+not|has\s+not|have\s+not|had\s+not|"
    r"fails?\s+to|failed\s+to|failing\s+to|"
    r"prohibits?|prohibited|prohibiting|"
    r"refutes?|refuted|refuting|"
    r"denies|denied|denying|deny|"
    r"disproves?|disproved|disproving|"
    r"contradicts?|contradicted|contradicting|"
    r"(?:is\s+|are\s+|was\s+|were\s+)?without\s+evidence\s+of|"
    r"no\s+evidence\s+of|"
    r"lacks?|lacked|lacking|"
    r"without|never|neither|nor|none|no|not"
    r")\b",
    re.IGNORECASE,
)

_PREFIX_NEGATION_WORD_RE = re.compile(
    r"\bnon-(?!(?:profit|steroidal|small|disclosure|gaap|linear|alcoholic|invasive)\b)([a-z]+)\b",
    re.IGNORECASE,
)
_DOUBLE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not\s+un[a-z]+|"
    r"not\s+in(?:direct|frequent|valid|significant|adequate|effective|consistent|accurate|complete|tangible|tolerable|visible|curable|convenient|sufficient|tolerant)|"
    r"not\s+dis[a-z]+|"
    r"not\s+im[a-z]+|"
    r"not\s+without|not\s+fail\w*|no\s+lack|never\s+fails?|"
    r"without\s+(?:adverse|toxicity|toxicities|side\s+effects?|complications?|incident|injury|harm|disease|recurrence|failure|delay)"
    r")\b",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=4096)
def extract_polarity_state(text: str) -> bool:
    """Extract semantic polarity of text: True for positive/affirmative, False for negative/negated."""
    if not text:
        return True
    text_clean = re.sub(r"\([^)]*\)", " ", text)
    norm = normalize_preflight_text(text_clean).lower()
    if _DOUBLE_NEGATION_RE.search(norm):
        return True
    if _NEGATION_RE.search(norm) or _PREFIX_NEGATION_WORD_RE.search(norm):
        return False
    return True


@functools.lru_cache(maxsize=4096)
def has_polarity_mismatch(claim_text: str, source_text: str) -> bool:
    """Check if a claim and a source express contradictory semantic polarity."""
    if not claim_text or not source_text:
        return False

    norm_claim = normalize_preflight_text(claim_text).lower()
    norm_source = normalize_preflight_text(source_text).lower()

    # 1. Prefix negation check (e.g. non-toxic vs toxic)
    claim_prefixes = set(_PREFIX_NEGATION_WORD_RE.findall(norm_claim))
    src_prefixes = set(_PREFIX_NEGATION_WORD_RE.findall(norm_source))

    claim_bases_without_prefix = set(re.findall(r"\b[a-z]+\b", _PREFIX_NEGATION_WORD_RE.sub(" ", norm_claim)))
    src_bases_without_prefix = set(re.findall(r"\b[a-z]+\b", _PREFIX_NEGATION_WORD_RE.sub(" ", norm_source)))

    if any(base in claim_bases_without_prefix for base in src_prefixes):
        return True
    if any(base in src_bases_without_prefix for base in claim_prefixes):
        return True

    # Check "not without <X>" vs "without <X>" contradiction
    claim_has_not_without = bool(re.search(r"\bnot\s+without\b", norm_claim, re.IGNORECASE))
    src_has_not_without = bool(re.search(r"\bnot\s+without\b", norm_source, re.IGNORECASE))
    claim_has_without = bool(re.search(r"\bwithout\b", norm_claim, re.IGNORECASE))
    src_has_without = bool(re.search(r"\bwithout\b", norm_source, re.IGNORECASE))

    if (claim_has_not_without and not src_has_not_without and src_has_without) or (
        src_has_not_without and not claim_has_not_without and claim_has_without
    ):
        return True

    # 2. Extract best matching clause/sentence in source
    claim_kw = _extract_keywords(norm_claim)
    if not claim_kw:
        return False

    source_segments = _CLAUSE_SPLIT_RE.split(norm_source)
    matching_segments: list[tuple[int, str]] = []

    for seg in source_segments:
        seg_kw = _extract_keywords(seg)
        matched = claim_kw & seg_kw
        if matched:
            score = sum(len(w) for w in matched)
            matching_segments.append((score, seg))

    if not matching_segments:
        best_segment = norm_source
    else:
        matching_segments.sort(key=lambda x: x[0], reverse=True)
        best_segment = matching_segments[0][1]

    # 3. Check inverting / failure verbs
    src_fails_inverting = bool(
        re.search(
            r"\b(?:fails?\s+to|failed\s+to|failing\s+to|does\s+not|did\s+not|never)\s+(?:prevent|reduce|cure|stop|decrease|eliminate|achieve|guarantee)",
            best_segment,
            re.IGNORECASE,
        )
    )
    claim_asserts_inverting = bool(
        re.search(
            r"\b(?:prevents?|prevented|reduces?|reduced|cures?|cured|stops?|stopped|decreases?|decreased|eliminates?|eliminated|achieves?|achieved|guarantees?|guaranteed)\b",
            norm_claim,
            re.IGNORECASE,
        )
    ) and not bool(re.search(r"\b(?:fails?\s+to|failed\s+to|does\s+not|did\s+not|never)\b", norm_claim, re.IGNORECASE))

    if src_fails_inverting and claim_asserts_inverting:
        return True

    # Check safety / prevention semantic equivalence
    if bool(re.search(r"\b(?:prevents?|prevented|preventing|eliminates?|eliminated|eliminating|guarantees?|guaranteed)\b", norm_claim, re.IGNORECASE)):
        if bool(re.search(r"\b(?:no\s+other|never|no\s+different|without|no\s+conflicting)\b", norm_source, re.IGNORECASE)):
            return False

    # 4. Standard polarity comparison against candidate segments
    claim_pol = extract_polarity_state(norm_claim)
    max_score = matching_segments[0][0] if matching_segments else 0
    top_segments = [seg for score, seg in matching_segments if score == max_score]
    if top_segments:
        if any(extract_polarity_state(seg) == claim_pol for seg in top_segments):
            return False
        return True

    return claim_pol != extract_polarity_state(best_segment)


