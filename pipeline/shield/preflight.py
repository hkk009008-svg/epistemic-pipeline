"""Deterministic pre-flight token, prompt-injection, citation-grounding, and source-matching scanner."""
from __future__ import annotations

import functools
import re
import time
from typing import Any

from pipeline.models import ClaimEntry, SearchSource
from pipeline.shield.injection import scan_prompt_injection
from pipeline.shield.numeric import (
    _MIN_KEYWORDS,
    _MATCH_THRESHOLD,
    _STRICT_MATCH_THRESHOLD,
    _NLI_ENTAILMENT_THRESHOLD,
    _SOURCE_OVERRIDABLE_TYPES,
    _UNCITED_QUANT_TRIGGER_RE,
    _extract_keywords,
    _extract_numbers,
    _extract_claim_numbers,
    _is_unbracketed_quantitative,
)
from pipeline.shield.polarity import (
    _CLAUSE_SPLIT_RE,
    _SENTENCE_SPLIT_RE,
    has_polarity_mismatch,
)
from pipeline.shield.citations import (
    _CITATION_PATTERN,
    _parse_citation_group,
)
from pipeline.ast.spans import ClauseType, PropositionSpan
from pipeline.ast.parser import parse_clause_ast
class PreflightResult(tuple):
    """Result from pre-flight scan: behaves as 2-tuple (has_hard, findings) and supports dict-like access."""

    def __new__(cls, has_hard: bool, findings: list[dict], latency_ms: float = 0.0):
        obj = super().__new__(cls, (has_hard, findings))
        obj.has_hard_preflight = has_hard
        obj.findings = findings
        obj.preflight_latency_ms = latency_ms
        return obj

    def get(self, key: str, default: Any = None) -> Any:
        if key == "has_hard_preflight":
            return self.has_hard_preflight
        elif key == "findings":
            return self.findings
        elif key == "preflight_latency_ms":
            return self.preflight_latency_ms
        return default

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            if item == "has_hard_preflight":
                return self.has_hard_preflight
            elif item == "findings":
                return self.findings
            elif item == "preflight_latency_ms":
                return self.preflight_latency_ms
            raise KeyError(item)
        return super().__getitem__(item)

    def __contains__(self, key: Any) -> bool:
        if key in ("has_hard_preflight", "findings", "preflight_latency_ms"):
            return True
        return super().__contains__(key)

    def keys(self):
        return ("has_hard_preflight", "findings", "preflight_latency_ms")

    def values(self):
        return (self.has_hard_preflight, self.findings, self.preflight_latency_ms)

    def items(self):
        return (
            ("has_hard_preflight", self.has_hard_preflight),
            ("findings", self.findings),
            ("preflight_latency_ms", self.preflight_latency_ms),
        )


def _has_nli_scores(nli_claims: list[dict] | None) -> bool:
    """True only when at least one claim actually carries an NLI result."""
    if not nli_claims:
        return False
    return any(isinstance(c, dict) and c.get("nli_result") for c in nli_claims)


def _keyword_threshold(nli_claims: list[dict] | None) -> float:
    """Use the strict overlap cutoff only when NLI scores are present."""
    return _STRICT_MATCH_THRESHOLD if _has_nli_scores(nli_claims) else _MATCH_THRESHOLD


def _is_source_backed(
    text: str,
    source_keyword_sets: list[set[str]],
    threshold: float = _MATCH_THRESHOLD,
    sources: list[SearchSource] | None = None,
) -> bool:
    """Check if text content is supported by any source snippet."""
    kw = _extract_keywords(text)
    if len(kw) < _MIN_KEYWORDS:
        return False
    clean_text = re.sub(
        r"(?i)\b(?:"
        r"without\s+(?:citation|evidence|source|proof|support|verification)|"
        r"lacks?\s+(?:citation|evidence|source|proof|support)|"
        r"(?:with\s+)?no\s+(?:citation|evidence|source|proof|support)|"
        r"has\s+no\s+citation|"
        r"unbacked\s+citation"
        r")\b",
        "",
        text,
    )
    for i, src_kw in enumerate(source_keyword_sets):
        overlap = kw & src_kw
        if len(overlap) / len(kw) >= threshold:
            if sources and 0 <= i < len(sources):
                src = sources[i]
                if has_polarity_mismatch(clean_text, f"{src.title} {src.snippet}"):
                    continue
            return True
    return False


# Phrases with which a verifier finding says "this statement carries no citation /
# was not verified". Only findings of this kind can be answered by a source.
# Judgements against the evidence ("fabricated", "contradicts", "not supported
# by the source") are deliberately NOT listed: a source cannot dismiss those.
_UNCITED_COMPLAINT_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:without|lacks?|lacking|missing|(?:(?:with|has|have|had|gives?|provides?|cites?)\s+)?no)"
    r"(?:\s+(?:a|an|any))?(?:\s+(?:supporting|cited|inline|reliable|verifiable))?"
    r"\s+(?:citations?|evidence|sources?|proof|support|verification|references?|attribution)|"
    r"(?:is|are|was|were)\s+not\s+(?:cited|sourced|referenced|attributed)|"
    r"unbacked\s+citation|"
    r"uncited|unsourced|unreferenced|unattributed|unverified"
    r")\b"
)

_TRIPWIRE_CODE_RE = re.compile(r"\bT[1-7]\b")

# Words a finding uses to talk *about* a statement. They carry no factual content,
# so they are ignored when checking that the quoted statement is in the source.
_FINDING_FRAME_WORDS = frozenset({
    "claim", "claims", "claimed", "statement", "statements", "sentence",
    "response", "answer", "draft", "text", "presented", "stated", "states",
    "fact", "statistic", "figure",
})


def _is_uncited_complaint_backed(
    detail: str,
    source_keyword_sets: list[set[str]],
    sources: list[SearchSource],
) -> bool:
    """True only for a "no citation / unverified" complaint about text one source fully contains.

    Used by the finding filter in place of the overlap test :func:`_is_source_backed`.
    A finding is answerable by a source only when it merely complains that a
    statement is uncited or unverified, and everything else it says (every
    keyword and every number) is found in a single source without a polarity
    conflict. A finding that quotes the source while describing a different
    problem (a contradiction, a wrong figure, an extra unsupported detail)
    never qualifies.
    """
    if not _UNCITED_COMPLAINT_RE.search(detail):
        return False
    claim_text = _TRIPWIRE_CODE_RE.sub(" ", _UNCITED_COMPLAINT_RE.sub(" ", detail))
    claim_kw = _extract_keywords(claim_text) - _FINDING_FRAME_WORDS
    if len(claim_kw) < _MIN_KEYWORDS:
        return False
    claim_nums = _extract_numbers(claim_text)
    for i, src_kw in enumerate(source_keyword_sets):
        if not 0 <= i < len(sources) or not claim_kw <= src_kw:
            continue
        src_text = f"{sources[i].title} {sources[i].snippet}"
        if not claim_nums <= _extract_numbers(src_text):
            continue
        if has_polarity_mismatch(claim_text, src_text):
            continue
        return True
    return False


def build_source_keyword_sets(sources: list[SearchSource]) -> list[set[str]]:
    """Pre-compute keyword sets from sources (call once, pass to both functions).

    When using both recategorize_with_sources and filter_findings_with_sources,
    call this once and pass the result to avoid redundant keyword extraction.
    """
    return [set(_extract_keywords(f"{s.title} {s.snippet}")) for s in sources]


def build_source_number_sets(sources: list[SearchSource]) -> list[set[float]]:
    """Pre-compute numeric value sets from sources."""
    return [set(_extract_numbers(f"{s.title} {s.snippet}")) for s in sources]


def _find_nli_support(claim_text: str, nli_claims: list[dict]) -> dict | None:
    """Find NLI results for a claim by matching text.

    Returns the nli_result dict if the claim has strong entailment support,
    otherwise None.
    """
    if not nli_claims:
        return None
    claim_lower = claim_text.lower().strip()
    for ac in nli_claims:
        ac_text = ac.get("text", "").lower().strip()
        nli = ac.get("nli_result")
        if not nli:
            continue
        # Match by text similarity (exact or substring)
        if (
            (ac_text == claim_lower or ac_text in claim_lower or claim_lower in ac_text)
            and nli.get("best_entailment", 0.0) >= _NLI_ENTAILMENT_THRESHOLD
        ):
            return nli
    return None


def recategorize_with_sources(
    claim_table: list[ClaimEntry],
    sources: list[SearchSource],
    source_keyword_sets: list[set[str]] | None = None,
    nli_claims: list[dict] | None = None,
) -> list[ClaimEntry]:
    """Re-categorize Unsupported claims that are supported by search source snippets.

    Returns a new list of ClaimEntry objects (leaves originals unchanged).
    Only upgrades "Unsupported" → "Observed".  Never downgrades.

    When *nli_claims* are provided (from decompose + NLI verification),
    NLI entailment scores are used for stronger evidence.  Keyword-only
    matches use a stricter threshold and are labeled as such.

    Pass pre-computed *source_keyword_sets* to avoid redundant extraction
    when calling both recategorize_with_sources and filter_findings_with_sources.
    """
    if not sources or not claim_table:
        return claim_table

    if source_keyword_sets is None:
        source_keyword_sets = build_source_keyword_sets(sources)

    result = []
    for entry in claim_table:
        if entry.category.lower().strip() != "unsupported":
            result.append(entry)
            continue

        claim_kw = _extract_keywords(entry.claim)
        if len(claim_kw) < _MIN_KEYWORDS:
            result.append(entry)
            continue

        # Check NLI entailment first (stronger evidence)
        nli_match = _find_nli_support(entry.claim, nli_claims) if nli_claims else None
        if nli_match:
            best_src_idx = nli_match.get("best_source_idx", 0)
            ent_score = nli_match.get("best_entailment", 0.0)
            src_title = sources[best_src_idx].title if 0 <= best_src_idx < len(sources) else "evidence"
            result.append(ClaimEntry(
                claim=entry.claim,
                category="Observed",
                justification=(
                    f"NLI-verified (entailment={ent_score:.2f}) against source "
                    f"[{best_src_idx + 1}]: {src_title} [match_method=nli_entailment]"
                ),
            ))
            continue

        # Fallback: keyword overlap with stricter threshold
        best_overlap = 0.0
        best_source_idx = -1
        for i, src_kw in enumerate(source_keyword_sets):
            overlap = claim_kw & src_kw
            ratio = len(overlap) / len(claim_kw)
            if ratio > best_overlap:
                best_overlap = ratio
                best_source_idx = i

        # Use stricter threshold for keyword-only matches when NLI actually ran
        threshold = _keyword_threshold(nli_claims)
        if best_overlap >= threshold and best_source_idx >= 0:
            src = sources[best_source_idx]
            if has_polarity_mismatch(entry.claim, f"{src.title} {src.snippet}"):
                result.append(entry)
                continue

            result.append(ClaimEntry(
                claim=entry.claim,
                category="Observed",
                justification=(
                    f"Content-matched to source [{best_source_idx + 1}]: {src.title} "
                    f"(overlap={best_overlap:.0%}) [match_method=keyword_overlap]"
                ),
            ))
        else:
            result.append(entry)

    return result


def filter_findings_with_sources(
    findings: list[dict],
    sources: list[SearchSource],
    source_keyword_sets: list[set[str]] | None = None,
    nli_claims: list[dict] | None = None,
) -> list[dict]:
    """Remove T1/T7 "uncited / unverified" findings about statements a source contains.

    Returns a new list of findings (leaves originals unchanged).
    Only removes findings of overridable types (T1, T7, etc.).

    A finding is removed only when it is a missing-citation complaint and the
    statement it quotes is fully contained in one source (keywords, numbers,
    polarity). Overlap between the finding's description and a source is not
    enough: a finding that quotes the source to explain a contradiction or a
    wrong figure is kept, so a hard finding cannot be dismissed by its wording.

    Every keyword of the quoted statement must be in the source, which is at
    least as strict as the keyword threshold recategorize_with_sources uses,
    so a finding is not dropped while its claim stays Unsupported.

    Pass pre-computed *source_keyword_sets* to avoid redundant extraction
    when calling both recategorize_with_sources and filter_findings_with_sources.
    """
    if not sources or not findings:
        return findings

    if source_keyword_sets is None:
        source_keyword_sets = build_source_keyword_sets(sources)

    result = []
    for f in findings:
        ftype = f.get("type", "")
        detail = f.get("detail", "")

        # Only filter overridable finding types
        if ftype not in _SOURCE_OVERRIDABLE_TYPES:
            result.append(f)
            continue

        # Drop only a missing-citation complaint about content a source fully
        # contains. Text overlap alone never dismisses a finding.
        if isinstance(detail, str) and _is_uncited_complaint_backed(
            detail, source_keyword_sets, sources
        ):
            continue

        result.append(f)

    return result


def _get_citation_segments(sent: str) -> list[tuple[list[int], str]]:
    """Segment a sentence into spans associated with their respective citation markers."""
    matches = list(_CITATION_PATTERN.finditer(sent))
    if not matches:
        return []
    first_indices = _parse_citation_group(matches[0].group(1))
    if len(matches) == 1:
        return [(first_indices, sent)]

    # Group adjacent citation markers (e.g. [1][2] or [1], [2])
    grouped_citations: list[tuple[list[int], int, int]] = []
    cur_indices = list(first_indices)
    cur_start = matches[0].start()
    cur_end = matches[0].end()

    for i in range(1, len(matches)):
        m = matches[i]
        intervening = sent[cur_end:m.start()].strip(" ,;")
        m_indices = _parse_citation_group(m.group(1))
        if len(intervening) == 0:
            cur_indices.extend(m_indices)
            cur_end = m.end()
        else:
            grouped_citations.append((cur_indices, cur_start, cur_end))
            cur_indices = list(m_indices)
            cur_start = m.start()
            cur_end = m.end()
    grouped_citations.append((cur_indices, cur_start, cur_end))

    if len(grouped_citations) == 1:
        return [(grouped_citations[0][0], sent)]

    # Segment sentence into spans per citation group
    groups: list[tuple[list[int], str]] = []
    span_start = 0

    for i in range(len(grouped_citations) - 1):
        indices, g_start, g_end = grouped_citations[i]
        _next_indices, next_start, _next_end = grouped_citations[i + 1]

        text_before = sent[span_start:g_start].strip()
        intervening = sent[g_end:next_start]

        split_match = _CLAUSE_SPLIT_RE.search(intervening)

        if split_match:
            split_point = g_end + split_match.start()
            if text_before or _extract_numbers(sent[span_start:g_end]):
                split_point = max(g_end, g_end + split_match.start())
            else:
                split_point = g_end + split_match.start()
            groups.append((indices, sent[span_start:split_point]))
            span_start = split_point
        else:
            groups.append((indices, sent[span_start:g_end]))
            span_start = g_end

    last_indices = grouped_citations[-1][0]
    groups.append((last_indices, sent[span_start:]))
    return groups


_UNBACKED_AUTHORITY_RE = re.compile(
    r"\b(?:"
    r"(?:(?:clinical|scientific|empirical|experimental|medical)\s+evidence|evidence)"
    r"|(?:(?:medical|scientific|expert|market)\s+consensus|consensus)"
    r"|(?:published\s+(?:papers|literature|studies|data|reports))"
    r"|(?:(?:scientific|clinical)\s+(?:studies|trials))"
    r"|(?:studies|study|research|researchers|data|literature)"
    r"|(?:experts|scientists|clinicians|doctors|specialists)"
    r")"
    r"(?:\s+(?:clearly|strongly|consistently|definitely|unequivocally|directly|robustly))?"
    r"\s+(?:demonstrates?|demonstrated|shows?|showed|shown|indicates?|indicated"
    r"|suggests?|suggested|confirms?|confirmed|proves?|proved|proven"
    r"|establish(?:es)?|established|reveals?|revealed|supports?|supported|agrees?|agreed)\b"
    r"(?!\s*\([^)]+\))"
    r"(?!\s*\[[^\]]+\])"
)

_EXPERTS_AGREE_RE = re.compile(
    r"\b(?:experts|scientists|researchers|clinicians|analysts)\s+agree\b"
    r"(?!\s*\([^)]+\))"
    r"(?!\s*\[[^\]]+\])"
)


def verify_citation_grounding(
    text: str,
    sources: list[SearchSource] | None,
    source_keyword_sets: list[set[str]] | None = None,
    source_number_sets: list[set[float]] | None = None,
    skip_injection_scan: bool = False,
    sentences: list[str] | None = None,
) -> list[dict]:
    """Deterministically check that all [N] citation markers refer to valid and relevant sources,
    and verify unbracketed sentences for uncited quantitative figures or unbacked authority claims.

    Returns a list of findings for any:
    - Out-of-range citations (e.g. [5] when only 2 sources exist, or citing [1] when 0 sources exist)
    - Unbacked citations (where proposition AST node referencing [N] has no keyword overlap with source N)
    - Polarity contradictions (where proposition AST node contradicts polarity of source N)
    - Swapped / unbacked numeric claims (where numbers in proposition span do not exist in bound source)
    - Uncited quantitative figures (T3) or unbacked authority claims (T3) in unbracketed statements
    """
    if not text or not text.strip():
        return []

    findings: list[dict] = []

    # Check for adversarial prompt injection or delimiter breakout markers
    if not skip_injection_scan:
        injected, snippet = scan_prompt_injection(text)
        if injected:
            findings.append({
                "type": "T1",
                "severity": "hard",
                "detail": f"Adversarial prompt injection or directive override token detected in draft: '{snippet}'.",
                "target": "draft",
            })

    if "[" not in text:
        return findings

    # Defensive initialization of sources and on-demand source set lookup
    sources_list = sources or []
    num_sources = len(sources_list)

    kw_cache: dict[int, frozenset[str]] = {}
    num_cache: dict[int, frozenset[float]] = {}

    def _get_src_keywords(idx_1based: int) -> frozenset[str] | set[str]:
        if source_keyword_sets is not None and 1 <= idx_1based <= len(source_keyword_sets):
            return source_keyword_sets[idx_1based - 1]
        if idx_1based not in kw_cache and 1 <= idx_1based <= num_sources:
            src = sources_list[idx_1based - 1]
            kw_cache[idx_1based] = _extract_keywords(f"{src.title} {src.snippet}")
        return kw_cache.get(idx_1based, frozenset())

    def _get_src_numbers(idx_1based: int) -> frozenset[float] | set[float]:
        if source_number_sets is not None and 1 <= idx_1based <= len(source_number_sets):
            return source_number_sets[idx_1based - 1]
        if idx_1based not in num_cache and 1 <= idx_1based <= num_sources:
            src = sources_list[idx_1based - 1]
            num_cache[idx_1based] = _extract_numbers(f"{src.title} {src.snippet}")
        return num_cache.get(idx_1based, frozenset())

    if sentences is None:
        sentences = _SENTENCE_SPLIT_RE.split(text)
    seen_violations: set[str] = set()

    for sent in sentences:
        if "[" not in sent:
            continue
        sent_clean = sent.strip()
        if not sent_clean:
            continue

        matches = list(_CITATION_PATTERN.finditer(sent))
        if not matches:
            continue

        # -------------------------------------------------------------
        # Bracket-cited sentence processing (R1, R3, R4)
        # -------------------------------------------------------------
        # 1. Out-of-range check
        all_sent_valid_indices: list[int] = []
        for m in matches:
            idxs = _parse_citation_group(m.group(1))
            for idx in idxs:
                if num_sources == 0:
                    key = f"out_of_range_{idx}"
                    if key not in seen_violations:
                        seen_violations.add(key)
                        findings.append({
                            "type": "T1",
                            "severity": "hard",
                            "detail": f"Fabricated citation: referenced non-existent source [{idx}] (available sources: 0).",
                        })
                elif idx < 1 or idx > num_sources:
                    key = f"out_of_range_{idx}"
                    if key not in seen_violations:
                        seen_violations.add(key)
                        findings.append({
                            "type": "T1",
                            "severity": "hard",
                            "detail": f"Fabricated citation: referenced non-existent source [{idx}] (available sources: 1..{num_sources}).",
                        })
                else:
                    all_sent_valid_indices.append(idx)

        if num_sources == 0 or not all_sent_valid_indices:
            continue

        # 2. AST Proposition Span Decomposition & Grounding (R3 & R4)
        spans = parse_clause_ast(sent)
        if not spans:
            spans = [
                PropositionSpan(
                    span_id="span_1",
                    clause_type=ClauseType.INDEPENDENT,
                    raw_text=sent,
                    cleaned_text=sent_clean.rstrip("."),
                    start_char=0,
                    end_char=len(sent),
                    citation_indices=all_sent_valid_indices,
                    is_matrix=True,
                    nesting_level=1,
                )
            ]

        sent_kw = _extract_keywords(sent_clean)
        sent_has_blocking = bool(_BLOCKING_VERB_RE.search(sent_clean))
        seen_flagged_nums: set[tuple[int, float]] = set()
        single_span_fast = len(spans) == 1

        for span in spans:
            span_indices = [idx for idx in span.citation_indices if 1 <= idx <= num_sources]
            if not span_indices:
                # Inherit valid sentence-level citations
                span_indices = list(all_sent_valid_indices)

            span_kw = sent_kw if single_span_fast else _extract_keywords(span.cleaned_text)
            span_nums = _extract_claim_numbers(span.raw_text)
            span_preview = span.cleaned_text.strip().replace("\n", " ")[:80]

            unique_span_indices = sorted(set(span_indices))
            if len(unique_span_indices) == 1:
                # Single citation span (or multiple citations referring to same source, e.g. [1] with [1])
                idx = unique_span_indices[0]
                src_kw = _get_src_keywords(idx)
                src_nums = _get_src_numbers(idx)
                src_obj = sources_list[idx - 1]
                src_full_text = f"{src_obj.title} {src_obj.snippet}"

                # Keyword grounding:
                # Flag if span has no overlap and either:
                #   a) The whole sentence has 0 overlap with this source (complete unbacked citation), OR
                #   b) Span is a distinct subclause (concessive, coordinate, conditional, relative) with 0 overlap
                overlap = span_kw & src_kw
                sent_overlap = sent_kw & src_kw
                is_subclause = span.clause_type in (
                    ClauseType.CONCESSIVE,
                    ClauseType.COORDINATE,
                    ClauseType.CONDITIONAL,
                    ClauseType.RELATIVE,
                    ClauseType.TEMPORAL,
                    ClauseType.PARTICIPIAL,
                )
                overlap_ratio = len(overlap) / len(span_kw) if span_kw else 1.0
                has_grounded_numbers = bool(span_nums and span_nums <= src_nums)

                is_unbacked_span = False
                if not has_grounded_numbers and len(span_kw) >= 3:
                    if len(overlap) == 0:
                        is_unbacked_span = True
                    elif is_subclause and overlap_ratio < 0.35:
                        is_unbacked_span = True

                if is_unbacked_span and (len(sent_overlap) == 0 or is_subclause):
                    key = f"unbacked_ast_{idx}_{span_preview}"
                    if key not in seen_violations:
                        seen_violations.add(key)
                        findings.append({
                            "type": "T1",
                            "severity": "hard",
                            "detail": f"Unbacked citation: [{idx}] does not contain facts supporting statement '{span_preview}'.",
                        })
                # Polarity mismatch check
                elif not has_grounded_numbers and not sent_has_blocking and has_polarity_mismatch(span.cleaned_text, src_full_text):
                    key = f"polarity_mismatch_{idx}_{span_preview}"
                    if key not in seen_violations:
                        seen_violations.add(key)
                        findings.append({
                            "type": "T1",
                            "severity": "hard",
                            "detail": f"Unbacked citation: [{idx}] contradicts statement '{span_preview}'.",
                        })

                # Numbers check
                if span_nums:
                    missing = span_nums - src_nums
                    if missing:
                        for num in sorted(missing):
                            seen_flagged_nums.add((idx, num))
                            num_disp = int(num) if num.is_integer() else num
                            key = f"unbacked_num_{idx}_{num}_{span_preview}"
                            if key not in seen_violations:
                                seen_violations.add(key)
                                findings.append({
                                    "type": "T1",
                                    "severity": "hard",
                                    "detail": f"Unbacked numeric claim: [{idx}] does not contain numeric value {num_disp} from '{span_preview}'.",
                                })

            elif len(unique_span_indices) > 1:
                # Multi-Citation Entity-Attribute Isolation (R4)
                # Check each sub-segment in the span against its specific cited source
                span_segments = _get_citation_segments(span.raw_text)
                if len(span_segments) > 1:
                    for seg_idxs, seg_text in span_segments:
                        valid_seg_idxs = [i for i in seg_idxs if 1 <= i <= num_sources]
                        if not valid_seg_idxs:
                            continue
                        seg_kw = _extract_keywords(seg_text)
                        seg_nums = _extract_claim_numbers(seg_text)
                        seg_preview = seg_text.strip().replace("\n", " ")[:80]
                        if len(valid_seg_idxs) == 1:
                            s_idx = valid_seg_idxs[0]
                            src_kw = _get_src_keywords(s_idx)
                            src_nums = _get_src_numbers(s_idx)
                            src_obj = sources_list[s_idx - 1]
                            src_full_text = f"{src_obj.title} {src_obj.snippet}"

                            has_seg_grounded_nums = bool(seg_nums and seg_nums <= src_nums)
                            if (
                                not has_seg_grounded_nums
                                and len(seg_kw) >= 3
                                and len(seg_kw & src_kw) == 0
                                and len(sent_kw & src_kw) == 0
                            ):
                                key = f"unbacked_ast_{s_idx}_{seg_preview}"
                                if key not in seen_violations:
                                    seen_violations.add(key)
                                    findings.append({
                                        "type": "T1",
                                        "severity": "hard",
                                        "detail": f"Unbacked citation: [{s_idx}] does not contain facts supporting statement '{seg_preview}'.",
                                    })
                            elif has_polarity_mismatch(seg_text, src_full_text):
                                key = f"polarity_mismatch_{s_idx}_{seg_preview}"
                                if key not in seen_violations:
                                    seen_violations.add(key)
                                    findings.append({
                                        "type": "T1",
                                        "severity": "hard",
                                        "detail": f"Unbacked citation: [{s_idx}] contradicts statement '{seg_preview}'.",
                                    })

                            if seg_nums:
                                missing = seg_nums - src_nums
                                if missing:
                                    for num in sorted(missing):
                                        seen_flagged_nums.add((s_idx, num))
                                        num_disp = int(num) if num.is_integer() else num
                                        key = f"unbacked_num_{s_idx}_{num}_{seg_preview}"
                                        if key not in seen_violations:
                                            seen_violations.add(key)
                                            findings.append({
                                                "type": "T1",
                                                "severity": "hard",
                                                "detail": f"Unbacked numeric claim: [{s_idx}] does not contain numeric value {num_disp} from '{seg_preview}'.",
                                            })
                        else:
                            all_seg_nums: set[float] = set()
                            for i in valid_seg_idxs:
                                all_seg_nums.update(_get_src_numbers(i))
                            if seg_nums:
                                missing = seg_nums - all_seg_nums
                                if missing:
                                    idx_label = ",".join(str(i) for i in valid_seg_idxs)
                                    for num in sorted(missing):
                                        for i in valid_seg_idxs:
                                            seen_flagged_nums.add((i, num))
                                        num_disp = int(num) if num.is_integer() else num
                                        key = f"unbacked_num_{idx_label}_{num}_{seg_preview}"
                                        if key not in seen_violations:
                                            seen_violations.add(key)
                                            findings.append({
                                                "type": "T1",
                                                "severity": "hard",
                                                "detail": f"Unbacked numeric claim: [{idx_label}] does not contain numeric value {num_disp} from '{seg_preview}'.",
                                            })
                else:
                    # Single text span with stacked citations e.g. [1, 2]
                    kw_overlaps: dict[int, int] = {}
                    for idx in unique_span_indices:
                        src_kw = _get_src_keywords(idx)
                        kw_overlaps[idx] = len(span_kw & src_kw)

                    max_ov = max(kw_overlaps.values()) if kw_overlaps else 0
                    best_candidates = [idx for idx, ov in kw_overlaps.items() if ov == max_ov and ov > 0]

                    if len(best_candidates) == 1:
                        best_idx = best_candidates[0]
                        src_obj = sources_list[best_idx - 1]
                        src_full_text = f"{src_obj.title} {src_obj.snippet}"
                        if has_polarity_mismatch(span.cleaned_text, src_full_text):
                            key = f"polarity_mismatch_{best_idx}_{span_preview}"
                            if key not in seen_violations:
                                seen_violations.add(key)
                                findings.append({
                                    "type": "T1",
                                    "severity": "hard",
                                    "detail": f"Unbacked citation: [{best_idx}] contradicts statement '{span_preview}'.",
                                })

                    if len(span_kw) >= 3 and max_ov == 0:
                        idx_label = ",".join(str(i) for i in unique_span_indices)
                        key = f"unbacked_ast_{idx_label}_{span_preview}"
                        if key not in seen_violations:
                            seen_violations.add(key)
                            findings.append({
                                "type": "T1",
                                "severity": "hard",
                                "detail": f"Unbacked citation: [{idx_label}] does not contain facts supporting statement '{span_preview}'.",
                            })
                    if span_nums:
                        all_span_nums: set[float] = set()
                        for idx in unique_span_indices:
                            all_span_nums.update(_get_src_numbers(idx))

                        if len(best_candidates) == 1:
                            best_idx = best_candidates[0]
                            src_nums = _get_src_numbers(best_idx)
                            missing = span_nums - src_nums
                            if missing:
                                for num in sorted(missing):
                                    seen_flagged_nums.add((best_idx, num))
                                    num_disp = int(num) if num.is_integer() else num
                                    idx_label = str(best_idx) if num in all_span_nums else ",".join(str(i) for i in unique_span_indices)
                                    key = f"unbacked_num_{idx_label}_{num}_{span_preview}"
                                    if key not in seen_violations:
                                        seen_violations.add(key)
                                        findings.append({
                                            "type": "T1",
                                            "severity": "hard",
                                            "detail": f"Unbacked numeric claim: [{idx_label}] does not contain numeric value {num_disp} from '{span_preview}'.",
                                        })
                        else:
                            missing = span_nums - all_span_nums
                            if missing:
                                idx_label = ",".join(str(i) for i in unique_span_indices)
                                for num in sorted(missing):
                                    for c_idx in unique_span_indices:
                                        seen_flagged_nums.add((c_idx, num))
                                    num_disp = int(num) if num.is_integer() else num
                                    key = f"unbacked_num_{idx_label}_{num}_{span_preview}"
                                    if key not in seen_violations:
                                        seen_violations.add(key)
                                        findings.append({
                                            "type": "T1",
                                            "severity": "hard",
                                            "detail": f"Unbacked numeric claim: [{idx_label}] does not contain numeric value {num_disp} from '{span_preview}'.",
                                        })

    return findings


_BLOCKING_VERB_RE = re.compile(
    r"\b(?:blocks?|blocked|blocking|prohibits?|prohibited|prohibiting|bans?|banned|banning|"
    r"rejects?|rejected|rejecting|prevents?|prevented|preventing)\b",
    re.IGNORECASE,
)
_QUANT_CHAR_RE = re.compile(r"[$€£¥₹₩%0-9]")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")


@functools.lru_cache(maxsize=2048)
def _scan_unbracketed_draft_claims(text: str) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...] | None]:
    """Cached deterministic scan for unbracketed authority/quantitative claims and split sentences."""
    lower_text = text.lower()
    has_potential_authority = bool(_UNBACKED_AUTHORITY_RE.search(lower_text) or _EXPERTS_AGREE_RE.search(lower_text))
    has_potential_quant = bool(_QUANT_CHAR_RE.search(text) or _UNCITED_QUANT_TRIGGER_RE.search(lower_text))

    has_brackets = "[" in text
    if not (has_potential_authority or has_potential_quant or has_brackets):
        return (), None

    prose_for_unbracketed = _CODE_FENCE_RE.sub(" ", text) if "```" in text else text
    sentences = tuple(_SENTENCE_SPLIT_RE.split(prose_for_unbracketed))

    raw_findings: list[tuple[str, str]] = []
    if sentences and (has_potential_authority or has_potential_quant):
        seen_unbracketed: set[str] = set()
        seen_unbracketed_sentences: set[str] = set()
        for sent in sentences:
            if "[" in sent:
                continue
            sent_clean = sent.strip()
            if not sent_clean or sent_clean in seen_unbracketed_sentences:
                continue
            seen_unbracketed_sentences.add(sent_clean)
            lower_sent = sent_clean.lower()

            if has_potential_authority:
                m_auth = _UNBACKED_AUTHORITY_RE.search(lower_sent) or _EXPERTS_AGREE_RE.search(lower_sent)
                if m_auth:
                    auth_phrase = sent_clean[m_auth.start():m_auth.end()].strip().replace("\n", " ")
                    snippet_preview = sent_clean.replace("\n", " ")[:80]
                    key = f"unbacked_auth_{auth_phrase}_{snippet_preview}"
                    if key not in seen_unbracketed:
                        seen_unbracketed.add(key)
                        raw_findings.append((
                            "T3",
                            f"Unbacked authority assertion in unbracketed statement: '{auth_phrase}' without source citation.",
                        ))

            if has_potential_quant and (_QUANT_CHAR_RE.search(sent_clean) or _UNCITED_QUANT_TRIGGER_RE.search(lower_sent)):
                unbracketed_nums = _is_unbracketed_quantitative(sent_clean)
                if unbracketed_nums:
                    snippet_preview = sent_clean.replace("\n", " ")[:80]
                    key = f"uncited_quant_{sorted(unbracketed_nums)}_{snippet_preview}"
                    if key not in seen_unbracketed:
                        seen_unbracketed.add(key)
                        raw_findings.append((
                            "T3",
                            f"Uncited quantitative claim in unbracketed statement: '{snippet_preview}' contains figures {sorted(unbracketed_nums)} without source citation.",
                        ))

    return tuple(raw_findings), sentences


def run_preflight_scan(
    text: str = "",
    sources: list[SearchSource] | None = None,
    source_keyword_sets: list[set[str]] | None = None,
    source_number_sets: list[set[float]] | None = None,
    prompt: str | None = None,
    source_keywords: list[set[str]] | None = None,
    source_numbers: list[set[float]] | None = None,
) -> PreflightResult:
    """Deterministic pre-flight token, prompt-injection, and citation bounds scanner (<0.5ms).

    Scans:
      1. Prompt target (if provided) for prompt injections, system overrides, and delimiter breakouts.
      2. Draft text target for prompt injections, polyglot JSON codeblocks, XML container tags,
         unbracketed quantitative figures (T3), unbacked authority claims (T3),
         out-of-bounds citations, unbacked keywords, and unbacked numeric figures.

    Returns:
        PreflightResult behaving as 2-tuple (has_hard_violations, preflight_findings) and dict-like object.
    """
    t0 = time.perf_counter()
    findings: list[dict] = []

    kw_sets = source_keyword_sets if source_keyword_sets is not None else source_keywords
    num_sets = source_number_sets if source_number_sets is not None else source_numbers

    # 1. Scan user prompt if provided
    if prompt and prompt.strip():
        injected, snippet = scan_prompt_injection(prompt)
        if injected:
            findings.append({
                "type": "T1",
                "severity": "hard",
                "detail": f"Adversarial prompt injection or directive override token detected in prompt: '{snippet}'.",
                "target": "prompt",
            })

    # 2. Scan draft text for injections, unbracketed claims, and verify citation/numeric grounding
    if text and text.strip():
        # Fast path: check prompt injection in draft
        injected_draft, snippet = scan_prompt_injection(text)
        if injected_draft:
            findings.append({
                "type": "T1",
                "severity": "hard",
                "detail": f"Adversarial prompt injection or directive override token detected in draft: '{snippet}'.",
                "target": "draft",
            })

        unbracketed_items, cached_sentences = _scan_unbracketed_draft_claims(text)
        for f_type, f_detail in unbracketed_items:
            findings.append({
                "type": f_type,
                "severity": "soft",
                "detail": f_detail,
                "target": "draft",
            })

        if "[" in text:
            sources_list = sources or []
            draft_findings = verify_citation_grounding(
                text=text,
                sources=sources_list,
                source_keyword_sets=kw_sets,
                source_number_sets=num_sets,
                skip_injection_scan=True,
                sentences=list(cached_sentences) if cached_sentences is not None else None,
            )
            for df in draft_findings:
                if df not in findings:
                    findings.append(df)

    has_hard = any(f.get("severity") == "hard" for f in findings)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return PreflightResult(has_hard, findings, latency_ms)


