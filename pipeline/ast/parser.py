"""Hierarchical proposition clause AST parser for compound and complex sentences."""
from __future__ import annotations

import functools
import re

from pipeline.ast.spans import ClauseType, PropositionSpan
from pipeline.shield.citations import _CITATION_PATTERN, _parse_citation_group
_SUBORD_MAP = [
    (r"\b(notwithstanding that|in spite of|even though|although|though|whereas|despite)\b", ClauseType.CONCESSIVE),
    (r"\b(on condition that|in the event that|provided that|providing that|as long as|even if|insofar as|given that|assuming that|unless|if|because)\b", ClauseType.CONDITIONAL),
    (r"\b(as soon as|whenever|before|after|since|until|while|when|once|upon)\b", ClauseType.TEMPORAL),
    (r"\b(whereby|wherein|which|whose|whom|where|who)\b", ClauseType.RELATIVE),
    (r"\b(and|but|or|nor|so|yet)\b", ClauseType.COORDINATE),
]

_SUB_PATTERN = re.compile(
    r"(?:^|(?<=[\s,;—\"(]))\b("
    r"notwithstanding that|even though|in spite of|provided that|providing that|"
    r"on condition that|in the event that|as long as|as soon as|even if|insofar as|"
    r"given that|assuming that|although|though|whereas|despite|unless|because|"
    r"while|when|whenever|after|before|since|until|once|upon|"
    r"which|who|whom|whose|where|whereby|wherein|"
    r"(?:and|but|or|nor|so|yet)\s+(?=(?:(?:[a-zA-Z0-9]+\s+){1,3}(?:is|are|was|were|has|have|had|did|does|do|can|could|will|would|achieved|recorded|admitted|showed|grew|cost|prevented|reduced|enrolled|reached|completed|excelled|supported|failed|proved|demonstrated|indicates|reveals)|(?:is|are|was|were|has|have|had|did|does|do|can|could|will|would|achieved|recorded|admitted|showed|grew|cost|prevented|reduced|enrolled|reached|completed|excelled|supported|failed|proved|demonstrated|indicates|reveals)\b))"
    r")\b",
    re.IGNORECASE,
)


_DELIMITER_PATTERN = re.compile(r"(?:,\s+(?![0-9])|;(?![^\[\]]*\])|[—\n]+|\s+--\s+|(?<=[.!?])\s+)")
_DETERMINER_PREFIX_RE = re.compile(r"^(?:the|a|an|this|that|these|those|our|their|its|every|each|some|any|no)\b", re.IGNORECASE)
_PARTICIPIAL_START_RE = re.compile(r"^(having(?:\s+been)?\s+\w+|being\s+\w+)\b", re.IGNORECASE)
_START_SUBORD_RE = re.compile(
    r"^(?:"
    r"(?P<concessive>notwithstanding that|in spite of|even though|although|though|whereas|despite)|"
    r"(?P<conditional>on condition that|in the event that|provided that|providing that|as long as|even if|insofar as|given that|assuming that|unless|if|because)|"
    r"(?P<temporal>as soon as|whenever|before|after|since|until|while|when|once|upon)|"
    r"(?P<relative>whereby|wherein|which|whose|whom|where|who)|"
    r"(?P<coordinate>and|but|or|nor|so|yet)"
    r")\b",
    re.IGNORECASE,
)
_GROUP_TO_TYPE = {
    "concessive": ClauseType.CONCESSIVE,
    "conditional": ClauseType.CONDITIONAL,
    "temporal": ClauseType.TEMPORAL,
    "relative": ClauseType.RELATIVE,
    "coordinate": ClauseType.COORDINATE,
}
_RELATIVE_SEARCH_RE = re.compile(r"\b(whereby|wherein|which|whose|whom|where|who)\b", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[a-zA-Z0-9\]\)\x27\"])[.!?](?=\s+|$)")


@functools.lru_cache(maxsize=4096)
def parse_clause_ast(sentence: str) -> list[PropositionSpan]:
    """Deterministically decomposes complex sentence into hierarchical PropositionSpan AST nodes."""
    if not sentence or not sentence.strip():
        return []

    s_clean = sentence.strip()
    if not s_clean:
        return []

    raw_segments: list[tuple[int, int, str]] = []
    last_end = 0
    for m in _DELIMITER_PATTERN.finditer(sentence):
        start = m.start()
        if start > last_end:
            seg = sentence[last_end:start]
            if seg.strip():
                raw_segments.append((last_end, start, seg))
        last_end = m.end()
    if last_end < len(sentence):
        seg = sentence[last_end:]
        if seg.strip():
            raw_segments.append((last_end, len(sentence), seg))

    if not raw_segments:
        start_char = sentence.find(s_clean)
        end_char = start_char + len(s_clean) if start_char != -1 else len(sentence)
        citations: list[int] = []
        if "[" in sentence:
            for m in _CITATION_PATTERN.finditer(sentence):
                citations.extend(_parse_citation_group(m.group(1)))
        return [
            PropositionSpan(
                span_id="span_1",
                clause_type=ClauseType.INDEPENDENT,
                raw_text=sentence[start_char:end_char],
                cleaned_text=s_clean.rstrip("."),
                start_char=start_char,
                end_char=end_char,
                citation_indices=citations,
                is_matrix=True,
                nesting_level=1,
            )
        ]

    expanded_segments: list[tuple[int, int, str]] = []
    for start, end, seg in raw_segments:
        sub_matches = list(_SUB_PATTERN.finditer(seg))
        if not sub_matches:
            expanded_segments.append((start, end, seg))
        else:
            prev_sub_start = 0
            for m in sub_matches:
                s_pos = m.start(1)
                if s_pos > prev_sub_start:
                    prefix_seg = seg[prev_sub_start:s_pos]
                    if prefix_seg.strip():
                        expanded_segments.append((start + prev_sub_start, start + s_pos, prefix_seg))
                prev_sub_start = s_pos
            tail_seg = seg[prev_sub_start:]
            if tail_seg.strip():
                expanded_segments.append((start + prev_sub_start, end, tail_seg))

    parsed_infos = []
    for start, end, seg in expanded_segments:
        seg_trimmed = seg.strip(" ,;:\n—\"()")
        seg_type = ClauseType.INDEPENDENT
        matched_subord = None

        prefix = seg_trimmed[:40]
        m = _START_SUBORD_RE.match(prefix)
        if m:
            seg_type = _GROUP_TO_TYPE[m.lastgroup]
            matched_subord = m.group(0).lower()
        elif not _DETERMINER_PREFIX_RE.match(prefix):
            m_part = _PARTICIPIAL_START_RE.match(prefix)
            if m_part:
                seg_type = ClauseType.PARTICIPIAL
                matched_subord = m_part.group(1).lower()

        # Relative pronouns in first half of clause
        if seg_type == ClauseType.INDEPENDENT:
            m_rel = _RELATIVE_SEARCH_RE.search(seg_trimmed)
            if m_rel and m_rel.start() < len(seg_trimmed) // 2:
                seg_type = ClauseType.RELATIVE
                matched_subord = m_rel.group(1).lower()

        parsed_infos.append((start, end, seg, seg_trimmed, seg_type, matched_subord))

    # Group segments by sentence to assign matrix clause per sentence
    sent_groups: list[list[int]] = [[]]
    for idx, (start, end, seg, seg_trimmed, seg_type, matched_subord) in enumerate(parsed_infos):
        if idx > 0:
            _, prev_end, prev_seg, _, _, _ = parsed_infos[idx - 1]
            intervening = sentence[prev_end:start]
            if (
                ("\n" in intervening)
                or (("." in prev_seg or "!" in prev_seg or "?" in prev_seg) and bool(_SENTENCE_BOUNDARY_RE.search(prev_seg)))
                or (("." in intervening or "!" in intervening or "?" in intervening) and bool(_SENTENCE_BOUNDARY_RE.search(intervening)))
            ):
                sent_groups.append([])
        sent_groups[-1].append(idx)

    matrix_indices: set[int] = set()
    for group in sent_groups:
        if not group:
            continue
        indep_indices = [idx for idx in group if parsed_infos[idx][4] == ClauseType.INDEPENDENT]
        if indep_indices:
            best_idx = max(indep_indices, key=lambda i: len(parsed_infos[i][3]))
            matrix_indices.add(best_idx)
        else:
            matrix_indices.add(group[-1])

    spans: list[PropositionSpan] = []
    parent_id = None
    current_nesting = 1
    for i, (start, end, seg, seg_trimmed, seg_type, matched_subord) in enumerate(parsed_infos):
        span_id = f"span_{i+1}"
        c_indices: list[int] = []
        if "[" in seg:
            for m in _CITATION_PATTERN.finditer(seg):
                c_indices.extend(_parse_citation_group(m.group(1)))

        cleaned = seg_trimmed
        if matched_subord and cleaned.lower().startswith(matched_subord):
            cleaned = cleaned[len(matched_subord):].strip(" ,;:\n—\"()")

        if cleaned and cleaned[0].islower() and not cleaned.startswith(("http", "www")):
            cleaned = cleaned[0].upper() + cleaned[1:]

        is_matrix = (i in matrix_indices)
        if is_matrix:
            nesting = 1
        else:
            if i == 0:
                nesting = 2
            else:
                nesting = min(5, current_nesting + 1)
        current_nesting = max(current_nesting, nesting)

        span = PropositionSpan(
            span_id=span_id,
            clause_type=seg_type,
            raw_text=sentence[start:end],
            cleaned_text=cleaned or seg_trimmed,
            start_char=start,
            end_char=end,
            subordinator=matched_subord,
            citation_indices=c_indices,
            parent_span_id=parent_id if not is_matrix else None,
            is_matrix=is_matrix,
            nesting_level=nesting,
        )
        spans.append(span)
        if not is_matrix and parent_id is None or is_matrix:
            parent_id = span_id

    return spans


