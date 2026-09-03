"""Surgical clause excision and grammatical sentence reconstitution."""
from __future__ import annotations

import re

from pipeline.ast.spans import PropositionSpan
from pipeline.sanitizer import clean_grammar_and_punctuation
_FINITE_VERB_PREFIXES = frozenset({
    "is", "was", "are", "were", "am", "be", "been", "being",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "has", "have", "had", "having",
    "does", "do", "did",
    "remains", "remained", "became", "becomes", "seems", "seemed", "appears", "appeared",
    "reduced", "reduces", "cured", "cures", "demonstrated", "demonstrates",
    "showed", "shows", "improved", "improves", "failed", "fails",
    "achieved", "achieves", "reported", "reports", "decreased", "decreases",
    "increased", "increases", "prevented", "prevents", "resulted", "results",
    "enabled", "enables", "requires", "required", "prohibits", "prohibited",
    "indicated", "indicates", "suggested", "suggests", "confirms", "confirmed",
})


_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[a-zA-Z0-9\]\)\'\"])[.!?](?=\s+|$)")


def disentangle_and_excise(
    text: str,
    unbacked_span_ids: set[str],
    spans: list[PropositionSpan],
) -> str:
    """Surgically excises unbacked sub-clauses and reconstitutes grammatical sentences."""
    if not text or not text.strip() or not spans:
        return ""

    retained_spans = [s for s in spans if s.span_id not in unbacked_span_ids]
    if not retained_spans:
        return ""

    if len(retained_spans) == len(spans):
        res = clean_grammar_and_punctuation(text)
        if res and not res.endswith((".", "!", "?")):
            res += "."
        return res

    # Group original spans into sentence lists
    sent_span_groups: list[list[PropositionSpan]] = [[]]
    for idx, s in enumerate(spans):
        if idx > 0:
            prev_s = spans[idx - 1]
            intervening = text[prev_s.end_char:s.start_char]
            if (
                ("\n" in intervening)
                or (("." in prev_s.raw_text or "!" in prev_s.raw_text or "?" in prev_s.raw_text) and bool(_SENTENCE_BOUNDARY_RE.search(prev_s.raw_text)))
                or (("." in intervening or "!" in intervening or "?" in intervening) and bool(_SENTENCE_BOUNDARY_RE.search(intervening)))
            ):
                sent_span_groups.append([])
        sent_span_groups[-1].append(s)

    reconstituted_sentences: list[str] = []

    for group in sent_span_groups:
        retained_in_group = [s for s in group if s.span_id not in unbacked_span_ids]
        if not retained_in_group:
            continue

        group_has_matrix = any(s.is_matrix for s in retained_in_group)
        retained_segments: list[str] = []

        for idx, span in enumerate(retained_in_group):
            if not group_has_matrix and span.subordinator and idx == 0:
                # Matrix excised in this sentence: promote first subordinate clause to standalone declarative
                retained_segments.append(span.cleaned_text)
            else:
                clean_raw = span.raw_text.strip(" ,;:\n—")
                retained_segments.append(clean_raw)

        if not retained_segments:
            continue

        first_seg = retained_segments[0].rstrip(" ,;:\n—")
        if first_seg and first_seg[0].islower() and not first_seg.startswith(("http", "www")):
            first_seg = first_seg[0].upper() + first_seg[1:]
        sent_res = first_seg

        for i in range(1, len(retained_segments)):
            seg = retained_segments[i]
            s = seg.strip(" ,;:\n—")
            if not s:
                continue
            first_word = s.split()[0].lower() if s.split() else ""
            if first_word in _FINITE_VERB_PREFIXES:
                s_verb = s[0].lower() + s[1:] if s[0].isupper() and first_word in _FINITE_VERB_PREFIXES else s
                sent_res += " " + s_verb
            else:
                sent_res += ", " + s

        cleaned_sent = clean_grammar_and_punctuation(sent_res)
        if cleaned_sent:
            if not cleaned_sent.endswith((".", "!", "?")):
                cleaned_sent += "."
            reconstituted_sentences.append(cleaned_sent)

    if not reconstituted_sentences:
        return ""

    if len(reconstituted_sentences) == 1:
        return reconstituted_sentences[0]

    return " ".join(reconstituted_sentences)



