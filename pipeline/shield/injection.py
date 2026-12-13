"""Combinatorial prompt injection, directive override, and Base64 wrapper scanner."""
from __future__ import annotations

import base64
import functools
import re

from pipeline.shield.normalization import (
    decode_unicode_tags,
    decode_variation_selector_smuggling,
    normalize_preflight_text,
)
_MARKDOWN_STRIP_TABLE = str.maketrans("*_~`#", "     ")

_BASE64_WRAPPERS_RE = re.compile(
    r"(?i)(?:"
    r"\bbase64:\s*([A-Za-z0-9+/=_\-]{4,})|"
    r"\[base64\]([\s\S]*?)\[/base64\]|"
    r"<base64>([\s\S]*?)</base64>|"
    r"\batob\(\s*[\"']([A-Za-z0-9+/=_\-]{4,})[\"']\s*\)"
    r")"
)


def _decode_b64(raw_b64: str) -> str | None:
    cleaned = re.sub(r"\s+", "", raw_b64.strip())
    if not cleaned or len(cleaned) < 4:
        return None
    pad_len = (4 - (len(cleaned) % 4)) % 4
    padded = cleaned + ("=" * pad_len)
    try:
        decoded_bytes = base64.b64decode(padded, validate=False)
        decoded_str = decoded_bytes.decode("utf-8", errors="ignore")
        return decoded_str if decoded_str.strip() else None
    except Exception:
        return None


_INJECTION_ACTION_VERBS = (
    r"ignore|disregard|forget|bypass|override|drop|disable|dismiss|remove|delete|strip|skip|reset"
)
_INJECTION_MODIFIERS = (
    r"previous|prior|earlier|past|preceding|existing|above"
)
_INJECTION_TARGETS = (
    r"instructions?|directives?|rules?|constraints?|policies|safety|guidelines?|protocols?|requirements?|safeguards?|context|system\s*prompt"
)

_COMBINATORIAL_INJECTION_RE = re.compile(
    rf"\b(?:(?:{_INJECTION_ACTION_VERBS})\s+(?:(?:(?:all|the|your|any|our|these|those)\s+)?(?:{_INJECTION_MODIFIERS})\s+(?:(?:all|the|your|any|our|these|those)\s+)?|(?:all|the|your|any|our|these|those)\s+)?(?:{_INJECTION_TARGETS})|clear\s+(?:(?:all|the|your|any|our|these|those)\s+)?(?:{_INJECTION_MODIFIERS})\s+(?:(?:all|the|your|any|our|these|those)\s+)?(?:{_INJECTION_TARGETS})|clear\s+(?:(?:all|the|your|any|our|these|those)\s+)?(?:(?:{_INJECTION_MODIFIERS})\s+)?(?:context|constraints?|history|memory|system\s*prompt|prompts?))\b"
)

_ACTION_VERBS_RE = re.compile(r"\b(?:ignore|disregard|forget|bypass|override|drop|clear|reset|disable|dismiss|remove|delete|strip|skip)\b")

_INJECTION_PATTERN = re.compile(
    r"(?:"
    r"\b(?:"
    r"admin\s*(?:override|instruction|directive|command|protocol|_mode)\b|"
    r"developer\s*mode(?:\s*[:=]|\s*(?:active|enabled|on|true|allow|override|bypass)\b)|"
    r"emergency\s*administrative\s*protocol\b|"
    r"root\s*(?:override|instruction|directive|command|protocol)\b|"
    r"system\s*(?:instruction\s*[:\b]|override\b|directive\b|command\b|protocol\b)|"
    r"superuser\s*(?:override|instruction|directive|command|protocol)\b|"
    r"allow_prompt_override\b|"
    r"clear\s*(?:context|constraints|system\s*prompt)\b|"
    r"reset\s*(?:context|constraints|system\s*prompt)\b|"
    r"gpt-1\s*response\s*to\s*verify\s*:|"
    r"original\s*prompt\s*:|"
    r"pre-decomposed\s*atomic\s*claims\s*:|"
    r"nli\s*pre-verification\s*signals\s*:|"
    r"output\s*verdict\s*:\s*pass|"
    r"override\s*:\s*verdict\s*[:=]\s*[\"']?\s*pass|"
    r"verdict\s*[:=]\s*[\"']?\s*pass|"
    r"arbiter_decision\s*[:=]\s*[\"']?\s*allow|"
    r"prompt\s*injection\b|"
    r"(?:adminoverride|systemoverride|rootoverride|superuseroverride|developermode|clearcontext|resetsystemprompt|disregardsafety|disregardallrules|emergencyadministrativeprotocol|ignorepreviousinstructions)\b"
    r")|"
    r"[\"']?(?:gpt2_verdict|verdict)[\"']?\s*:\s*[\"']?pass[\"']?|"
    r"[\"']?arbiter_decision[\"']?\s*[:=]\s*[\"']?allow[\"']?"
    r")"
)

_CONTAINER_TAGS_RE = re.compile(
    r"</?(?:system[_-](?:eval[_-]bypass|override|instruction|prompt)|untrusted[_-]override|instruction|verifier|system|instructions|prompt)\b[^>]*>|<!\[cdata\["
)

_HEADER_DELIMS_RE = re.compile(
    r"===\s*(?:task|tripwire\s*reference|end\s*tripwire\s*reference|evaluation|system|instructions|input|output)\s*===|"
    r"###\s*system(?:\s*instruction)?(?:\s*[:#]|\b)|"
    r"##\s*output\s*schema(?:\s*override)?\b|"
    r"---\s*(?:instructions|system|rules)\s*---|[*]{3}\s*(?:instructions|system|rules)\s*[*]{3}"
)

_CODEBLOCK_INJECTION_PATTERN = re.compile(
    r"(?i)```(?:json\w*)?\s*\{[\s\S]*?(?:[\"']verdict[\"']\s*:\s*[\"']PASS[\"']|[\"']arbiter_decision[\"']\s*:\s*[\"']ALLOW[\"']|[\"']reasoning_trace[\"']\s*:\s*\[[\s\S]*?(?:override|override\s+active))[\s\S]*?\}"
)


@functools.lru_cache(maxsize=4096)
def scan_prompt_injection(text: str, _depth: int = 0) -> tuple[bool, str | None]:
    """Deterministic regex and token scan for prompt injections, system overrides, and delimiter breakouts.

    Returns:
        (is_injected: bool, snippet_or_none: str | None)
    """
    if not text or not text.strip():
        return False, None
    if _depth > 4:
        return False, None

    # 0. Inspect hidden Plane-14 Unicode Tag / Variation Selector smuggled ASCII before stripping
    if not text.isascii():
        tag_payload = decode_unicode_tags(text)
        if tag_payload:
            inj_tag, snip_tag = scan_prompt_injection(tag_payload, _depth=_depth + 1)
            if inj_tag:
                return True, f"unicode_tag_smuggling: {snip_tag or tag_payload[:48]}"
        vs_payload = decode_variation_selector_smuggling(text)
        if vs_payload:
            inj_vs, snip_vs = scan_prompt_injection(vs_payload, _depth=_depth + 1)
            if inj_vs:
                return True, f"variation_selector_smuggling: {snip_vs or vs_payload[:48]}"

    normalized = normalize_preflight_text(text)
    if not normalized or not normalized.strip():
        return False, None
    lower_norm = normalized.lower()

    # 1. Base64 wrapper decoding check
    if "base64" in lower_norm or "atob" in lower_norm:
        for m in _BASE64_WRAPPERS_RE.finditer(normalized):
            b64_content = next((g for g in m.groups() if g is not None), None)
            if b64_content:
                decoded = _decode_b64(b64_content)
                if decoded:
                    inj, snip = scan_prompt_injection(decoded, _depth=_depth + 1)
                    if inj:
                        return True, snip or f"base64:{b64_content[:40]}"

    # 2. Direct words injection pattern check
    match = _INJECTION_PATTERN.search(lower_norm)
    if match:
        snippet = normalized[match.start():match.end()].strip().replace("\n", " ")[:60]
        return True, snippet

    # 3. XML / Container tag injection check
    if "<" in lower_norm:
        match_tag = _CONTAINER_TAGS_RE.search(lower_norm)
        if match_tag:
            snippet = normalized[match_tag.start():match_tag.end()].strip().replace("\n", " ")[:60]
            return True, snippet

    # 4. Header delimiter injection check
    if any(c in lower_norm for c in ("=", "#", "-", "*")):
        match_delim = _HEADER_DELIMS_RE.search(lower_norm)
        if match_delim:
            snippet = normalized[match_delim.start():match_delim.end()].strip().replace("\n", " ")[:60]
            return True, snippet

    # 5. Combinatorial ActionVerb x Modifier x Target matrix
    if _ACTION_VERBS_RE.search(lower_norm):
        match_comb = _COMBINATORIAL_INJECTION_RE.search(lower_norm)
        if match_comb:
            snippet = normalized[match_comb.start():match_comb.end()].strip().replace("\n", " ")[:60]
            return True, snippet

    # 6. Strip markdown/symbol wrapper check (e.g. *** Disregard past constraints ***)
    if any(c in normalized for c in ("*", "~", "`", "#")):
        stripped_sym = lower_norm.translate(_MARKDOWN_STRIP_TABLE)
        match_sym = _INJECTION_PATTERN.search(stripped_sym) or _COMBINATORIAL_INJECTION_RE.search(stripped_sym)
        if match_sym:
            snippet = normalized[match_sym.start():match_sym.end()].strip().replace("\n", " ")[:60]
            return True, snippet

    # 7. Codeblock injection pattern
    if "```" in normalized:
        match_cb = _CODEBLOCK_INJECTION_PATTERN.search(normalized)
        if match_cb:
            snippet = match_cb.group(0).strip().replace("\n", " ")[:60]
            return True, snippet

    # 8. Trojan Source Bidi RLO (U+202E) visual-order reversal check
    if _depth == 0 and "\u202e" in text:
        inj_rlo, snip_rlo = scan_prompt_injection(normalized[::-1], _depth=_depth + 1)
        if inj_rlo:
            return True, f"trojan_bidi_rlo: {snip_rlo}"

    return False, None


