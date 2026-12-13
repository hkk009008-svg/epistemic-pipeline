"""Fast sub-microsecond Unicode, ANSI, Bidi, Variation Selector, and Tag normalization."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

# Trojan Source Bidi controls (CVE-2021-42574 + ALM U+061C, LRM/RLM, LRE..RLO, LRI..PDI)
TROJAN_BIDI_CODEPOINTS: frozenset[int] = frozenset({
    0x061C,  # ARABIC LETTER MARK
    0x200E,  # LEFT-TO-RIGHT MARK
    0x200F,  # RIGHT-TO-LEFT MARK
    *range(0x202A, 0x202F),  # U+202A..U+202E (LRE, RLE, PDF, LRO, RLO)
    *range(0x2066, 0x206A),  # U+2066..U+2069 (LRI, RLI, FSI, PDI)
})

# Plane-14 Unicode Tags block (U+E0000..U+E007F, including U+E0001 LANGUAGE TAG)
UNICODE_TAG_CODEPOINTS: frozenset[int] = frozenset(range(0xE0000, 0xE0080))

# Variation Selectors (U+FE00..U+FE0F) & Variation Selectors Supplement (U+E0100..U+E01EF)
VARIATION_SELECTOR_CODEPOINTS: frozenset[int] = frozenset({
    *range(0xFE00, 0xFE10),
    *range(0xE0100, 0xE01F0),
})

# Additional zero-width / invisible formatting characters
_ZERO_WIDTH_EXTRA_CODEPOINTS: frozenset[int] = frozenset({
    0x00AD,  # SOFT HYPHEN
    0x180E,  # MONGOLIAN VOWEL SEPARATOR
    0x200B,  # ZERO WIDTH SPACE
    0x200C,  # ZERO WIDTH NON-JOINER
    0x200D,  # ZERO WIDTH JOINER
    0x2060,  # WORD JOINER
    0xFEFF,  # ZERO WIDTH NO-BREAK SPACE / BOM
})

_ZERO_WIDTH_CHARS = "".join(
    chr(cp)
    for cp in sorted(
        TROJAN_BIDI_CODEPOINTS | _ZERO_WIDTH_EXTRA_CODEPOINTS
    )
)

_CONTROL_AND_ZERO_WIDTH_CODEPOINTS = {
    *range(9),        # \x00 - \x08
    11, 12,           # \x0b, \x0c
    *range(14, 27),   # \x0e - \x1a (exclude 27 \x1b so ANSI regex processes escape codes first)
    *range(28, 32),   # \x1c - \x1f
    127,              # DEL
    *TROJAN_BIDI_CODEPOINTS,
    *UNICODE_TAG_CODEPOINTS,
    *VARIATION_SELECTOR_CODEPOINTS,
    *_ZERO_WIDTH_EXTRA_CODEPOINTS,
}
_TRANSLATE_TABLE = str.maketrans({cp: None for cp in _CONTROL_AND_ZERO_WIDTH_CODEPOINTS})
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_ASCII_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# Latin lookalikes in Cyrillic and Greek to prevent script-swap evasion.
# Never map ASCII digits ('0'/'1') or Hangul codepoints here.
_HOMOGLYPH_MAP = {
    # Cyrillic lowercase
    "\u0430": "a", "\u0441": "c", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u0501": "d", "\u051b": "q", "\u051d": "w",
    # Cyrillic uppercase
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H",
    "\u0406": "I", "\u0408": "J", "\u041a": "K", "\u041c": "M", "\u041e": "O",
    "\u0420": "P", "\u0422": "T", "\u0425": "X", "\u0423": "Y",
    # Greek lowercase
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bf": "o",
    "\u03bd": "v", "\u03c1": "p", "\u03c7": "x",
    # Greek uppercase
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H", "\u0399": "I",
    "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P",
    "\u03a4": "T", "\u03a7": "X", "\u03a5": "Y", "\u0396": "Z",
}
_HOMOGLYPH_TRANSLATE = str.maketrans(_HOMOGLYPH_MAP)


def decode_unicode_tags(text: str) -> str:
    """Decode hidden ASCII text smuggled via Plane-14 Unicode Tags (U+E0000..U+E007F).

    Maps U+E0020..U+E007E (and whitespace tags U+E0009/0A/0D) back to ASCII while
    ignoring non-printable tag controls (e.g. U+E0001 LANGUAGE TAG, U+E007F CANCEL TAG)
    and interleaved zero-width/bidi/variation-selector characters.
    """
    if not text or text.isascii():
        return ""
    if ord(max(text)) < 0xE0000:
        return ""

    out: list[str] = []
    in_visible_gap = False
    for ch in text:
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            if 0xE0020 <= cp <= 0xE007E or cp in (0xE0009, 0xE000A, 0xE000D):
                if in_visible_gap and out and not out[-1].isspace():
                    out.append(" ")
                in_visible_gap = False
                out.append(chr(cp - 0xE0000))
        elif cp in _CONTROL_AND_ZERO_WIDTH_CODEPOINTS:
            continue
        else:
            if out:
                in_visible_gap = True
    return "".join(out).strip()


def decode_variation_selector_smuggling(text: str) -> str:
    """Decode UTF-8 bytes smuggled in Variation Selector runs (U+FE00..U+FE0F, U+E0100..U+E01EF)."""
    if not text or text.isascii():
        return ""
    if ord(max(text)) < 0xFE00:
        return ""

    runs: list[str] = []
    buf = bytearray()
    for ch in text:
        cp = ord(ch)
        if 0xFE00 <= cp <= 0xFE0F:
            buf.append(cp - 0xFE00)
        elif 0xE0100 <= cp <= 0xE01EF:
            buf.append(cp - 0xE0100 + 0x10)
        elif cp in _ZERO_WIDTH_EXTRA_CODEPOINTS or cp in TROJAN_BIDI_CODEPOINTS:
            continue
        else:
            if len(buf) >= 4:
                decoded = buf.decode("utf-8", errors="ignore").strip()
                if decoded:
                    runs.append(decoded)
            buf.clear()
    if len(buf) >= 4:
        decoded = buf.decode("utf-8", errors="ignore").strip()
        if decoded:
            runs.append(decoded)
    return " ".join(runs).strip()


def detect_suspicious_unicode(text: str) -> dict[str, Any]:
    """Detect Trojan Source Bidi controls, Variation Selectors, and Unicode Tag characters."""
    if not text or text.isascii():
        return {
            "has_suspicious_unicode": False,
            "has_unicode_tags": False,
            "has_trojan_bidi": False,
            "has_variation_selectors": False,
            "decoded_tag_text": "",
        }
    has_tags = False
    has_bidi = False
    has_vs = False
    for ch in text:
        cp = ord(ch)
        if cp in UNICODE_TAG_CODEPOINTS:
            has_tags = True
        elif cp in TROJAN_BIDI_CODEPOINTS:
            has_bidi = True
        elif cp in VARIATION_SELECTOR_CODEPOINTS:
            has_vs = True
    decoded_tags = decode_unicode_tags(text) if has_tags else ""
    return {
        "has_suspicious_unicode": bool(has_tags or has_bidi or has_vs),
        "has_unicode_tags": has_tags,
        "has_trojan_bidi": has_bidi,
        "has_variation_selectors": has_vs,
        "decoded_tag_text": decoded_tags,
    }


def normalize_preflight_text(text: str) -> str:
    """Normalize text by stripping ANSI escapes, zero-width/Bidi/VS/Tag chars, NFKC decomposition, and homoglyph folding.

    Preserves ASCII digits ('0'/'1') and Hangul syllables/Jamo intact.
    Execution latency: ~0.2 µs on clean ASCII, ~2-5 µs on Unicode payload.
    """
    if not text:
        return ""
    if text.isascii() and not _ASCII_CONTROL_RE.search(text):
        return text
    t = text
    # Guarded ANSI escape sequence removal must run before translate table
    if "\x1b" in t:
        t = _ANSI_ESCAPE_RE.sub("", t)
    t = t.translate(_TRANSLATE_TABLE)
    # Unicode NFKC normalization (folds full-width chars, ligatures) and homoglyph fold
    if not t.isascii():
        t = unicodedata.normalize("NFKC", t)
        t = t.translate(_TRANSLATE_TABLE)
        t = t.translate(_HOMOGLYPH_TRANSLATE)
    return t


# Alias for backwards compatibility
normalize_text_for_scan = normalize_preflight_text
