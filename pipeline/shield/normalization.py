"""Fast sub-microsecond Unicode, ANSI, and zero-width text normalization."""
from __future__ import annotations

import re
import unicodedata
# Zero-width, directional formatting, invisible characters, and ASCII control chars for pre-flight de-obfuscation
_ZERO_WIDTH_CHARS = (
    "\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060\u180e"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
_CONTROL_AND_ZERO_WIDTH_CODEPOINTS = {
    *range(9),  # \x00 - \x08
    11, 12,        # \x0b, \x0c
    *range(14, 27), # \x0e - \x1a (exclude 27 \x1b so ANSI regex can process escape codes)
    *range(28, 32), # \x1c - \x1f
    127,           # DEL
    *[ord(c) for c in _ZERO_WIDTH_CHARS],
}
_TRANSLATE_TABLE = str.maketrans({cp: None for cp in _CONTROL_AND_ZERO_WIDTH_CODEPOINTS})
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_ASCII_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# Latin lookalikes in Cyrillic and Greek to prevent script-swap evasion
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


def normalize_preflight_text(text: str) -> str:
    """Normalize text by stripping ANSI escapes, zero-width chars, control chars, NFKC decomposition, and homoglyph folding.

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
        t = t.translate(_HOMOGLYPH_TRANSLATE)
    return t




# Alias for backwards compatibility
normalize_text_for_scan = normalize_preflight_text

