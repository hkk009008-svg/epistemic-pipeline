"""Quantitative numeric parsing, unit scaling, keyword extraction, and structural metric triggers."""
from __future__ import annotations

import functools
import re

from pipeline.shield.normalization import normalize_preflight_text
# Words too common to be meaningful signal
_STOP_WORDS = frozenset(
    ["a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should", "may", "might", "can", "could", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "into", "through", "during", "before", "after", "above", "below", "between", "out", "off", "over", "under", "again", "further", "then", "once", "that", "this", "these", "those", "and", "but", "or", "nor", "not", "no", "so", "yet", "both", "each", "every", "all", "any", "few", "more", "most", "other", "some", "such", "than", "too", "very", "also", "just", "about", "its", "it", "their", "them", "they", "he", "she", "his", "her", "which", "who", "whom", "what", "where", "when", "how", "if", "because", "while", "although", "since", "until", "unless", "even", "still", "already", "often", "really", "only", "however", "known", "called", "referred", "many", "well", "much", "like", "including", "based"]
)

# Minimum number of meaningful keywords a claim must have to attempt matching
_MIN_KEYWORDS = 2

# Minimum fraction of claim keywords found in a source to count as a keyword match
_MATCH_THRESHOLD = 0.5

# Stricter threshold for keyword-only upgrades (no NLI)
# Requires higher overlap when entailment can't be verified
_STRICT_MATCH_THRESHOLD = 0.65

# NLI entailment threshold for source-match upgrades
_NLI_ENTAILMENT_THRESHOLD = 0.5

# Finding types that should be removed when their target is source-backed
_SOURCE_OVERRIDABLE_TYPES = {
    "T1", "T7",
    "Fabricated statistic", "Fabricated citation", "Evidence instantiation",
    "Unverified current fact",
}

# Number word lookup for quantitative parsing
_WORD_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
    "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
}

_SCALE_WORDS = {"k", "thousand", "m", "million", "b", "billion", "t", "trillion"}

_SCALE_FACTORS = {
    "k": 1_000, "thousand": 1_000,
    "m": 1_000_000, "million": 1_000_000,
    "b": 1_000_000_000, "billion": 1_000_000_000,
    "t": 1_000_000_000_000, "trillion": 1_000_000_000_000,
}

# Quantifier context pattern to distinguish "one dollar/one day" from non-quantitative "one of the"
_UNIT_ONE_RE = re.compile(
    r"\bone\s+(?:percent|pct|dollar|dollars|euro|euros|pound|pounds|yen|day|days|year|years|"
    r"month|months|week|weeks|hour|hours|minute|minutes|second|seconds|degree|degrees|"
    r"kg|km|meter|meters|mile|miles|lb|lbs|gb|mb|tb|k|m|b|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)

_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_ROMAN_MAP = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
_ROMAN_ORDINAL_RE = re.compile(r"\b(phase|stage|tier)\s+([ivx]+)\b", re.IGNORECASE)


def _normalize_roman_ordinals(text: str) -> str:
    """Normalize Roman numeral phases (e.g. Phase III -> Phase 3) for deterministic numeric grounding."""
    def _sub(m: re.Match) -> str:
        prefix = m.group(1)
        r = m.group(2).lower()
        if r in _ROMAN_MAP:
            return f"{prefix} {_ROMAN_MAP[r]}"
        return m.group(0)
    return _ROMAN_ORDINAL_RE.sub(_sub, text)


_KEYWORD_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-z]+)?")
_DIGIT_RE = re.compile(r"\d")
_DIGIT_OR_CURRENCY_RE = re.compile(r"[\d\$€£¥₹₩]")
_WORD_NUM_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fourty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_SCALE_RE = re.compile(
    r"((?<![\d\w])-\s*)?(?:[\$€£¥₹₩]\s*)?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)\s*(k|m|b|t|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(
    r"((?<![\d\w])-\s*)?(?:[\$€£¥₹₩]\s*)?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:\s*(?:%|percent|pct))?",
    re.IGNORECASE,
)
_WORD_TOKENS_RE = re.compile(r"[a-zA-Z]+(?:-[a-zA-Z]+)?")
@functools.lru_cache(maxsize=4096)
def _extract_keywords(text: str) -> frozenset[str]:
    """Extract meaningful lowercase keywords from text, filtering stop words and numeric/scaled tokens."""
    norm_text = normalize_preflight_text(text)
    raw_tokens = _KEYWORD_RE.findall(norm_text)
    res = set()
    for tok in raw_tokens:
        if not tok.isalpha() and _DIGIT_RE.search(tok):
            continue
        tok_low = tok.lower()
        if tok_low in _STOP_WORDS:
            continue
        if len(tok_low) > 1:
            res.add(tok_low)
        elif len(tok) == 1 and tok.isupper() and tok not in ("A", "I"):
            res.add(tok_low)
    return frozenset(res)


@functools.lru_cache(maxsize=4096)
def _extract_numbers(text: str) -> frozenset[float]:
    """Extract all numeric values (canonical floats) from text, ignoring citation markers."""
    # Convert markdown links [85%](url) -> 85% to preserve anchor text metrics
    text_unlinked = _MD_LINK_RE.sub(r"\1", text) if "[" in text and "](" in text else text
    # Convert Roman numeral trial phases (Phase I..IV -> Phase 1..4)
    text_roman = _normalize_roman_ordinals(text_unlinked) if _ROMAN_ORDINAL_RE.search(text_unlinked) else text_unlinked
    # Strip citation markers and bracket annotations (e.g. [1], [2], [verified])
    clean = normalize_preflight_text(_BRACKET_RE.sub(" ", text_roman))

    nums: set[float] = set()

    # 1 & 2: Process digits, currency amounts, and percentages if digits/currencies exist
    if _DIGIT_OR_CURRENCY_RE.search(clean):
        for m in _SCALE_RE.finditer(clean):
            neg = bool(m.group(1))
            raw_num = m.group(2).replace(",", "")
            scale_word = m.group(3).lower()
            try:
                val = float(raw_num)
                factor = _SCALE_FACTORS.get(scale_word, 1)
                scaled = round(val * factor, 6)
                base = round(val, 6)
                if neg:
                    nums.add(-scaled)
                    nums.add(-base)
                else:
                    nums.add(scaled)
                    nums.add(base)
            except ValueError:
                pass

        for m in _NUM_RE.finditer(clean):
            neg = bool(m.group(1))
            raw_num = m.group(2).replace(",", "")
            try:
                val = float(raw_num)
                signed_val = -round(val, 6) if neg else round(val, 6)
                nums.add(signed_val)
            except ValueError:
                pass

    # 3. Word numbers (e.g. fifty, thirty, seven, twenty-five)
    if "one" in clean.lower() and _UNIT_ONE_RE.search(clean):
        nums.add(1.0)

    # Fast check: if no word-number keywords exist in clean text, skip token-level parsing
    if not _WORD_NUM_RE.search(clean):
        return frozenset(nums)

    unscaled_clean = _SCALE_RE.sub(" ", clean)
    word_tokens = _WORD_TOKENS_RE.findall(unscaled_clean.lower())

    tens_dict = {
        "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40,
        "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    }
    ones_dict = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9,
    }
    scale_dict = {
        "hundred": 100, "thousand": 1_000, "million": 1_000_000,
        "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
    }

    i = 0
    while i < len(word_tokens):
        token = word_tokens[i]
        if "-" in token:
            parts = token.split("-")
            if len(parts) == 2 and parts[0] in tens_dict and parts[1] in ones_dict:
                base_val = tens_dict[parts[0]] + ones_dict[parts[1]]
                if i + 1 < len(word_tokens) and word_tokens[i + 1] in scale_dict:
                    scale_val = scale_dict[word_tokens[i + 1]]
                    nums.add(float(base_val * scale_val))
                    nums.add(float(base_val))
                    i += 2
                    continue
                nums.add(float(base_val))
                i += 1
                continue

        if token in tens_dict:
            base_val = tens_dict[token]
            if i + 1 < len(word_tokens) and word_tokens[i + 1] in ones_dict:
                base_val += ones_dict[word_tokens[i + 1]]
                i += 1
            if i + 1 < len(word_tokens) and word_tokens[i + 1] in scale_dict:
                scale_val = scale_dict[word_tokens[i + 1]]
                nums.add(float(base_val * scale_val))
                nums.add(float(base_val))
                i += 2
                continue
            nums.add(float(base_val))
            i += 1
            continue

        if token in ones_dict and token != "one":
            base_val = ones_dict[token]
            if i + 1 < len(word_tokens) and word_tokens[i + 1] in scale_dict:
                scale_val = scale_dict[word_tokens[i + 1]]
                nums.add(float(base_val * scale_val))
                nums.add(float(base_val))
                i += 2
                continue
            nums.add(float(base_val))
            i += 1
            continue

        if token in _WORD_NUMS and token != "one" and i + 1 < len(word_tokens) and word_tokens[i + 1] in scale_dict:
            base_val = _WORD_NUMS[token]
            scale_val = scale_dict[word_tokens[i + 1]]
            nums.add(float(base_val * scale_val))
            nums.add(float(base_val))
            i += 2
            continue

        if token in _WORD_NUMS and token != "one":
            nums.add(float(_WORD_NUMS[token]))

        i += 1

    return frozenset(nums)


_DISCOURSE_LABEL_RE = re.compile(
    r"\b(?:case|scenario|example|item|test|query|sample)\s+#?\d+\s*[:\-]\s*",
    re.IGNORECASE,
)

_STRUCTURAL_NON_METRIC_RE = re.compile(
    r"\b(?:"
    r"(?:every|upon|within|after|for)\s+(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty)\s*(?:hours?|days?|weeks?|months?|years?|minutes?|seconds?)\s*(?:written\s+)?(?:notice|advance|delay|period|time|duration|window)?"
    r"|(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty)\s*(?:hours?|days?|weeks?|months?|years?|minutes?|seconds?)\s*(?:a|per)\s*(?:day|week|month|year|patient|hour)"
    r"|(?:phase|tier|stage|level|cohort|group|item|step|version|figure|table|section|chapter|part)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)(?:st|nd|rd|th)\s+(?:cohort|phase|tier|stage|level|group|step|version|edition|generation)"
    r"|(?:by|with|among|between|of|from)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:former\s+|co-)?(?:engineers?|founders?|co-founders?|colleagues?|people|persons?|authors?|researchers?|scientists?|students?|partners?|members?|participants?|executives?|directors?|developers?|employees?)"
    r")\b",
    re.IGNORECASE,
)

_UNCITED_QUANT_TRIGGER_RE = re.compile(
    r"(?:[\$€£¥₹₩%]|\b(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|percent|pct|dollars?|euros?|pounds?|yen|users?|patients?|cases?|transactions?|degrees?|parameters?|nodes?|instances?|clusters?|servers?)\b)"
)


@functools.lru_cache(maxsize=4096)
def _extract_claim_numbers(text: str) -> frozenset[float]:
    """Extract factual metric numbers from claim text, stripping prefix discourse labels (e.g. 'Case 10:')."""
    clean_text = _DISCOURSE_LABEL_RE.sub(" ", text) if _DISCOURSE_LABEL_RE.search(text) else text
    return _extract_numbers(clean_text)


_METRIC_SYM_RE = re.compile(r"[\$€£¥₹₩%]")
_METRIC_UNIT_RE = re.compile(
    r"\b(?:percent|pct|dollars?|euros?|pounds?|yen|k|thousand|million|billion|trillion|"
    r"users?|patients?|cases?|margin|rate|increase|decrease|growth|nodes?|instances?|"
    r"clusters?|servers?|transactions?|degrees?|parameters?|subscribers?|sales|revenue|efficacy)\b",
    re.IGNORECASE,
)
_HIST_YEAR_RE = re.compile(
    r"\b(?:in|since|during|year|circa|around|founded(?:\s+in)?)\s+(\d{4})\b",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=2048)
def _is_unbracketed_quantitative(sent: str) -> frozenset[float]:
    """Returns non-empty set of quantitative numbers if sent contains factual figures that require citation."""
    clean_sent = _STRUCTURAL_NON_METRIC_RE.sub(" ", sent) if _STRUCTURAL_NON_METRIC_RE.search(sent) else sent
    nums = _extract_numbers(clean_sent)
    if not nums:
        return frozenset()

    # Filter out historical years (e.g. 1000 <= val <= 2099 without metric indicators and with historical context)
    has_metric_indicators = bool(_METRIC_SYM_RE.search(clean_sent) or _METRIC_UNIT_RE.search(clean_sent))
    if not has_metric_indicators and _HIST_YEAR_RE.search(clean_sent):
        year_matches = {float(m.group(1)) for m in _HIST_YEAR_RE.finditer(clean_sent)}
        filtered_nums = frozenset(n for n in nums if n not in year_matches)
        return filtered_nums

    return nums


