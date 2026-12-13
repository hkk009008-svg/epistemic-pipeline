"""Citation pattern parsing, grouping, and span segmenting."""
from __future__ import annotations

import functools
import re
_CITATION_PATTERN = re.compile(r"\[([\d\s,;\-]+)\]")


_CITATION_SPLIT_RE = re.compile(r"[,;]+")


@functools.lru_cache(maxsize=2048)
def _parse_citation_group(content: str) -> list[int]:
    """Extract all citation integers from bracketed content like '1, 2' or '1-3'."""
    content_s = content.strip()
    if content_s.isdigit():
        return [int(content_s)]
    indices: list[int] = []
    parts = _CITATION_SPLIT_RE.split(content_s)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            sub = part.split("-")
            if len(sub) == 2 and sub[0].strip().isdigit() and sub[1].strip().isdigit():
                s_num, e_num = int(sub[0].strip()), int(sub[1].strip())
                if 0 < s_num <= e_num <= 100:
                    indices.extend(range(s_num, e_num + 1))
                    continue
        if part.isdigit():
            indices.append(int(part))
    return indices



_parse_citation_indices = _parse_citation_group
