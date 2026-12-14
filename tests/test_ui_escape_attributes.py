"""The UI's esc() must make text safe inside quoted HTML attributes too.

esc() used the textContent/innerHTML trick, which escapes &, < and > but
not quotes. Its result is placed in href="..." for search-result URLs, so
a URL containing a double quote could end the attribute and add an event
handler (safeHttpUrl only checks the scheme).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from api.ui import UI_HTML


def _esc_source() -> str:
    match = re.search(r"function esc\(t\) \{.*?\n\}", UI_HTML, re.S)
    assert match, "esc() not found in the UI script"
    return match.group(0)


def test_esc_escapes_both_quote_characters():
    source = _esc_source()
    assert "&quot;" in source
    assert "&#39;" in source
    assert "innerHTML" not in source


def test_search_result_links_go_through_esc():
    # The insight panel and the search-source table both build links this way.
    assert UI_HTML.count("<a href=\"' + esc(safeUrl) + '\"") == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_esc_keeps_a_hostile_url_inside_the_attribute():
    script = _esc_source() + r"""
const url = 'https://evil.example/" onmouseover="alert(1)';
const html = '<a href="' + esc(url) + '">' + esc("it's <b>") + '</a>';
const attr = /href="[^"]*"/.exec(html)[0];
process.stdout.write(JSON.stringify({
  attr: attr,
  text: html.slice(html.indexOf('>') + 1, html.lastIndexOf('<')),
  falsy: [esc(''), esc(null), esc(undefined), esc(0)],
  zero: esc('0'),
}));
"""
    result = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, timeout=30, check=True
    )
    out = json.loads(result.stdout)
    assert out["attr"] == 'href="https://evil.example/&quot; onmouseover=&quot;alert(1)"'
    assert out["text"] == "it&#39;s &lt;b&gt;"
    assert out["falsy"] == ["", "", "", ""]
    assert out["zero"] == "0"
