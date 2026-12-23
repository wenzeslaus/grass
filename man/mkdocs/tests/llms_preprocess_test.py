# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests of the llms.txt preprocess hook for the documentation site

The documentation workflow checks that the HTML written by the used versions
of Zensical and its extensions is still as expected here.
"""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "llms_preprocess.py"

TABS = (
    '<div class="tabbed-set tabbed-alternate" data-tabs="1:2">'
    '<input id="__tabbed_1_1" name="__tabbed_1" type="radio" />'
    '<div class="tabbed-labels"><label for="__tabbed_1_1">Command line</label>'
    '<label for="__tabbed_1_2">Python</label></div>\n'
    '<div class="tabbed-content">\n'
    '<div class="tabbed-block">{}\n<p>A</p></div>\n'
    '<div class="tabbed-block">{}\n<p>B</p></div>\n'
    "</div>\n</div>\n"
)


@pytest.fixture
def preprocess(monkeypatch, tmp_path):
    """The hook, loaded the same way as Zensical loads it, with test pages"""
    monkeypatch.delenv("GRASS_DOCS_LLMS_STRICT", raising=False)
    (tmp_path / "addons").mkdir()
    for name in ["r.tool.md", "topic_x.md", "addons/r.addon.md"]:
        (tmp_path / name).touch()
    function = runpy.run_path(str(SCRIPT))["preprocess"]
    monkeypatch.setitem(function.__globals__, "SOURCE_DIR", tmp_path)
    return function


def test_tab_labels(preprocess):
    """Tab labels become headings one level below the last heading"""
    html = "<h1>r.tool</h1>\n" + TABS + '<h2 id="x">Parameters</h2>\n' + TABS
    assert preprocess(html.replace("{}", ""), "r.tool.md") == (
        "<h1>r.tool</h1>\n"
        + TABS.format("<h2>Command line</h2>", "<h2>Python</h2>")
        + '<h2 id="x">Parameters</h2>\n'
        + TABS.format("<h3>Command line</h3>", "<h3>Python</h3>")
    )


def test_icon_in_link(preprocess):
    """The icon is removed, the link and its text are kept"""
    html = (
        '<a href="x.png">Text <span><svg viewBox="0 0 1 1">\n<path/></svg></span></a>'
    )
    assert preprocess(html, "r.tool.md") == '<a href="x.png">Text <span></span></a>'


@pytest.mark.parametrize(
    ("page", "href", "expected"),
    [
        ("index.md", "r.tool.html", "r.tool.md"),
        ("index.md", "r.tool.html#notes", "r.tool.md#notes"),
        ("index.md", "addons/r.addon.html", "addons/r.addon.md"),
        ("addons/r.addon.md", "../r.tool.html", "../r.tool.md"),
        ("addons/r.addon.md", "r.tool.html", "r.tool.html"),
        ("index.md", "libpython/index.html", "libpython/index.html"),
        ("index.md", "https://example.org/r.tool.html", None),
    ],
)
def test_page_links(preprocess, page, href, expected):
    """Only links to pages with a source point to the Markdown version"""
    html = '<a class="x" href="{}">r.tool</a>'
    result = preprocess(html.format(href), page)
    assert result == html.format(expected or href)


def test_tag_listing(preprocess):
    """The placeholder becomes a link to the HTML page, not to the Markdown"""
    assert preprocess("<!-- zensical:tags:1:0:0 -->", "topic_x.md") == (
        '<p>The list is only in the <a href="topic_x.html">HTML version of this '
        "page</a>.</p>"
    )


def test_failure(preprocess, monkeypatch, capsys):
    """A failure is reported with the page name, and raised only if strict

    The exception type is the one of the current implementation.
    """
    html = '<div class="tabbed-block">Tab without a label</div>'
    assert preprocess(html, "r.tool.md") == html
    assert "r.tool.md" in capsys.readouterr().err
    monkeypatch.setenv("GRASS_DOCS_LLMS_STRICT", "1")
    with pytest.raises(IndexError):
        preprocess(html, "r.tool.md")
