# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Adjust page HTML before Zensical converts it to Markdown for llms.txt

Zensical passes the article HTML of each page to preprocess(). Each of the
other functions works around one thing which the conversion loses or gets
wrong and can be removed on its own when Zensical handles it.
"""

import os
import re
import sys
from pathlib import Path

# The docs_dir of mkdocs.yml.
SOURCE_DIR = Path(__file__).resolve().parent.parent / "source"


def add_tab_headings(html):
    """Add the label of each content tab as a heading of the tab content

    The conversion drops the labels. The headings are one level below the
    heading before the tabs.
    """
    level = 1
    labels = []

    def replace(match):
        nonlocal level, labels
        if match["level"]:
            level = int(match["level"])
        elif match["labels"]:
            labels = re.findall(r"<label[^>]*>(.*?)</label>", match["labels"])
        else:
            tag = f"h{level + 1}"
            return f"{match[0]}<{tag}>{labels.pop(0)}</{tag}>"
        return match[0]

    return re.sub(
        r'<h(?P<level>[1-6])|<div class="tabbed-labels">(?P<labels>.*?)</div>'
        r'|<div class="tabbed-block">',
        replace,
        html,
        flags=re.DOTALL,
    )


def remove_icons(html):
    """Remove icons, because the conversion drops links which contain one"""
    return re.sub(r"<svg.*?</svg>", "", html, flags=re.DOTALL)


def link_markdown_pages(html, page):
    """Point links to other pages to their Markdown version"""
    directory = (SOURCE_DIR / page).parent

    def replace(match):
        if (directory / f"{match['name']}.md").is_file():
            return f"{match['start']}{match['name']}.md"
        return match[0]

    return re.sub(
        r'(?P<start><a [^>]*?href=")(?P<name>[^"]+?)\.html(?=[#"])', replace, html
    )


def link_tag_listing(html, page):
    """Replace the placeholder of a tag listing by a link to the HTML page

    Zensical fills in the listing only in the HTML page.
    """
    return re.sub(
        r"<!-- zensical:tags:.*?-->",
        f'<p>The list is only in the <a href="{Path(page).stem}.html">'
        "HTML version of this page</a>.</p>",
        html,
    )


def preprocess(html, page):
    """Return the adjusted HTML of a page (called by Zensical)

    The page is identified by the path of its Markdown file in the site, which
    is also the path of its source. An exception fails the build of the whole
    site, so it is only reported unless GRASS_DOCS_LLMS_STRICT is set.
    """
    try:
        result = add_tab_headings(html)
        result = remove_icons(result)
        result = link_markdown_pages(result, page)
        return link_tag_listing(result, page)
    except Exception as error:
        if os.environ.get("GRASS_DOCS_LLMS_STRICT"):
            raise
        print(
            f"llms_preprocess.py: {page} is converted without adjustments: {error!r}",
            file=sys.stderr,
        )
        return html
