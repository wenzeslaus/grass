# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Complete llms.txt and the Markdown pages after Zensical has built the site

Adds what Zensical does not take from the front matter of the pages, namely
descriptions in llms.txt and titles in the Markdown pages. Fails when a page
is missing in llms.txt.
"""

import json
import os
import re
import sys
from pathlib import Path

# An entry written by Zensical, - [Title](<URL>), with a description only if
# mkdocs.yml has one.
ENTRY = re.compile(r"- \[(?P<title>.*?)\]\(<(?P<url>.*?)>\)(?P<description>.*)")

# Empty file which marks that the graphical indexes were built.
NOT_LISTED = {"class_graphical.md"}


def page_description(source):
    """Return the description from the front matter of a page source or None

    The description is on one line and, if quoted, in double quotes. PyYAML is
    not used because the Python which builds GRASS may not have it.
    """
    front_matter = re.match(
        r"---\n(.*?)\n---\n", source.read_text(encoding="utf-8"), re.DOTALL
    )
    if not front_matter:
        return None
    match = re.search(r"(?m)^description: (.+)$", front_matter[1])
    if not match:
        return None
    text = match[1]
    return json.loads(text, strict=False) if text.startswith('"') else text


def add_title(page, title):
    """Add the title to a Markdown page which does not start with one

    Zensical shows a title from the front matter only in the HTML page.
    The first line starting with a number sign counts as the first heading.
    """
    text = page.read_text(encoding="utf-8")
    if re.findall(r"(?m)^#+ ", text)[:1] != ["# "]:
        page.write_text(f"# {title}\n\n{text}", encoding="utf-8")


def main(site_dir, source_dir):
    llms_txt = site_dir / "llms.txt"
    if not llms_txt.is_file():
        return (
            f"{llms_txt} not found, so the site has no Markdown version of the "
            "pages (Zensical is too old, see REQUIREMENTS.md)"
        )
    base_url = os.environ.get("GRASS_DOCS_LLMS_BASE_URL", "")
    listed = set()
    lines = llms_txt.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        entry = ENTRY.fullmatch(line)
        if not entry:
            continue
        name = entry["url"].removeprefix(base_url).lstrip("/")
        listed.add(name)
        add_title(site_dir / name, entry["title"])
        description = page_description(source_dir / name)
        if description and not entry["description"]:
            lines[i] = f"{line}: {description}"
    llms_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pages = {
        path.relative_to(source_dir).as_posix() for path in source_dir.rglob("*.md")
    }
    missing = sorted(pages - listed - NOT_LISTED)
    if missing:
        return (
            "Pages without a Markdown version, add them to an llmstxt section in "
            f"man/mkdocs/mkdocs.yml: {', '.join(missing)}"
        )
    return None


if __name__ == "__main__":
    docs_dir = Path(__file__).resolve().parent.parent
    sys.exit(main(docs_dir / "site", docs_dir / "source"))
