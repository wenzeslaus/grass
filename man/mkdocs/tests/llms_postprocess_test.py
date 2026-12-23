# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests of the script completing llms.txt and the Markdown pages"""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "llms_postprocess.py"

# Page name: source, Markdown version, line in llms.txt after the script.
PAGES = {
    "r.tool.md": (
        '---\nname: r.tool\ndescription: "Does \\"raster\\" things."\n---\n\n# r.tool\n',
        "# r.tool\n",
        '- [r.tool](<{}r.tool.md>): Does "raster" things.',
    ),
    "addons/r.tool.md": (
        "---\ndescription: Addon tool\n---\n",
        "Text\n\n# r.tool\n",
        "- [r.tool](<{}addons/r.tool.md>): Addon tool",
    ),
    "guide.md": (
        "---\ntitle: Guide\ndescription: From the page\n---\n## Start\n",
        "## Start\n\n```sh\n# Comment\n```\n",
        "- [Guide](<{}guide.md>): From mkdocs.yml",
    ),
    "r.nothing.md": (
        "# r.nothing\n\n---\ndescription: Not front matter\n---\n",
        "# r.nothing\n",
        "- [r.nothing](<{}r.nothing.md>)",
    ),
}


@pytest.fixture
def main():
    return runpy.run_path(str(SCRIPT))["main"]


@pytest.fixture(params=["", "https://example.org/manuals/"])
def docs(request, monkeypatch, tmp_path):
    """Site and source directories and the expected text of llms.txt"""
    monkeypatch.setenv("GRASS_DOCS_LLMS_BASE_URL", request.param)
    site, source = tmp_path / "site", tmp_path / "source"
    for directory in [site, source]:
        (directory / "addons").mkdir(parents=True)
    for name, (source_text, markdown, _) in PAGES.items():
        (source / name).write_text(source_text)
        (site / name).write_text(markdown)
    (source / "class_graphical.md").touch()
    lines = [line.format(request.param) for _, _, line in PAGES.values()]
    expected = "\n".join(["# GRASS", "", "## Tools", "", *lines]) + "\n"
    llms_txt = expected.replace(': Does "raster" things.', "")
    (site / "llms.txt").write_text(llms_txt.replace(": Addon tool", ""))
    return site, source, expected


def test_descriptions_and_titles(main, docs):
    """Descriptions and titles are added only where they are missing"""
    site, source, expected = docs
    # The second run is a build which did not write the files again.
    for _ in range(2):
        assert main(site, source) is None
        assert (site / "llms.txt").read_text() == expected
        for name, (_, markdown, _) in PAGES.items():
            title = "# Guide\n\n" if name == "guide.md" else ""
            assert (site / name).read_text() == title + markdown


def test_page_without_section(main, docs):
    """A page missing in llms.txt is an error"""
    site, source, _ = docs
    for name in ["addons/r.new.md", "new_guide.md"]:
        (source / name).touch()
    assert main(site, source).endswith("mkdocs.yml: addons/r.new.md, new_guide.md")


def test_no_llms_txt(main, tmp_path):
    """A site built by an old Zensical is an error"""
    assert "Zensical is too old" in main(tmp_path, tmp_path)
