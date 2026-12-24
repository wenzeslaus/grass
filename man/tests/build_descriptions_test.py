# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of descriptions in the front matter of generated Markdown pages"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

MAN_DIR = Path(__file__).resolve().parent.parent

TOOL_PAGE = """\
---
name: r.example
description: "Creates an example."
keywords: [ raster, surface water ]
---

# r.example
"""


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """Directory with all generated pages for documentation with one tool"""
    path = tmp_path_factory.mktemp("docs")
    html_dir = path / "html"
    md_dir = path / "mkdocs" / "source"
    addons_dir = md_dir / "addons"
    html_dir.mkdir()
    addons_dir.mkdir(parents=True)
    for directory in (md_dir, addons_dir):
        (directory / "r.example.md").write_text(TOOL_PAGE)
    env = os.environ | {
        "ARCH": "",
        "ARCH_DISTDIR": str(path),
        "GISBASE": str(path),
        "GRASS_DOCDIR": str(html_dir),
        "GRASS_MKDOCSDIR": str(path / "mkdocs"),
        "VERSION_NUMBER": "8.7.0",
    }
    options = MAN_DIR.parent / "lib" / "gis" / "parser_standard_options.c"
    options_page = md_dir / "parser_standard_options.md"
    for command in (
        ["build_class.py", "r", "raster"],
        ["build_class.py", "r3", "raster3d"],
        ["build_class_graphical.py", "md", md_dir],
        ["build_full_index.py"],
        ["build_full_index.py", "md", "index", addons_dir, "addons"],
        ["build_graphical_index.py"],
        ["build_manual_gallery.py"],
        ["build_topics.py"],
        ["parser_standard_options.py", "-t", options, "-f", "grass"]
        + ["-o", options_page],
    ):
        subprocess.run(
            [sys.executable, MAN_DIR / command[0], *command[1:]], env=env, check=True
        )
    return md_dir


@pytest.mark.parametrize(
    "name",
    [
        "raster",
        "raster3d",
        "full_index",
        "addons/index",
        "graphical_index",
        "manual_gallery",
        "topics",
        "topic_surface_water",
        "parser_standard_options",
        "raster_graphical",
        "raster3d_graphical",
        "postscript_graphical",
        "wxGUI_graphical",
        "guimodules_graphical",
    ],
)
def test_one_line_description(pages, name):
    """Check that the front matter has one description as a plain YAML text"""
    text = (pages / f"{name}.md").read_text()
    front_matter = re.match(r"---\n(.*?)\n---\n\n", text, flags=re.DOTALL).group(1)
    descriptions = re.findall(r"^description: (.+)$", front_matter, flags=re.MULTILINE)
    assert len(descriptions) == 1
    # In a plain YAML text, these would start a mapping, a comment, or another style.
    assert not re.search(r": | #|^\W", descriptions[0])


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("raster3d", "List of 3D raster tools (r3.*)"),
        ("raster3d_graphical", "Gallery of 3D raster tools (r3.*)"),
        ("postscript_graphical", "Gallery of PostScript tools (ps.*)"),
        ("topic_surface_water", "List of tools for the topic surface water"),
    ],
)
def test_description_names_group(pages, name, group):
    """Check the group name in the current wording of the description"""
    assert f"\ndescription: {group} " in (pages / f"{name}.md").read_text()
