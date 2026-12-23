# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of links in the graphical index and the graphical pages of tool groups"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

MAN_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture
def docs(tmp_path):
    """Directories of generated pages by format and environment of the build"""
    directories = {"html": tmp_path / "html", "md": tmp_path / "mkdocs" / "source"}
    for directory in directories.values():
        directory.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        {
            "ARCH": "",
            "ARCH_DISTDIR": str(tmp_path),
            "GISBASE": str(tmp_path),
            "GRASS_DOCDIR": str(directories["html"]),
            "GRASS_MKDOCSDIR": str(tmp_path / "mkdocs"),
            "VERSION_NUMBER": "8.7.0",
        }
    )
    return directories, env


def test_graphical_index_links(docs):
    """Check that only links to other pages get the Markdown extension"""
    directories, env = docs
    subprocess.run(
        [sys.executable, MAN_DIR / "build_graphical_index.py"], env=env, check=True
    )
    text = (directories["md"] / "graphical_index.md").read_text()
    links = re.findall(r"\]\(([^)]+)\)$", text, flags=re.MULTILINE)
    external = [link for link in links if link.startswith("https://")]
    assert external
    assert not [link for link in external if link.endswith(".md")]
    assert all(link.endswith(".md") for link in links if link not in external)


@pytest.mark.parametrize("ext", ["html", "md"])
def test_introduction_links(docs, ext):
    """Check that the linked introductions exist in the source code"""
    directories, env = docs
    subprocess.run(
        [
            sys.executable,
            MAN_DIR / "build_class_graphical.py",
            ext,
            directories[ext],
        ],
        env=env,
        check=True,
    )
    names = set()
    for page in directories[ext].glob("*_graphical.*"):
        names.update(re.findall(r'href="([^"]*intro)\.html"', page.read_text()))
    assert "raster3dintro" in names
    assert not [name for name in names if not list(MAN_DIR.parent.glob(f"*/{name}.md"))]
