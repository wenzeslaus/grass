# Copyright (C) 2026 by the GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of d.fontlist"""

import os
from pathlib import Path

import pytest

import grass.script as gs
from grass.tools import Tools


@pytest.fixture
def session(tmp_path):
    """Active session in an XY project (scope: function)"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


def test_stroke_fonts_in_fonts_dir(session, tmp_path):
    """Stroke fonts are listed with paths in the fonts directory of GRASS

    The list of fonts is generated during the build, so an installation needs
    to list the fonts in its own fonts directory, not in the build directory.
    Fonts which do not exist are not listed.
    """
    env = dict(session.env)
    env["GRASS_RENDER_IMMEDIATE"] = "png"
    env["GRASS_RENDER_FILE"] = str(tmp_path / "fonts.png")
    lines = Tools(env=env).d_fontlist(flags="v").text.splitlines()
    # The fields are name, description, type, path, index, and encoding, and
    # stroke fonts have type 0.
    fields = [line.split("|") for line in lines]
    stroke_fonts = {field[0]: field[3] for field in fields if field[2] == "0"}
    # The default font is a stroke font.
    assert "romans" in stroke_fonts
    for path in stroke_fonts.values():
        assert Path(path).parent.samefile(env["GRASS_FONTSDIR"]), path
