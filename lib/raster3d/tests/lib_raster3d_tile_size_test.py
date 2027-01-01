# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test reading of a compressed tile which does not have the expected size"""

import os

import pytest

import grass.script as gs
from grass.tools import ToolError, Tools


def test_short_tile(tmp_path):
    """Tile with fewer values than the header says is an error"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        # The library does not print its errors by default.
        tools = Tools(env={**session.env, "RASTER3D_USE_PRINT_ERROR": "1"})
        tools.g_region(n=4, s=0, e=4, w=0, t=4, b=0, res=1, res3=1)
        tools.r3_mapcalc(expression="input = double(1)")
        # The tile is larger than the map, so that the map can have more columns.
        tools.r3_retile(input="input", output="short", tiledimension="8x8x8")
        assert tools.r3_univar(map="short", flags="g").keyval["n"] == 64
        header = project / "PERMANENT/grid3/short/cellhd"
        text = header.read_text()
        changed = text.replace("nofCols: 4\n", "nofCols: 5\n")
        assert changed != text
        header.write_text(changed)
        # The number of bytes is 8 for each cell and 1 for the type of encoding.
        with pytest.raises(ToolError, match=r"got 513 bytes,\s+expected 641"):
            tools.r3_univar(map="short")
