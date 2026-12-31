# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test reading blocks of cells of 3D raster maps"""

import os

import pytest

import grass.script as gs
from grass.tools import Tools


@pytest.fixture
def tools(tmp_path):
    """Tools in an XY project (scope: function)"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        yield tools


def test_get_block(tools):
    """Blocks have the values of the map and nulls outside of the map

    Blocks in window coordinates have the values of single cells in the window
    and nulls outside of the window.

    Tools read only some of the possible blocks, so this is tested in C.
    """
    tools.run("test.raster3d.lib", unit="block")
