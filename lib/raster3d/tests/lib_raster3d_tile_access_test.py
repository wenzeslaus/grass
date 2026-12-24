# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test access to values of 3D raster maps in different orders"""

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


def test_tile_access(tools):
    """Values are correct with changing tiles, maps, flushing, and locks

    Tools use the library functions only in a few fixed orders, so this is
    tested in C.
    """
    tools.run("test.raster3d.lib", unit="tiles")
