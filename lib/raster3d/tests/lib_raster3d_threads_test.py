# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test using different open 3D raster maps in different threads"""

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


def test_threads(tools):
    """Maps read and written at the same time have the right values

    No tool uses the library in several threads, so this is tested in C.
    Without OpenMP, the same is done in one thread.
    """
    tools.run("test.raster3d.lib", unit="threads")
