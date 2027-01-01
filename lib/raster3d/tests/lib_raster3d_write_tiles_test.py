# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test writing tiles of 3D raster maps"""

import os

import pytest

import grass.script as gs
from grass.tools import Tools


@pytest.fixture
def session(tmp_path):
    """Session in an XY project (scope: function)"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


def test_write_tiles(session):
    """Tiles are read back as written, also after a write which failed

    This is tested in C, because tools cannot write single tiles.
    """
    Tools(session=session).run("test.raster3d.lib", unit="write")
