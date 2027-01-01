# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test writing tiles of 3D raster maps"""

import os

import numpy as np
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


def test_number_of_threads_in_tools(session, tmp_path):
    """Tools without nprocs write the same file with any number of threads"""
    # More cells than MIN_CELLS_FOR_THREADS in cache.c, so threads are used.
    shape = (40, 120, 120)
    depths, rows, cols = shape
    values = np.random.default_rng(seed=1).normal(size=shape).astype(np.float32)
    values[:, :30, :30] = -9999
    input_file = tmp_path / "input.bin"
    values.tofile(input_file)
    files = []
    for threads in (1, 2, 7):
        name = f"threads_{threads}"
        tools = Tools(env=session.env | {"OMP_NUM_THREADS": str(threads)})
        tools.r3_in_bin(
            input=input_file,
            output=name,
            bytes=4,
            null=-9999,
            north=rows,
            south=0,
            east=cols,
            west=0,
            top=depths,
            bottom=0,
            rows=rows,
            cols=cols,
            depths=depths,
        )
        path = tmp_path / "xy_test" / "PERMANENT" / "grid3" / name / "cell"
        files.append(path.read_bytes())
    assert files[1] == files[0]
    assert files[2] == files[0]
    tools.g_region(raster_3d="threads_7")
    output_file = tmp_path / "output.bin"
    tools.r3_out_bin(input="threads_7", output=output_file, bytes=4, null=-9999)
    np.testing.assert_array_equal(
        np.fromfile(output_file, dtype=np.float32).reshape(shape), values
    )
