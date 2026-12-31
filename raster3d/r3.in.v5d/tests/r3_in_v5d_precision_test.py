# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test precision of values in r3.in.v5d with a file from r3.out.v5d"""

import os
import shutil

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (3, 5, 7)


def test_values(tmp_path):
    """Values are the ones in the file with the default type and precision

    The tool writes float values to a file of doubles, which stores 23 mantissa
    bits. Values are sorted because the test is not about the order of cells.
    """
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        for name in ("r3.in.v5d", "r3.out.v5d"):
            if not shutil.which(name, path=session.env["PATH"]):
                pytest.skip(f"{name} is not available")
        tools = Tools(session=session)
        depths, rows, cols = SHAPE
        tools.g_region(n=rows, s=0, e=cols, w=0, t=depths, b=0, res=1, res3=1)
        original = garray.array3d(env=session.env)
        original[...] = np.random.default_rng(4).normal(0, 1000, SHAPE)
        assert original.write("original") == 0
        filename = tmp_path / "original.v5d"
        tools.r3_out_v5d(input="original", output=filename)
        tools.r3_in_v5d(input=filename, output="imported")
        imported = np.array(garray.array3d("imported", env=session.env))
    header = (project / "PERMANENT/grid3/imported/cellhd").read_text()
    assert "Precision: 23" in header
    assert "CellType: double" in header
    expected = np.array(original).astype(np.float32).astype(np.float64)
    np.testing.assert_array_equal(np.sort(imported, None), np.sort(expected, None))
