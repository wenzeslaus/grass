# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.flow with float input"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

MAP_REGION = {"n": 120, "s": 0, "e": 150, "w": 0, "t": 80, "b": 0, "res3": 10}
FIELD = ["field_x", "field_y", "field_z"]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in an XY project with a float and a double vector field (scope: module)"""
    project = tmp_path_factory.mktemp("r3_flow") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**MAP_REGION)
        # All values can be stored exactly as float.
        for expression in (
            "field_x = double(row() - 5) / 8",
            "field_y = double(col() - depth()) / 8",
            "field_z = double(depth() + row() - col()) / 16",
            "field_x_float = float(field_x)",
            "field_y_float = float(field_y)",
            "field_z_float = float(field_z)",
        ):
            tools.r3_mapcalc(expression=expression)
        yield session


def compute_flow(session, name, **inputs):
    """Get flow accumulation as an array and flow lines as text"""
    tools = Tools(session=session, overwrite=True)
    tools.r3_flow(**inputs, flowline=name, flowaccumulation=name, skip=[4, 3, 2])
    return (
        np.array(garray.array3d(name, null="nan", env=session.env)),
        tools.v_out_ascii(input=name, format="standard", precision=8).stdout.split(
            "VERTI:"
        )[1],
    )


def test_float_vector_field(session):
    """Float maps give the same result as double maps with the same values"""
    Tools(session=session).g_region(**MAP_REGION)
    accumulation, lines = compute_flow(
        session, "float", vector_field=[f"{name}_float" for name in FIELD]
    )
    expected_accumulation, expected_lines = compute_flow(
        session, "double", vector_field=FIELD
    )
    np.testing.assert_array_equal(accumulation, expected_accumulation)
    assert lines == expected_lines
