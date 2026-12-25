# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.flow in computational regions which differ from the input maps"""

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
    """Session in an XY project with a scalar map and a vector field (scope: module)"""
    project = tmp_path_factory.mktemp("r3_flow") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**MAP_REGION)
        # The expressions are not symmetric, so each part of the maps is different.
        # With the linear term, the direction of the gradient changes with resolution.
        for expression in (
            "scalar = 3.0 * col()^2 + 2.0 * row()^2 + 5.0 * depth()^2 - 25 * col()",
            "field_x = double(row() - 5) / 8",
            "field_y = double(col() - depth()) / 8",
            "field_z = double(depth() + row() - col()) / 16",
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


@pytest.mark.parametrize("input_type", ["scalar", "field"])
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"w": 40, "n": 90, "b": 20}, id="subset"),
        pytest.param(
            {"w": -20, "e": 120, "n": 140, "s": 30, "b": -20, "t": 60}, id="shifted"
        ),
        pytest.param({"w": 50, "e": 110, "n": 90, "s": 40, "res3": 5}, id="finer"),
        pytest.param({"e": 140, "res3": 20}, id="coarser"),
        # The tool reads blocks of 4 x 4 x 4 cells, so some are outside of the region.
        pytest.param({"b": 20, "t": 40}, id="two_depths"),
    ],
)
def test_region(session, changes, input_type):
    """Result is the same as for maps which were resampled to the region before"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    maps = ["scalar"] if input_type == "scalar" else FIELD
    for name in maps:
        tools.r3_mapcalc(expression=f"{name}_resampled = {name}")
    option = "input" if input_type == "scalar" else "vector_field"
    accumulation, lines = compute_flow(session, "direct", **{option: maps})
    expected_accumulation, expected_lines = compute_flow(
        session, "expected", **{option: [f"{name}_resampled" for name in maps]}
    )
    assert np.nanmax(expected_accumulation) > 1
    np.testing.assert_array_equal(accumulation, expected_accumulation)
    assert lines == expected_lines
