# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r.to.rast3elev

The reference files in the data directory come from the former shell test.
test_elev_volume_{float,double}_N.ref is the expected r3.out.ascii output of
the 3D raster created by case N.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

DATA_DIR = Path(__file__).parent / "data"

# Elevation (and value) rasters named elev_<value>_<type>
ELEVATIONS = (5, 20, 25, 45)

# Reference number, options, and input and elevation rasters (without type
# suffix). The former shell test also ran case 5 with -l, but wrote it to the
# same output as -lu, so only -lu was ever compared with the reference.
CASES = [
    (1, {"lower": 0, "upper": 2}, ["raster"], ["elev_25"]),
    (2, {"upper": 2}, ["raster"], ["elev_25"]),
    (3, {}, ["raster"], ["elev_25"]),
    (4, {"flags": "u"}, ["raster"], ["elev_25"]),
    (5, {"flags": "lu"}, ["raster"], ["elev_25"]),
    (6, {}, ["raster"], ["elev_20"]),
    (7, {"flags": "u"}, ["elev_25", "elev_45"], ["elev_25", "elev_45"]),
    (
        8,
        {"flags": "l"},
        ["elev_45", "elev_25", "elev_5"],
        ["elev_45", "elev_25", "elev_5"],
    ),
]


@pytest.fixture(scope="module")
def elevation_session(tmp_path_factory):
    """Session with value and elevation rasters (scope: module)"""
    project = tmp_path_factory.mktemp("r_to_rast3elev") / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(s=0, n=80, w=0, e=100, b=0, t=50, res=10, res3=10)
        for value in ELEVATIONS:
            tools.r_mapcalc(expression=f"elev_{value}_float = float({value})")
            tools.r_mapcalc(expression=f"elev_{value}_double = double({value})")
        tools.r_mapcalc(expression="raster_float = float(1)")
        tools.r_mapcalc(expression="raster_double = double(2)")
        yield session


@pytest.mark.parametrize("data_type", ["float", "double"])
@pytest.mark.parametrize(("number", "options", "inputs", "elevations"), CASES)
def test_rast3elev_matches_reference(
    elevation_session, data_type, number, options, inputs, elevations
):
    """3D raster made from value and elevation rasters matches the reference"""
    tools = Tools(session=elevation_session)
    output = f"test_elev_volume_{data_type}_{number}"
    tools.r_to_rast3elev(
        input=[f"{name}_{data_type}" for name in inputs],
        elevation=[f"{name}_{data_type}" for name in elevations],
        output=output,
        **options,
    )
    data = tools.r3_out_ascii(input=output, precision=0).stdout
    assert data == (DATA_DIR / f"{output}.ref").read_text()


@pytest.mark.parametrize(
    "options",
    [
        {"input": "raster_double", "elevation": "elev_25_double", "flags": "lu"},
        {
            "input": ["elev_45_double", "elev_25_double"],
            "elevation": ["elev_45_double", "elev_25_double"],
            "lower": 1,
        },
    ],
    ids=["one_elevation", "two_elevations"],
)
def test_mask(elevation_session, options):
    """Cells which are null in the 3D mask are null only with the flag"""
    tools = Tools(session=elevation_session, overwrite=True)
    env = elevation_session.env
    mask = garray.array3d(env=env)
    masked_out = np.random.default_rng(1).random(mask.shape) < 0.4
    mask[...] = np.where(masked_out, np.nan, 1)
    tools.r_to_rast3elev(**options, output="without_mask")
    assert mask.write("RASTER3D_MASK") == 0
    masked_options = {**options, "flags": options.get("flags", "") + "m"}
    try:
        tools.r_to_rast3elev(**options, output="mask_not_used")
        tools.r_to_rast3elev(**masked_options, output="masked")
    finally:
        tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")
    values = garray.array3d("without_mask", null=np.nan, env=env)
    assert np.count_nonzero(~np.isnan(values[masked_out])) > 0
    np.testing.assert_array_equal(
        garray.array3d("mask_not_used", null=np.nan, env=env), values
    )
    np.testing.assert_array_equal(
        garray.array3d("masked", null=np.nan, env=env),
        np.where(masked_out, np.nan, values),
    )
