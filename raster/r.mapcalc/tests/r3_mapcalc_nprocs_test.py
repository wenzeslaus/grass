# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test that the output of r3.mapcalc does not depend on the number of threads"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The maps have several tiles in each direction. The last ones are not full, and
# the tiles of the FCELL and DCELL maps have different sizes.
SHAPE = (25, 60, 75)
MAP_REGION = {"n": 600, "s": 0, "e": 750, "w": 0, "t": 250, "b": 0, "res3": 10}

# One of the numbers is larger than the number of rows.
NPROCS = [4, SHAPE[1] + 3]

EXPRESSIONS = {
    "two_maps": "{out} = fcell + dcell",
    "map_twice": "{out} = fcell * fcell + dcell - fcell",
    "integer": "{out} = integer + int(dcell)",
    "neighbors": "{out} = fcell[-1,2,-1] + dcell[1,-3,1] + fcell[0,0,1] + fcell",
    "distant_neighbors": "{out} = fcell[30,0,0] - fcell[-20,0,-12]",
    "categories": "{out} = @integer + @integer[1,0,1] * 100",
    "colors": "{out} = r#fcell + 1000 * g#fcell + 1000000.0 * b#dcell + #dcell",
    "functions": "{out} = if(isnull(fcell), -1, median(fcell, dcell, integer))",
    "variables": "{out} = eval(a = fcell * 2, b = dcell[0,0,-1], a + b * a)",
    "rand": "{out} = rand(0.0, 1.0) + fcell * rand(0, 100)",
}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project with input maps (scope: module)"""
    project = tmp_path_factory.mktemp("r3_mapcalc_nprocs") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**MAP_REGION)
        rng = np.random.default_rng(1)
        for name, dtype in (("fcell", np.float32), ("dcell", np.float64)):
            raster = garray.array3d(dtype=dtype, env=session.env)
            raster[...] = rng.normal(0, 100, SHAPE)
            raster[rng.random(SHAPE) < 0.05] = np.nan
            assert raster.write(name) == 0
            tools.r3_colors(map=name, color="viridis")
        # Categories from 0 to 63 have a label.
        tools.r3_mapcalc(expression="integer = int(abs(dcell) / 10)", nprocs=1)
        assert gs.raster3d_info("integer", env=session.env)["max"] < 64
        env = gs.gisenv(env=session.env)
        mapset = Path(env["GISDBASE"], env["LOCATION_NAME"], env["MAPSET"])
        labels = "".join(f"{i}:{i + 0.5}\n" for i in range(64))
        (mapset / "grid3" / "integer" / "cats").write_text(
            f"# 64 categories\n\n\n0.00 0.00 0.00 0.00\n{labels}", encoding="utf-8"
        )
        yield session


def read(name, session):
    """Read a 3D raster map as double with NaN for nulls"""
    return garray.array3d(name, null="nan", dtype=np.float64, env=session.env)


def assert_same_maps(name, reference, session):
    """Compare the values, nulls, type, and range of two maps"""
    np.testing.assert_array_equal(read(name, session), read(reference, session))
    info = gs.raster3d_info(name, env=session.env)
    reference_info = gs.raster3d_info(reference, env=session.env)
    for key in ("datatype", "min", "max"):
        assert info[key] == reference_info[key]


@pytest.mark.parametrize("nprocs", NPROCS)
@pytest.mark.parametrize("name", EXPRESSIONS)
def test_expressions(session, name, nprocs):
    """Output is the same as with one thread"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    for output, threads in (("reference", 1), ("output", nprocs)):
        tools.r3_mapcalc(
            expression=EXPRESSIONS[name].format(out=output), seed=1, nprocs=threads
        )
    assert np.isfinite(read("reference", session)).any()
    assert_same_maps("output", "reference", session)


@pytest.mark.parametrize(
    "region",
    [
        pytest.param({"n": 540, "s": 30, "w": 20, "b": 40, "t": 200}, id="subset"),
        pytest.param({"n": 705, "s": 105, "b": -30, "t": 220}, id="shifted"),
        pytest.param({"n": 100, "e": 150, "t": 50, "res3": 5}, id="finer"),
        pytest.param({"res3": 30, "e": 720, "t": 240}, id="coarser"),
        pytest.param({"res3": 50, "tbres": 125}, id="much_coarser"),
        pytest.param({"n": 20}, id="few_rows"),
        pytest.param({"n": 20, "t": 20}, id="one_block"),
    ],
)
def test_regions(session, region):
    """Output is the same as with one thread in a region unlike the maps"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | region))
    for output, threads in (("reference", 1), ("output", NPROCS[0])):
        tools.r3_mapcalc(
            expression=f"{output} = fcell[1,1,-1] + dcell + depth()", nprocs=threads
        )
    assert np.isfinite(read("reference", session)).any()
    assert_same_maps("output", "reference", session)


@pytest.mark.parametrize("nprocs", [1, *NPROCS])
def test_coordinates(session, nprocs):
    """Cells have their own coordinates when there is no input map"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    tools.r3_mapcalc(
        expression=(
            "index = 1000000 * depth() + 1000 * row() + col()\n"
            "location = 1000000 * z() + 1000 * y() + x()"
        ),
        nprocs=nprocs,
    )
    depth, row, col = np.indices(SHAPE)
    np.testing.assert_array_equal(
        read("index", session), 1000000 * (depth + 1) + 1000 * (row + 1) + col + 1
    )
    np.testing.assert_array_equal(
        read("location", session),
        1000000 * (10 * depth + 5.0) + 1000 * (600 - 10 * row - 5.0) + 10 * col + 5,
    )


def test_several_outputs(session):
    """Outputs of several expressions with different types are right"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    tools.r3_mapcalc(
        expression="first = fcell * 2\nsecond = first + dcell\nthird = int(second)",
        nprocs=NPROCS[0],
    )
    first = read("fcell", session) * 2
    second = first + read("dcell", session)
    np.testing.assert_array_equal(read("first", session), first)
    np.testing.assert_array_equal(read("second", session), second)
    np.testing.assert_array_equal(read("third", session), np.trunc(second))


def test_output_replaces_input(session):
    """Input is read completely before the output replaces it

    This is the behavior of the current implementation with one thread, not
    a documented one. The test checks that threads do not change it.
    """
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    tools.r3_mapcalc(expression="replaced = dcell", nprocs=1)
    tools.r3_mapcalc(
        expression="replaced = replaced[1,0,1] + replaced", nprocs=NPROCS[0]
    )
    tools.r3_mapcalc(expression="reference = dcell[1,0,1] + dcell", nprocs=1)
    assert_same_maps("replaced", "reference", session)


@pytest.mark.parametrize("nprocs", [1, NPROCS[0]])
def test_wide_region(session, nprocs):
    """Rows of two million cells do not overflow the stack"""
    tools = Tools(session=session, overwrite=True)
    expression = "{} = r#fcell + int(@integer)"
    tools.g_region(**MAP_REGION)
    tools.g_region(n=10, t=10)
    tools.r3_mapcalc(expression=expression.format("reference"), nprocs=1)
    reference = read("reference", session)
    assert np.isfinite(reference).any()
    tools.g_region(e=20_000_000)
    tools.r3_mapcalc(expression=expression.format("wide"), nprocs=nprocs)
    wide = read("wide", session)
    np.testing.assert_array_equal(wide[..., : SHAPE[2]], reference)
    assert np.isnan(wide[..., SHAPE[2] :]).all()


def test_list_of_maps(session):
    """Each map is listed once"""
    result = Tools(session=session).r3_mapcalc(
        expression="output = fcell + dcell + fcell[0,0,1]", flags="l", nprocs=NPROCS[0]
    )
    inputs = result.text.splitlines()[1].removeprefix("input=").split(",")
    assert [name.split("@")[0] for name in inputs] == ["fcell", "dcell"]
