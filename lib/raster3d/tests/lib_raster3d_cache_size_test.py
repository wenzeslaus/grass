# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test number of tiles in the cache of a 3D raster and values with few tiles"""

import os
import subprocess
import sys

import numpy as np
import pytest

import grass.script as gs
from grass.script import array as garray
from grass.tools import Tools

ROWS = COLS = 160
DEPTHS = 12
# With 4 x 4 x 4 tiles, one layer has 1600 tiles.
TILE_DIMENSION = "4x4x4"

CACHE_ENVIRONMENTS = {
    "unset": {},
    "one tile": {"RASTER3D_MAX_CACHE_SIZE": "1"},
    "some tiles": {"RASTER3D_DEFAULT_CACHE_SIZE": "50"},
    "all tiles": {
        "RASTER3D_DEFAULT_CACHE_SIZE": "100000",
        "RASTER3D_MAX_CACHE_SIZE": "1000000000",
    },
}

# DCELL tiles with the dimensions which are set in the script
TILE_BYTES = 16 * 16 * 8 * 8

CACHE_SIZE_SCRIPT = """\
import sys
from ctypes import POINTER, byref, cast

import grass.lib.raster3d as r3
from grass.lib.gis import G_gisinit
from grass.lib.raster import DCELL_TYPE

rows, cols, depths = [int(value) for value in sys.argv[1:4]]

G_gisinit("test")
r3.Rast3d_init_defaults()
r3.Rast3d_set_tile_dimension(16, 16, 8)
for call in sys.argv[5:]:
    name, value = call.split("=")
    getattr(r3, name)(int(value))

region = r3.RASTER3D_Region()
region.north, region.south = rows, 0
region.east, region.west = cols, 0
region.top, region.bottom = depths, 0
region.rows, region.cols, region.depths = rows, cols, depths
r3.Rast3d_adjust_region(byref(region))

handle = r3.Rast3d_open_cell_new(
    "cache_size", DCELL_TYPE, getattr(r3, sys.argv[4]), byref(region)
)
cache = cast(handle, POINTER(r3.RASTER3D_Map)).contents.cache
print(cast(cache, POINTER(r3.RASTER3D_cache)).contents.nofElts if cache else 0)
"""


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in an XY project with a 3D raster which has many small tiles"""
    project = tmp_path_factory.mktemp("raster3d_cache") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(n=ROWS, s=0, e=COLS, w=0, t=DEPTHS, b=0, res3=1, tbres=1)
        array = garray.array3d(env=session.env)
        array[...] = reference()
        array.write(mapname="large_tiles", null="nan")
        tools.r3_retile(
            input="large_tiles", output="small_tiles", tiledimension=TILE_DIMENSION
        )
        yield session


def reference():
    """Values which are different in each cell, with nulls as NaN"""
    values = np.arange(DEPTHS * ROWS * COLS, dtype=np.float64)
    values[::7] = np.nan
    return values.reshape((DEPTHS, ROWS, COLS))


@pytest.fixture(params=CACHE_ENVIRONMENTS.values(), ids=CACHE_ENVIRONMENTS.keys())
def cache_env(request, session):
    """Environment of the session with the cache variables set"""
    return session.env | request.param


def test_mapcalc_reads_and_writes_values(session, cache_env):
    """Values read and written by r3.mapcalc do not depend on the cache"""
    tools = Tools(env=cache_env, overwrite=True)
    tools.r3_mapcalc(expression="output = 2 * small_tiles + 1")
    output = garray.array3d(mapname="output", null="nan", env=session.env)
    np.testing.assert_array_equal(output, 2 * reference() + 1)


def test_univar_reads_values(cache_env):
    """Statistics from r3.univar do not depend on the cache"""
    result = Tools(env=cache_env).r3_univar(map="small_tiles", flags="g").keyval
    values = reference()
    assert result["n"] == np.count_nonzero(~np.isnan(values))
    assert result["null_cells"] == np.count_nonzero(np.isnan(values))
    assert result["min"] == np.nanmin(values)
    assert result["max"] == np.nanmax(values)
    assert result["sum"] == pytest.approx(np.nansum(values), rel=1e-12)


def cache_size(
    session, tmp_path, shape, cache="RASTER3D_USE_CACHE_DEFAULT", env=None, calls=()
):
    """Return number of tiles in the cache of a new map (0 without a cache)

    Library functions in calls (name=value) are called before opening the map.
    Runs in a subprocess because the library reads the environment only once.
    """
    script = tmp_path / "cache_size.py"
    script.write_text(CACHE_SIZE_SCRIPT, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script), *map(str, shape), cache, *calls],
        env=session.env | (env or {}),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return int(result.stdout)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((160, 160, 16), 200), ((160, 160, 800), 1000)],
    ids=["whole map fits", "tall map"],
)
def test_cache_of_map_with_small_layer(session, tmp_path, shape, expected):
    """The cache has all tiles of a small map, 1000 (current default) of a tall one"""
    assert cache_size(session, tmp_path, shape) == expected


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"RASTER3D_DEFAULT_CACHE_SIZE": "0"}, 0),
        ({"RASTER3D_DEFAULT_CACHE_SIZE": "5"}, 5),
        ({"RASTER3D_MAX_CACHE_SIZE": str(64 * TILE_BYTES)}, 64),
        ({"RASTER3D_MAX_CACHE_SIZE": "1"}, 1),
        (
            {
                "RASTER3D_DEFAULT_CACHE_SIZE": "12000",
                "RASTER3D_MAX_CACHE_SIZE": "1000000000",
            },
            12000,
        ),
    ],
)
def test_environment_variables_set_cache_size(session, tmp_path, env, expected):
    """The variables decide for a map with 10000 tiles in each of 2 layers"""
    assert cache_size(session, tmp_path, (1600, 1600, 16), env=env) == expected


CACHE_CODES = [
    "RASTER3D_USE_CACHE_DEFAULT",
    "RASTER3D_USE_CACHE_XY",
    "RASTER3D_USE_CACHE_XYZ",
]


@pytest.mark.parametrize("cache", CACHE_CODES)
def test_cache_holds_one_layer(session, tmp_path, cache):
    """The cache has one of the two layers, 10000 tiles (156 MiB)"""
    assert cache_size(session, tmp_path, (1600, 1600, 16), cache=cache) == 10000


@pytest.mark.parametrize("cache", CACHE_CODES)
def test_cache_with_layer_over_limit(session, tmp_path, cache):
    """The cache is 1024 tiles when a layer has 19600

    These are 16 MiB and over 300 MiB, the current default limits.
    """
    assert cache_size(session, tmp_path, (2240, 2240, 16), cache=cache) == 1024


def test_limit_variable_replaces_default_limits(session, tmp_path):
    """The limit from the variable is used when smaller or larger than default"""
    for limit, expected in [(4000, 4000), (19600, 19600), (30000, 19600)]:
        env = {"RASTER3D_MAX_CACHE_SIZE": str(limit * TILE_BYTES)}
        size = cache_size(session, tmp_path, (2240, 2240, 16), env=env)
        assert size == expected, limit


@pytest.mark.parametrize(
    ("call", "expected"),
    [("Rast3d_set_cache_size=5", 5), (f"Rast3d_set_cache_limit={64 * TILE_BYTES}", 64)],
)
def test_functions_set_cache_size(session, tmp_path, call, expected):
    """Values set by a tool replace the defaults as the variables do"""
    size = cache_size(session, tmp_path, (1600, 1600, 16), calls=[call])
    assert size == expected
