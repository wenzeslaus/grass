# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test that 3D raster maps are read back as they were written

The full arrays are compared, so the tests cover the assignment of cells to
tiles, compression, and the tile cache.
"""

import numpy as np
import pytest

# Tile dimensions as columns, rows, and depths. The map has 17 columns, 13 rows,
# and 11 depths.
TILES = ["1x1x1", "4x4x4", "5x4x3", "16x16x8", "17x13x11", "20x30x40"]

# Size of a 5x4x3 tile of doubles in memory in bytes
TILE_BYTES = 5 * 4 * 3 * 8

CACHES = {
    "no_cache": {"RASTER3D_DEFAULT_CACHE_SIZE": "0"},
    "one_tile": {"RASTER3D_MAX_CACHE_SIZE": "1"},
    "two_tiles": {"RASTER3D_MAX_CACHE_SIZE": str(2 * TILE_BYTES)},
    "seven_tiles": {"RASTER3D_MAX_CACHE_SIZE": str(7 * TILE_BYTES)},
}


def as_type(array, map_type):
    """Get values as they are stored in a map of the given type"""
    if map_type == "float":
        return array.astype(np.float32).astype(np.float64)
    return array


@pytest.mark.parametrize("map_type", ["float", "double"])
@pytest.mark.parametrize("tiles", TILES)
@pytest.mark.parametrize("compression", ["zip", "none"])
def test_tile_dimensions(volumes, values, map_type, tiles, compression):
    """Values do not depend on tile dimensions and compression"""
    volumes.set_region_to_array(values)
    name = f"tiles_{map_type}_{tiles}_{compression}"
    volumes.write(
        name, values, type=map_type, tiledimension=tiles, compression=compression
    )
    np.testing.assert_array_equal(volumes.read(name), as_type(values, map_type))
    info = volumes.tools().r3_info(map=name, flags="g").keyval
    assert f"{info['tiledimx']}x{info['tiledimy']}x{info['tiledimz']}" == tiles
    assert (
        info["datatype"].strip('"') == {"float": "FCELL", "double": "DCELL"}[map_type]
    )


@pytest.mark.parametrize("map_type", ["float", "double"])
def test_all_null(volumes, values, map_type):
    """Map with only nulls is read back as nulls"""
    volumes.set_region_to_array(values)
    nulls = np.full_like(values, np.nan)
    name = f"all_null_{map_type}"
    volumes.write(name, nulls, type=map_type, tiledimension="5x4x3")
    np.testing.assert_array_equal(volumes.read(name), nulls)


@pytest.mark.parametrize("tiles", TILES)
@pytest.mark.parametrize("flags", ["", "c"])
def test_retile(volumes, values, tiles, flags):
    """Retiling does not change values"""
    volumes.set_region_to_array(values)
    volumes.write("retile_input", values, type="double", tiledimension="5x4x3")
    volumes.tools().r3_retile(
        input="retile_input", output="retiled", tiledimension=tiles, flags=flags
    )
    np.testing.assert_array_equal(volumes.read("retiled"), values)


@pytest.mark.parametrize(
    ("map_type", "precision"), [("float", 23), ("float", 52), ("double", 52)]
)
def test_full_precision(volumes, values, map_type, precision):
    """Precision with all mantissa bits or more does not change values"""
    volumes.set_region_to_array(values)
    name = f"precision_{map_type}_{precision}"
    volumes.write(
        name, values, type=map_type, precision=precision, tiledimension="5x4x3"
    )
    np.testing.assert_array_equal(volumes.read(name), as_type(values, map_type))


@pytest.mark.parametrize("cache", CACHES)
@pytest.mark.parametrize("map_type", ["float", "double"])
def test_read_with_small_cache(volumes, values, cache, map_type):
    """Values do not depend on the size of the cache when reading"""
    volumes.set_region_to_array(values)
    volumes.write("cache_input", values, type=map_type, tiledimension="5x4x3")
    np.testing.assert_array_equal(
        volumes.read("cache_input", environment=CACHES[cache]),
        as_type(values, map_type),
    )


@pytest.mark.parametrize("order", ["nsbt", "snbt", "nstb", "sntb"])
@pytest.mark.parametrize("cache", ["one_tile", "two_tiles", "seven_tiles"])
def test_write_with_small_cache(volumes, values, cache, order):
    """Values do not depend on the size of the cache and order when writing

    The cache is smaller than a row of tiles, so incomplete tiles are moved to
    the temporary file and back.
    """
    volumes.set_region_to_array(values)
    volumes.write(
        "cache_output",
        values,
        environment=CACHES[cache],
        order=order,
        type="double",
        tiledimension="5x4x3",
    )
    np.testing.assert_array_equal(volumes.read("cache_output"), values)
