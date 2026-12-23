# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.stats against counts in NumPy including regions other than the map"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (7, 11, 13)

# Precision of percentages in the output
PRINTED_PRECISION = 1e-5


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_stats_region") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


def write_array(name, array, session, dtype=np.float64):
    """Write an array with NaN for null and set the region to it"""
    depths, rows, cols = array.shape
    Tools(session=session).g_region(
        n=rows, s=0, e=cols, w=0, t=depths, b=0, res=1, res3=1
    )
    raster = garray.array3d(dtype=dtype, env=session.env)
    raster[...] = array
    assert raster.write(name, overwrite=True) == 0


@pytest.fixture(scope="module")
def volume(session):
    """Array of multiples of a quarter with nulls (scope: module)"""
    rng = np.random.default_rng(13)
    array = rng.integers(-20, 21, SHAPE) / 4
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume_double", array, session)
    write_array("volume_float", array, session, dtype=np.float32)
    return array


@pytest.fixture(params=["map", "partly_outside"])
def cells(request, session, volume):
    """Set the region and get the cells in it"""
    tools = Tools(session=session)
    if request.param == "map":
        tools.g_region(raster_3d="volume_double")
        return volume
    tools.g_region(n=9, s=-1, e=15, w=3, t=5, b=2, res=1, res3=1)
    padded = np.pad(volume, ((0, 0), (0, 1), (0, 2)), constant_values=np.nan)
    return padded[2:5, 2:, 3:]


def read_table(text):
    """Get rows of the table without the header and the summary"""
    return [line.split() for line in text.split("\n\n")[0].splitlines()[1:]]


@pytest.mark.parametrize("map_type", ["float", "double"])
def test_equal_values(session, cells, map_type):
    """Cells are counted for each value and for null"""
    text = Tools(session=session).r3_stats(input=f"volume_{map_type}", flags="e").text
    table = read_table(text)
    values, counts = np.unique(cells[~np.isnan(cells)], return_counts=True)
    assert [float(row[1]) for row in table[:-1]] == values.tolist()
    assert [int(row[-1]) for row in table[:-1]] == counts.tolist()
    assert table[-1][1] == "*"
    assert int(table[-1][-1]) == np.count_nonzero(np.isnan(cells))
    # The volume of one cell is 1.
    assert [float(row[-3]) for row in table] == [int(row[-1]) for row in table]
    assert [float(row[-2]) for row in table] == pytest.approx(
        [100 * int(row[-1]) / cells.size for row in table], abs=PRINTED_PRECISION
    )


@pytest.mark.parametrize("map_type", ["float", "double"])
@pytest.mark.parametrize("steps", [1, 2, 3, 8, 13, 100])
def test_subranges(session, volume, cells, map_type, steps):
    """Cells are counted in subranges of the range of the whole map

    The limits are computed as in the tool, by adding the step repeatedly.
    """
    text = (
        Tools(session=session)
        .r3_stats(input=f"volume_{map_type}", nsteps=steps, flags="c")
        .text
    )
    table = [line.split() for line in text.splitlines()]
    minimum = np.nanmin(volume)
    step = (np.nanmax(volume) - minimum) / steps
    limits = np.add.accumulate([minimum] + [step] * steps)[1:-1]
    values = cells[~np.isnan(cells)]
    counts = np.bincount(np.searchsorted(limits, values, side="right"), minlength=steps)
    assert [row[0] for row in table] == [*map(str, range(1, steps + 1)), "*"]
    assert [int(row[1]) for row in table[:-1]] == counts.tolist()
    assert int(table[-1][1]) == np.count_nonzero(np.isnan(cells))
