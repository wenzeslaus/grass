# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.univar against statistics computed in NumPy"""

import json
import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (7, 11, 13)

# Relative tolerance for sums and for values which are only printed
TOLERANCE = 1e-11
PRINTED_TOLERANCE = 1e-13


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_univar") / "xy_test"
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
    """Array with nulls written as a double and a float map (scope: module)"""
    rng = np.random.default_rng(11)
    array = rng.normal(5, 100, SHAPE)
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume_double", array, session)
    write_array("volume_float", array, session, dtype=np.float32)
    return array


def statistics(cells):
    """Compute the basic statistics of an array with nulls"""
    values = cells[~np.isnan(cells)]
    return {
        "n": len(values),
        "null_cells": cells.size - len(values),
        "cells": cells.size,
        "min": values.min(),
        "max": values.max(),
        "range": values.max() - values.min(),
        "mean": values.mean(),
        "mean_of_abs": np.abs(values).mean(),
        "stddev": values.std(),
        "variance": values.var(),
        "coeff_var": 100 * values.std() / values.mean(),
        "sum": values.sum(),
    }


def percentile(values, percent):
    """Get the percentile as the tool does

    It is one of the sorted values, without interpolation.
    """
    return np.sort(values)[int(len(values) * percent / 100 - 0.5)]


@pytest.mark.parametrize("map_type", ["float", "double"])
@pytest.mark.parametrize("output_format", ["shell", "json"])
def test_statistics(session, volume, map_type, output_format):
    """Basic statistics are computed from the non-null cells"""
    tools = Tools(session=session)
    tools.g_region(raster_3d="volume_double")
    text = tools.r3_univar(map=f"volume_{map_type}", format=output_format).text
    if output_format == "json":
        result = json.loads(text)
    else:
        result = {key: float(value) for key, value in gs.parse_key_val(text).items()}
    dtype = np.float32 if map_type == "float" else np.float64
    expected = statistics(volume.astype(dtype).astype(np.float64))
    # Statistics of float maps are less precise.
    tolerance = 1e-6 if map_type == "float" else TOLERANCE
    assert {key: result[key] for key in expected} == pytest.approx(
        expected, rel=tolerance
    )
    for key in ("n", "null_cells", "cells"):
        assert result[key] == expected[key]


def test_extended_statistics(session, volume):
    """Quartiles, median, and percentiles are based on sorted values"""
    tools = Tools(session=session)
    tools.g_region(raster_3d="volume_double")
    percents = [5, 50, 97]
    result = tools.r3_univar(
        map="volume_double", format="json", flags="e", percentile=percents
    ).json
    values = volume[~np.isnan(volume)]
    assert result["first_quartile"] == pytest.approx(
        percentile(values, 25), rel=PRINTED_TOLERANCE
    )
    assert result["median"] == pytest.approx(np.median(values), rel=PRINTED_TOLERANCE)
    assert result["third_quartile"] == pytest.approx(
        percentile(values, 75), rel=PRINTED_TOLERANCE
    )
    assert [item["percentile"] for item in result["percentiles"]] == percents
    assert [item["value"] for item in result["percentiles"]] == pytest.approx(
        [percentile(values, percent) for percent in percents], rel=PRINTED_TOLERANCE
    )


def test_region(session, volume):
    """Statistics are computed from the cells of the current region

    The region is shifted and reaches outside of the map.
    """
    tools = Tools(session=session)
    tools.g_region(n=9, s=-1, e=15, w=3, t=5, b=2, res=1, res3=1)
    result = tools.r3_univar(map="volume_double", format="json").json
    padded = np.pad(volume, ((0, 0), (0, 1), (0, 2)), constant_values=np.nan)
    expected = statistics(padded[2:5, 2:, 3:])
    assert {key: result[key] for key in expected} == pytest.approx(
        expected, rel=TOLERANCE
    )


def test_zones(session, volume):
    """Statistics are computed for each zone and without cells with null zones"""
    zones = np.random.default_rng(2).integers(-2, 3, SHAPE).astype(np.float64)
    zones[zones == 1] = np.nan
    write_array("zones", zones, session)
    result = (
        Tools(session=session)
        .r3_univar(map="volume_double", zones="zones", format="json")
        .json
    )
    assert [item["zone"] for item in result] == [-2, -1, 0, 2]
    for item in result:
        expected = statistics(volume[zones == item["zone"]])
        assert {key: item[key] for key in expected} == pytest.approx(
            expected, rel=TOLERANCE
        )
