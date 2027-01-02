# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test files written by r3.out.netcdf with the netCDF driver of GDAL

The expected values are taken from the array which was written as the 3D raster,
and the coordinates of cell centers are computed from the region.
"""

import os
import shutil

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

gdal = pytest.importorskip("osgeo.gdal", reason="GDAL for Python is not available")

# The numbers of depths, rows, and columns differ, and the bottom is not zero.
SHAPE = (4, 5, 7)
REGION = {"n": 40, "s": -10, "e": 90, "w": 20, "t": 15, "b": -5}
RESOLUTION = {"res3": 10, "tbres": 5}
# Default fill value of the netCDF library for both float and double
NC_FILL = 9.9692099683868690e36


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_out_netcdf") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        require_netcdf(session)
        yield session


def require_netcdf(session):
    """Skip the test when the tool or the GDAL driver is not available"""
    if not shutil.which("r3.out.netcdf", path=session.env["PATH"]):
        pytest.skip("r3.out.netcdf is not available")
    if not gdal.GetDriverByName("netCDF"):
        pytest.skip("The netCDF driver of GDAL is not available")


@pytest.fixture
def tools(session):
    """Tools with the region of the 3D raster"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**REGION, **RESOLUTION)
    return tools


@pytest.fixture(scope="module")
def volume(session):
    """Array with nulls written as 3D rasters of both types (scope: module)

    The 3D rasters consist of several tiles.
    """
    rng = np.random.default_rng(1)
    array = rng.normal(0, 100, SHAPE)
    array[rng.random(SHAPE) < 0.1] = np.nan
    tools = Tools(session=session)
    tools.g_region(**REGION, **RESOLUTION)
    for name, dtype in (("float", np.float32), ("double", np.float64)):
        raster = garray.array3d(dtype=dtype, env=session.env)
        raster[...] = array
        assert raster.write(f"{name}_one_tile") == 0
        tools.r3_retile(
            input=f"{name}_one_tile", output=f"volume_{name}", tiledimension="3x2x3"
        )
    return array


def read_netcdf(path):
    """Read all arrays with their dimensions and attributes as a dictionary"""
    result = {}
    with gdal.ExceptionMgr(useExceptions=True):
        dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
        group = dataset.GetRootGroup()
        for name in group.GetMDArrayNames():
            array = group.OpenMDArray(name)
            result[name] = {
                "values": array.ReadAsArray(),
                "dimensions": [item.GetName() for item in array.GetDimensions()],
                "unit": array.GetUnit(),
                "null": array.GetNoDataValue(),
                "crs": array.GetSpatialRef(),
                **{item.GetName(): item.Read() for item in array.GetAttributes()},
            }
    return result


@pytest.mark.parametrize("null", [None, -9999.5])
@pytest.mark.parametrize(
    ("volume_type", "dtype"), [("float", np.float32), ("double", np.float64)]
)
def test_values(tools, volume, tmp_path, volume_type, dtype, null):
    """All cells are written in the type of the map from the bottom and north"""
    options = {} if null is None else {"null": null}
    tools.r3_out_netcdf(
        input=f"volume_{volume_type}", output=tmp_path / "file.nc", **options
    )
    variable = read_netcdf(tmp_path / "file.nc")[f"volume_{volume_type}"]
    assert variable["dimensions"] == ["z", "y", "x"]
    assert variable["values"].dtype == dtype
    fill = dtype(NC_FILL if null is None else null)
    expected = np.where(np.isnan(volume), fill, volume.astype(dtype))
    np.testing.assert_array_equal(variable["values"], expected)
    # The default fill value is written without an attribute, so GDAL has no null.
    assert variable["null"] == null
    assert variable["valid_min"] == np.nanmin(volume.astype(dtype))
    assert variable["valid_max"] == np.nanmax(volume.astype(dtype))


def test_coordinates(tools, volume, tmp_path):
    """Coordinates are centers of cells in the region"""
    tools.r3_out_netcdf(input="volume_double", output=tmp_path / "file.nc")
    content = read_netcdf(tmp_path / "file.nc")
    for name, axis, values in (
        ("x", "X", [25, 35, 45, 55, 65, 75, 85]),
        ("y", "Y", [35, 25, 15, 5, -5]),
        ("z", "Z", [-2.5, 2.5, 7.5, 12.5]),
    ):
        np.testing.assert_array_equal(content[name]["values"], values)
        assert content[name]["axis"] == axis
        assert content[name]["standard_name"] == f"projection_{name}_coordinate"
    for name in ("x", "y", "z"):
        assert content[name]["unit"] == "meter"


def test_region(tools, volume, tmp_path):
    """Cells outside of the map are null in a region partly outside of it"""
    tools.g_region(n=20, s=-30, e=110, w=40, t=30, b=5)
    tools.r3_out_netcdf(input="volume_double", output=tmp_path / "file.nc", null=-9999)
    content = read_netcdf(tmp_path / "file.nc")
    expected = np.full((5, 5, 7), -9999.0)
    expected[:2, :3, :5] = np.nan_to_num(volume[2:, 2:, 2:], nan=-9999)
    np.testing.assert_array_equal(content["volume_double"]["values"], expected)
    np.testing.assert_array_equal(content["x"]["values"], np.arange(45, 110, 10))
    np.testing.assert_array_equal(content["y"]["values"], np.arange(15, -30, -10))
    np.testing.assert_array_equal(content["z"]["values"], np.arange(7.5, 30, 5))


def test_mask(session, tools, volume, tmp_path):
    """Cells which are null in the 3D mask are null only with the flag"""
    masked_out = np.random.default_rng(3).random(SHAPE) < 0.4
    # The mask is written without r3.mask, so that only reading is tested.
    mask = garray.array3d(env=session.env)
    mask[...] = np.where(masked_out, np.nan, 1)
    assert mask.write("RASTER3D_MASK") == 0
    try:
        for name, flags in (("all.nc", ""), ("masked.nc", "m")):
            tools.r3_out_netcdf(
                input="volume_double", output=tmp_path / name, null=-9999, flags=flags
            )
    finally:
        tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")
    for name, expected in (
        ("all.nc", volume),
        ("masked.nc", np.where(masked_out, np.nan, volume)),
    ):
        np.testing.assert_array_equal(
            read_netcdf(tmp_path / name)["volume_double"]["values"],
            np.nan_to_num(expected, nan=-9999),
        )


@pytest.mark.parametrize(
    ("timestamp", "unit", "calendar"),
    [
        (None, "days since 1900-01-01 00:00:00", "none"),
        ("5 Jan 2001 12:30:15", "days since 2001-01-05 12:30:15", "gregorian"),
        ("3 days", "days", "none"),
    ],
    ids=["no_timestamp", "absolute", "relative"],
)
def test_time(request, tools, volume, tmp_path, timestamp, unit, calendar):
    """Depths are times with a temporal vertical unit

    The unit and the calendar without a timestamp are the current behavior.
    """
    # The timestamp of an overwritten 3D raster would remain.
    name = f"series_{request.node.callspec.id}"
    tools.g_copy(raster_3d=["volume_double", name])
    tools.r3_support(map=name, vunit="days")
    if timestamp:
        tools.r3_timestamp(map=name, date=timestamp)
    tools.g_region(tbres=1, b=-5, t=-1)
    tools.r3_out_netcdf(input=name, output=tmp_path / "file.nc", null=-9999)
    content = read_netcdf(tmp_path / "file.nc")
    assert content[name]["dimensions"] == ["time", "y", "x"]
    np.testing.assert_array_equal(content["time"]["values"], [0, 1, 2, 3])
    assert content["time"]["unit"] == unit
    assert content["time"]["calendar"] == calendar
    assert content["time"]["axis"] == "T"
    # The region is in the lowest depth of the map.
    np.testing.assert_array_equal(
        content[name]["values"],
        np.nan_to_num(np.stack([volume[0]] * 4), nan=-9999),
    )


@pytest.mark.parametrize(
    ("epsg", "names", "units", "method", "proj_string"),
    [
        (
            4326,
            ["longitude", "latitude"],
            ["degrees_east", "degrees_north"],
            None,
            b"+proj=longlat",
        ),
        (
            3358,
            ["x", "y"],
            ["meter", "meter"],
            "Lambert_Conformal_Conic_2SP",
            b"+proj=lcc",
        ),
        (
            2264,
            ["x", "y"],
            ["US_survey_foot", "US_survey_foot"],
            "Lambert_Conformal_Conic_2SP",
            b"+to_meter=0.3048006",
        ),
    ],
)
def test_projection(tmp_path, epsg, names, units, method, proj_string):
    """Names of axes depend on the projection, which is written with the flag"""
    gs.create_project(tmp_path / "project", epsg=epsg)
    with gs.setup.init(tmp_path / "project", env=os.environ.copy()) as session:
        require_netcdf(session)
        tools = Tools(session=session)
        tools.g_region(**REGION, **RESOLUTION)
        tools.r3_mapcalc(expression="volume = 1.0")
        tools.r3_out_netcdf(input="volume", output=tmp_path / "without.nc")
        tools.r3_out_netcdf(input="volume", output=tmp_path / "with.nc", flags="p")
    assert read_netcdf(tmp_path / "without.nc")["volume"]["crs"] is None
    assert b"crs" not in (tmp_path / "without.nc").read_bytes()
    content = read_netcdf(tmp_path / "with.nc")
    assert content["volume"]["dimensions"] == ["z", *reversed(names)]
    assert content["volume"]["crs"].GetAttrValue("PROJECTION") == method
    assert [content[name]["unit"] for name in names] == units
    np.testing.assert_array_equal(content[names[0]]["values"], np.arange(25, 90, 10))
    np.testing.assert_array_equal(content[names[1]]["values"], np.arange(35, -10, -10))
    # The attribute with the PROJ string is not accessible through GDAL. The file is
    # in the classic format, which has attributes as plain text.
    assert proj_string in (tmp_path / "with.nc").read_bytes()


def test_large_coordinates(tools, tmp_path):
    """Coordinates of cells are exact far from the origin"""
    tools.g_region(
        n=4000001, s=4000000, e=3000001, w=3000000, t=2000001, b=2000000, res3=0.125
    )
    tools.r3_mapcalc(expression="small_cells = 1.0")
    tools.r3_out_netcdf(input="small_cells", output=tmp_path / "file.nc")
    content = read_netcdf(tmp_path / "file.nc")
    centers = np.arange(0.0625, 1, 0.125)
    np.testing.assert_array_equal(content["x"]["values"], 3000000 + centers)
    np.testing.assert_array_equal(content["y"]["values"], 4000000 + centers[::-1])
    np.testing.assert_array_equal(content["z"]["values"], 2000000 + centers)


def test_latitude_longitude_coordinates(tmp_path):
    """Coordinates in degrees have double precision"""
    gs.create_project(tmp_path / "project", epsg=4326)
    with gs.setup.init(tmp_path / "project", env=os.environ.copy()) as session:
        require_netcdf(session)
        tools = Tools(session=session)
        tools.g_region(n=45.3, s=45, e=-120, w=-120.3, t=1, b=0, res3=0.1, tbres=1)
        tools.r3_mapcalc(expression="volume = 1.0")
        tools.r3_out_netcdf(input="volume", output=tmp_path / "file.nc")
    content = read_netcdf(tmp_path / "file.nc")
    for name, values in (
        ("longitude", [-120.25, -120.15, -120.05]),
        ("latitude", [45.25, 45.15, 45.05]),
    ):
        np.testing.assert_allclose(content[name]["values"], values, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("crs", "unit"),
    [
        ({"epsg": 2222}, "foot"),
        ({"epsg": 2264}, "US_survey_foot"),
        ({"proj4": "+proj=utm +zone=17 +datum=WGS84 +units=km"}, "kilometer"),
        # Gold Coast foot, which has no name in UDUNITS
        ({"epsg": 2136}, "0.304799710181509 meter"),
    ],
)
def test_units(tmp_path, crs, unit):
    """Units of x and y are the ones of the project"""
    gs.create_project(tmp_path / "project", **crs)
    with gs.setup.init(tmp_path / "project", env=os.environ.copy()) as session:
        require_netcdf(session)
        tools = Tools(session=session)
        tools.g_region(**REGION, **RESOLUTION)
        tools.r3_mapcalc(expression="volume = 1.0")
        tools.r3_out_netcdf(input="volume", output=tmp_path / "file.nc")
    content = read_netcdf(tmp_path / "file.nc")
    assert content["x"]["unit"] == unit
    assert content["y"]["unit"] == unit
    # The unit of z comes from the vertical unit of the map, which is not set.
    assert content["z"]["unit"] == "meter"
