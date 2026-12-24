# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of r3.in.pdal

Expected values are computed by binning the points with NumPy.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
from grass.experimental import TemporaryMapsetSession
from grass.tools import ToolError, Tools

# The two files contain the same points. The LAS file, which has a CRS, was
# created from the text file, which does not have any, using:
# pdal translate points.csv points.las --writers.las.a_srs=EPSG:3358 \
#     --writers.las.minor_version=2 --writers.las.dataformat_id=0 \
#     --writers.las.scale_x=0.01 --writers.las.scale_y=0.01 \
#     --writers.las.scale_z=0.01
DATA = Path(__file__).parent / "data"
LAS_FILE = DATA / "points.las"
CSV_FILE = DATA / "points.csv"

# Number of cells differs for each axis, so swapped axes cannot be missed.
REGION = {
    "n": 222016,
    "s": 222000,
    "w": 637500,
    "e": 637512,
    "b": 100,
    "t": 110,
    "res3": 4,
    "tbres": 2,
}

OUTPUTS = ["n", "sum", "mean", "proportional_n", "proportional_sum"]
FEET_PER_METER = 3937 / 1200


def create_session(project, **kwargs):
    """Create a project and return its session or skip without the tool"""
    gs.create_project(project, **kwargs)
    session = gs.setup.init(project, env=os.environ.copy())
    if shutil.which("r3.in.pdal", path=session.env["PATH"]) is None:
        session.finish()
        pytest.skip("r3.in.pdal not available (GRASS built without PDAL)")
    return session


@pytest.fixture(scope="module")
def project_session(tmp_path_factory):
    """Session in a project with the CRS of the LAS file"""
    project = tmp_path_factory.mktemp("r3_in_pdal") / "epsg_3358"
    with create_session(project, epsg="3358") as session:
        yield session


@pytest.fixture
def tools(project_session):
    """Tools in a new mapset with a 3D region covering most of the points"""
    with (
        TemporaryMapsetSession(env=project_session.env) as session,
        Tools(session=session, consistent_return_value=True) as tools,
    ):
        tools.g_region(**REGION, res=1)
        yield tools


@pytest.fixture
def xy_tools(tmp_path):
    """Tools in a project without a CRS with the same region as other tests"""
    with (
        create_session(tmp_path / "xy") as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(**REGION, res=1)
        yield tools


@pytest.fixture
def feet_tools(tmp_path):
    """Tools in a project with the CRS of the LAS file, but in US survey feet"""
    with (
        create_session(tmp_path / "feet", epsg="3404") as session,
        Tools(session=session) as tools,
    ):
        yield tools


@pytest.fixture(scope="module")
def points():
    """Points in the files as an array with a named field for each dimension"""
    return np.genfromtxt(CSV_FILE, delimiter=",", names=True)


def read_map(tools, name):
    """Read 3D raster as an array indexed by depth, row, and column"""
    info = tools.r3_info(map=name, flags="g").keyval
    text = tools.r3_out_ascii(input=name, flags="h", null_value="nan", precision=9).text
    shape = [int(info[key]) for key in ("depths", "rows", "cols")]
    return np.array(text.split(), dtype=float).reshape(shape)


def bin_points(x, y, z, values, region=REGION):
    """Compute all outputs from coordinates and values of points"""
    cols = round((region["e"] - region["w"]) / region["res3"])
    rows = round((region["n"] - region["s"]) / region["res3"])
    depths = round((region["t"] - region["b"]) / region["tbres"])
    col = np.floor((x - region["w"]) / region["res3"]).astype(int)
    row = np.floor((region["n"] - y) / region["res3"]).astype(int)
    depth = np.floor((z - region["b"]) / region["tbres"]).astype(int)
    inside = (
        (col >= 0)
        & (col < cols)
        & (row >= 0)
        & (row < rows)
        & (depth >= 0)
        & (depth < depths)
    )
    index = (depth[inside], row[inside], col[inside])
    n = np.zeros((depths, rows, cols))
    np.add.at(n, index, 1)
    total = np.zeros((depths, rows, cols))
    np.add.at(total, index, values[inside])
    with np.errstate(invalid="ignore"):
        return {
            "n": n,
            "sum": total,
            "mean": total / n,
            "proportional_n": n / n.sum(axis=0),
            "proportional_sum": total / total.sum(axis=0),
        }


def bin_selected(points, selected=slice(None), values="Intensity", region=REGION):
    """Compute all outputs from a selection of the points in the files"""
    points = points[selected]
    return bin_points(points["X"], points["Y"], points["Z"], points[values], region)


def assert_maps(tools, expected, names):
    """Check that maps named as the outputs have the expected values"""
    for name in names:
        np.testing.assert_allclose(
            read_map(tools, name), expected[name], rtol=1e-6, err_msg=name
        )


def list_maps(tools):
    """List 3D rasters in the current mapset"""
    return tools.g_list(type="raster_3d", mapset=".").text.split()


def temporary_files(tools):
    """List files in the directory for temporary files of the mapset"""
    path = tools.g_gisenv(get="GISDBASE,LOCATION_NAME,MAPSET", sep="/").text
    return [file for file in Path(path, ".tmp").rglob("*") if file.is_file()]


def test_all_outputs(tools, points):
    """All outputs have correct values and nothing else is left in the mapset"""
    expected = bin_selected(points)
    # Check that the data cover the special cases, i.e., points outside of the
    # region, more points in a cell, a column without points, and a column with
    # points which have zero sum of values.
    assert 0 < expected["n"].sum() < len(points)
    assert expected["n"].max() > 1
    column_n = expected["n"].sum(axis=0)
    column_sum = expected["sum"].sum(axis=0)
    assert np.any(column_n == 0)
    assert np.any((column_n > 0) & (column_sum == 0))

    tools.r3_in_pdal(input=LAS_FILE, **{name: name for name in OUTPUTS})
    assert_maps(tools, expected, OUTPUTS)
    assert sorted(list_maps(tools)) == sorted(OUTPUTS)
    assert not temporary_files(tools)
    for name in OUTPUTS:
        assert str(LAS_FILE) in tools.r3_info(map=name, flags="h").text


@pytest.mark.parametrize("output", OUTPUTS)
def test_single_output(tools, points, output):
    """Each output can be created without the other ones"""
    tools.r3_in_pdal(input=LAS_FILE, **{output: output})
    assert_maps(tools, bin_selected(points), [output])


@pytest.mark.parametrize(
    ("parameters", "name"),
    [
        ({"dimension": "z"}, "Z"),
        ({"dimension": "number"}, "ReturnNumber"),
        ({"dimension": "returns"}, "NumberOfReturns"),
        ({"dimension": "class"}, "Classification"),
        ({"dimension": "source"}, "PointSourceId"),
        ({"user_dimension": "PointSourceId"}, "PointSourceId"),
    ],
)
def test_dimension(tools, points, parameters, name):
    """Values come from the selected dimension and iscale does not apply"""
    tools.r3_in_pdal(input=LAS_FILE, sum="sum", mean="mean", iscale=3, **parameters)
    assert_maps(tools, bin_selected(points, values=name), ["sum", "mean"])


@pytest.mark.parametrize("name", ["first", "mid", "last"])
def test_return_filter(tools, points, name):
    """Only points of the selected return are used

    The last return needs to be one of more returns as in other tools.
    """
    number = points["ReturnNumber"]
    returns = points["NumberOfReturns"]
    selected = {
        "first": number == 1,
        "mid": (number > 1) & (number < returns),
        "last": (returns > 1) & (number == returns),
    }[name]
    expected = bin_selected(points, selected)
    assert expected["n"].sum() > 0
    tools.r3_in_pdal(input=LAS_FILE, n="n", return_filter=name)
    assert_maps(tools, expected, ["n"])


@pytest.mark.parametrize("classes", [[2], [3, 5]])
def test_class_filter(tools, points, classes):
    """Only points of the selected classes are used"""
    expected = bin_selected(points, np.isin(points["Classification"], classes))
    tools.r3_in_pdal(input=LAS_FILE, n="n", class_filter=classes)
    assert_maps(tools, expected, ["n"])


def test_intensity_scale_and_range(tools, points):
    """The scale applies to values and to the values tested by the filter"""
    scaled = points.copy()
    scaled["Intensity"] *= 0.1
    selected = (scaled["Intensity"] >= 5) & (scaled["Intensity"] <= 12)
    expected = bin_selected(scaled, selected)
    tools.r3_in_pdal(input=LAS_FILE, n="n", sum="sum", iscale=0.1, irange=(5, 12))
    assert_maps(tools, expected, ["n", "sum"])


def test_intensity_range_with_other_dimension(tools, points):
    """The filter uses intensity even when values come from another dimension"""
    selected = (points["Intensity"] >= 50) & (points["Intensity"] <= 120)
    expected = bin_selected(points, selected, values="Classification")
    tools.r3_in_pdal(input=LAS_FILE, sum="sum", irange=(50, 120), dimension="class")
    assert_maps(tools, expected, ["sum"])


def test_zscale(tools, points):
    """The scale applies to the coordinate and to Z used as a value"""
    region = {**REGION, "b": 50, "t": 55, "tbres": 1}
    tools.g_region(**region)
    z = points["Z"] * 0.5
    expected = bin_points(points["X"], points["Y"], z, z, region)
    assert expected["n"].sum() > 0
    tools.r3_in_pdal(input=LAS_FILE, n="n", mean="mean", zscale=0.5, dimension="z")
    assert_maps(tools, expected, ["n", "mean"])


@pytest.mark.parametrize("flags", ["", "d"])
def test_base_raster(tools, points, flags):
    """Z is relative to the base raster and points in its null cells are not used

    With coarse 2D computational region, only the -d flag gives values from the
    original cells.
    """
    tools.r_mapcalc(expression="base = if(row() == 6, null(), 90 + col())")
    region = {**REGION, "b": 0, "t": 20, "tbres": 4}
    tools.g_region(**region)
    if flags:
        tools.g_region(res=4)
    with_base = points[np.floor(REGION["n"] - points["Y"]) != 5]
    assert 0 < len(with_base) < len(points)
    z = with_base["Z"] - (91 + np.floor(with_base["X"] - REGION["w"]))
    expected = bin_points(with_base["X"], with_base["Y"], z, z, region)
    tools.r3_in_pdal(
        input=LAS_FILE,
        n="n",
        mean="mean",
        base_raster="base",
        dimension="z",
        flags=flags,
    )
    assert_maps(tools, expected, ["n", "mean"])


def test_base_raster_in_coarse_region(tools, points):
    """Without the -d flag, resolution of the region is used for the base raster

    A cell in the coarse resolution has the value from its center.
    """
    tools.r_mapcalc(expression="base = 90 + col()")
    region = {**REGION, "b": 0, "t": 20, "tbres": 4}
    tools.g_region(**region)
    tools.g_region(ewres=3)
    z = points["Z"] - (92 + 3 * np.floor((points["X"] - REGION["w"]) / 3))
    expected = bin_points(points["X"], points["Y"], z, z, region)
    tools.r3_in_pdal(
        input=LAS_FILE, n="n", mean="mean", base_raster="base", dimension="z"
    )
    assert_maps(tools, expected, ["n", "mean"])


def test_base_raster_does_not_change_intensity(tools, points):
    """Values of the base raster are not subtracted from other dimensions"""
    tools.r_mapcalc(expression="base = 2")
    region = {**REGION, "b": 98, "t": 108}
    tools.g_region(**region)
    tools.r3_in_pdal(input=LAS_FILE, n="n", sum="sum", base_raster="base")
    assert_maps(tools, bin_selected(points), ["n", "sum"])


def test_region_partially_covered(tools, points):
    """Region extending beyond the points and not containing all of them"""
    region = {
        **REGION,
        "n": 222024,
        "s": 222006,
        "w": 637491,
        "e": 637506,
        "b": 104,
        "t": 118,
        "res3": 3,
    }
    tools.g_region(**region)
    expected = bin_selected(points, region=region)
    assert 0 < expected["n"].sum() < bin_selected(points)["n"].sum()
    tools.r3_in_pdal(input=LAS_FILE, **{name: name for name in OUTPUTS})
    assert_maps(tools, expected, OUTPUTS)


def test_points_on_boundaries(tools, tmp_path):
    """Lower column, row, and depth edges belong to a cell, upper edges do not"""
    center = {"X": 637506, "Y": 222010, "Z": 105}
    edges = [
        ("X", REGION["w"], True),
        ("X", REGION["e"], False),
        ("Y", REGION["n"], True),
        ("Y", REGION["s"], False),
        ("Z", REGION["b"], True),
        ("Z", REGION["t"], False),
    ]
    for axis, value, inside in edges:
        point = {**center, axis: value}
        file = tmp_path / "point.csv"
        file.write_text(f"X,Y,Z\n{point['X']},{point['Y']},{point['Z']}\n")
        tools.r3_in_pdal(input=file, n="n", flags="o", overwrite=True)
        assert read_map(tools, "n").sum() == inside, (axis, value)


def test_no_points_in_region(tools):
    """Region without points gives zeros for counts and nulls for means"""
    tools.g_region(b=200, t=210)
    result = tools.r3_in_pdal(input=LAS_FILE, n="n", mean="mean")
    assert "No points" in result.stderr
    assert np.all(read_map(tools, "n") == 0)
    assert np.all(np.isnan(read_map(tools, "mean")))


def test_file_list(tools, points, tmp_path):
    """Points from all files in the list are used"""
    file_list = tmp_path / "files.txt"
    file_list.write_text(f"{LAS_FILE}\n{CSV_FILE}\n")
    tools.r3_in_pdal(file=file_list, n="n", mean="mean", flags="o")
    expected = bin_selected(np.concatenate([points, points]))
    assert_maps(tools, expected, ["n", "mean"])


def test_reprojection(feet_tools, points):
    """Points in a different CRS are reprojected

    The two CRSs differ only in units, so the expected coordinates are
    a multiple of the original ones. Z is not changed because the CRS of the
    file does not have a vertical component.
    """
    region = {
        key: value * FEET_PER_METER if key in {"n", "s", "w", "e", "res3"} else value
        for key, value in REGION.items()
    }
    feet_tools.g_region(**region)
    feet_tools.r3_in_pdal(input=LAS_FILE, n="n", mean="mean")
    assert_maps(feet_tools, bin_selected(points), ["n", "mean"])
    # The same with a CRS provided by the user
    feet_tools.r3_in_pdal(
        input=CSV_FILE, n="n", mean="mean", input_srs="EPSG:3358", overwrite=True
    )
    assert_maps(feet_tools, bin_selected(points), ["n", "mean"])


def test_override_crs_check(feet_tools, points):
    """The -o flag uses coordinates of a file with a different CRS as they are"""
    feet_tools.g_region(**REGION)
    feet_tools.r3_in_pdal(input=LAS_FILE, n="n", flags="o")
    assert_maps(feet_tools, bin_selected(points), ["n"])


def test_input_srs_overrides_crs_of_file(tools, points):
    """CRS from the user is used even when CRS of the file matches the project"""
    region = {
        key: value / FEET_PER_METER if key in {"n", "s", "w", "e"} else value
        for key, value in REGION.items()
    }
    region["res3"] = 1
    tools.g_region(**region)
    tools.r3_in_pdal(input=LAS_FILE, n="n", input_srs="EPSG:3404")
    # The points are away from cell boundaries, so differences in conversion
    # do not change the number of points in the region.
    assert read_map(tools, "n").sum() == bin_selected(points)["n"].sum()


def test_undefined_crs(tools, points):
    """File without a CRS needs the -o flag or a CRS from the user"""
    with pytest.raises(ToolError, match=r"not\s+defined"):
        tools.r3_in_pdal(input=CSV_FILE, n="n")
    assert not list_maps(tools)
    tools.r3_in_pdal(input=CSV_FILE, n="n", flags="o")
    assert_maps(tools, bin_selected(points), ["n"])
    tools.r3_in_pdal(input=CSV_FILE, n="n", input_srs="EPSG:3358", overwrite=True)
    assert_maps(tools, bin_selected(points), ["n"])


def test_xy_project(xy_tools, points):
    """Project without a CRS accepts a file with a CRS only with the -o flag"""
    xy_tools.r3_in_pdal(input=CSV_FILE, n="n")
    assert_maps(xy_tools, bin_selected(points), ["n"])
    with pytest.raises(ToolError, match=r"has\s+no\s+coordinate"):
        xy_tools.r3_in_pdal(input=LAS_FILE, n="n", overwrite=True)
    with pytest.raises(ToolError, match=r"input_srs>\s+cannot"):
        xy_tools.r3_in_pdal(
            input=CSV_FILE, n="n", input_srs="EPSG:3358", overwrite=True
        )
    xy_tools.r3_in_pdal(input=LAS_FILE, n="n", flags="o", overwrite=True)
    assert_maps(xy_tools, bin_selected(points), ["n"])


def test_missing_dimension(tools, points, tmp_path):
    """Missing dimension is an error only when it is needed"""
    file = tmp_path / "coordinates.csv"
    np.savetxt(
        file,
        points[["X", "Y", "Z"]],
        fmt="%.2f",
        delimiter=",",
        header="X,Y,Z",
        comments="",
    )
    # The first file has the dimension, so all files need to be checked.
    file_list = tmp_path / "files.txt"
    file_list.write_text(f"{CSV_FILE}\n{file}\n")
    for parameters in [
        {"mean": "n"},
        {"n": "n", "irange": (0, 10)},
        {"n": "n", "class_filter": 2},
        {"n": "n", "return_filter": "first"},
        {"sum": "n", "user_dimension": "Unknown"},
    ]:
        with pytest.raises(ToolError, match=r"do\s+not\s+have\s+dimension"):
            tools.r3_in_pdal(file=file_list, flags="o", **parameters)
    assert not list_maps(tools)
    tools.r3_in_pdal(input=file, n="n", flags="o")
    assert_maps(tools, bin_selected(points), ["n"])


def test_nothing_left_after_error(tools, tmp_path):
    """Error in one of the files does not leave maps or temporary files"""
    incomplete = tmp_path / "incomplete.las"
    incomplete.write_bytes(LAS_FILE.read_bytes()[:-30])
    file_list = tmp_path / "files.txt"
    for file in [incomplete, tmp_path / "does_not_exist.las"]:
        file_list.write_text(f"{LAS_FILE}\n{file}\n")
        with pytest.raises(ToolError, match=file.stem):
            tools.r3_in_pdal(file=file_list, **{name: name for name in OUTPUTS})
        assert not list_maps(tools)
        assert not temporary_files(tools)


def test_files_with_different_crs(tools, points, tmp_path):
    """Files with the CRS of the project and a different CRS can be combined"""
    if shutil.which("pdal") is None:
        pytest.skip("pdal command line tool not available")
    file = tmp_path / "feet.las"
    command = ["pdal", "translate", LAS_FILE, file, "reprojection"]
    options = [
        "--filters.reprojection.out_srs=EPSG:3404",
        "--writers.las.a_srs=EPSG:3404",
        "--writers.las.scale_x=0.001",
        "--writers.las.scale_y=0.001",
    ]
    subprocess.run([*command, *options], check=True, capture_output=True)
    file_list = tmp_path / "files.txt"
    file_list.write_text(f"{LAS_FILE}\n{file}\n")
    tools.r3_in_pdal(file=file_list, n="n", mean="mean")
    expected = bin_selected(np.concatenate([points, points]))
    assert_maps(tools, expected, ["n", "mean"])


def test_copc(tools, points, tmp_path):
    """Limiting reading of COPC to the region does not change the result

    This does not show that the reader skips anything.
    """
    if shutil.which("pdal") is None:
        pytest.skip("pdal command line tool not available")
    file = tmp_path / "points.copc.laz"
    try:
        subprocess.run(
            ["pdal", "translate", LAS_FILE, file], check=True, capture_output=True
        )
    except subprocess.CalledProcessError:
        pytest.skip("PDAL does not support writing COPC")
    region = {**REGION, "n": 222012, "e": 637508}
    tools.g_region(**region)
    tools.r3_in_pdal(input=file, n="n", mean="mean")
    assert_maps(tools, bin_selected(points, region=region), ["n", "mean"])


def test_error_during_reading(tools, tmp_path):
    """Error after reading starts does not leave maps or temporary files"""
    if shutil.which("pdal") is None:
        pytest.skip("pdal command line tool not available")
    file = tmp_path / "points.laz"
    subprocess.run(
        ["pdal", "translate", LAS_FILE, file], check=True, capture_output=True
    )
    file.write_bytes(file.read_bytes()[:-100])
    # The base raster needs to have many rows to be stored in a temporary file.
    tools.g_region(nsres=0.05)
    tools.r_mapcalc(expression="base = 1")
    with pytest.raises(ToolError, match=r"Reading\s+points"):
        tools.r3_in_pdal(input=file, n="n", base_raster="base")
    assert not list_maps(tools)
    assert not temporary_files(tools)


@pytest.mark.parametrize("name", ["bad name", "bad,name", "a" * 300, "n@other"])
def test_illegal_output_name(tools, name):
    """Name which cannot be used for a map is an error before reading points"""
    with pytest.raises(ToolError, match=r"illegal|not\s+in\s+the\s+current") as error:
        tools.r3_in_pdal(input=LAS_FILE, n=name)
    assert "Reading points" not in str(error.value)
    assert not list_maps(tools)


def test_repeated_output_name(tools):
    """The same name for two outputs is an error even with a mapset name"""
    mapset = tools.g_mapset(flags="p").text
    for name in ["same", f"same@{mapset}"]:
        with pytest.raises(ToolError, match=r"need\s+different"):
            tools.r3_in_pdal(input=LAS_FILE, n="same", sum=name)
        assert not list_maps(tools)


def test_output_name_with_mapset(tools, points):
    """Output name can include the current mapset"""
    mapset = tools.g_mapset(flags="p").text
    tools.r3_in_pdal(input=LAS_FILE, n=f"n@{mapset}")
    assert_maps(tools, bin_selected(points), ["n"])


@pytest.mark.parametrize("exponent", [12, 10])
def test_region_too_large(tools, exponent):
    """Region which does not fit in memory is an error with its size

    The larger region has 2^64 cells, so the number wraps to zero when computed
    with integers. The smaller one needs more than 200 TB.
    """
    res = 2**-exponent
    tools.g_region(
        n=1024, s=0, w=0, e=1024, b=0, t=1024, res=1, res3=res, tbres=4 * res
    )
    with pytest.raises(ToolError, match=r"3D\s+region\s+has\s+\d+\s+cells"):
        tools.r3_in_pdal(input=LAS_FILE, n="n")
    assert not list_maps(tools)


@pytest.mark.parametrize(
    "parameters", [{"dimension": "class"}, {"user_dimension": "Unknown"}]
)
def test_unused_dimension(tools, parameters):
    """Dimension which is not needed for the outputs gives a warning"""
    result = tools.r3_in_pdal(input=LAS_FILE, n="n", **parameters)
    assert "is ignored" in result.stderr
    # No warning for the default value and when the dimension is used
    result = tools.r3_in_pdal(input=LAS_FILE, n="n", overwrite=True)
    assert "is ignored" not in result.stderr
    result = tools.r3_in_pdal(input=LAS_FILE, sum="sum", dimension="class")
    assert "is ignored" not in result.stderr


def test_value_not_a_number(tools, tmp_path):
    """Point with a value which is not a number makes the related cells null

    The file is binary, so the value does not depend on how PDAL parses text.
    """
    file = tmp_path / "points.ply"
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "element vertex 2",
        *[f"property double {name}" for name in ["x", "y", "z", "intensity"]],
        "end_header\n",
    ]
    points = [(637501, 222015, 101, np.nan), (637501, 222015, 103, 5)]
    file.write_bytes(
        "\n".join(header).encode() + np.array(points, dtype="<f8").tobytes()
    )
    tools.r3_in_pdal(input=file, flags="o", **{name: name for name in OUTPUTS})
    assert list(read_map(tools, "n")[:2, 0, 0]) == [1, 1]
    for name in ["sum", "mean"]:
        np.testing.assert_equal(read_map(tools, name)[:2, 0, 0], [np.nan, 5])
    assert np.all(np.isnan(read_map(tools, "proportional_sum")[:, 0, 0]))
