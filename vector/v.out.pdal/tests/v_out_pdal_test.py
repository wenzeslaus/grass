# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of v.out.pdal"""

import io

import pytest

import grass.script as gs
from grass.tools import Tools, ToolError

XYZ = [
    (634000.123, 4220000.45, 10.5),
    (634010.5, 4220010, 20.25),
    (634020, 4220020, 30),
]
RETURNS = [(1, 1), (2, 3), (3, 3)]
CLASSES = [2, 5, 200]
COLORS = [(10, 20, 30), (1, 2, 3), (255, 0, 128)]

# Largest rounding error with the default scale of 0.01, and a tolerance for
# coordinates which are stored exactly. The default tolerance of approx is
# relative, so it is several meters for the northing.
HALF_DEFAULT_SCALE = 0.005
EXACT = 1e-4

ALL_COLUMNS = {
    "layer": 1,
    "return_column": "return_n",
    "n_returns_column": "n_returns",
    "class_column": "class",
    "rgb_column": "rgb",
}


def values(points, *dimensions):
    """Get values of one or more dimensions for each point"""
    if len(dimensions) == 1:
        return [point[dimensions[0]] for point in points]
    return [tuple(point[name] for name in dimensions) for point in points]


@pytest.mark.parametrize("extension", ["las", "laz", "LAZ", "copc.laz"], indirect=True)
def test_coordinates(session, read_points, tmp_path, extension):
    """Coordinates are stored with two decimal places in all formats"""
    output = tmp_path / f"points.{extension}"
    Tools(session=session).v_out_pdal(input="points", output=output)
    points = read_points(output)
    assert values(points, "X", "Y", "Z") == [
        pytest.approx(xyz, abs=HALF_DEFAULT_SCALE) for xyz in XYZ
    ]
    # Two decimal places are stored, but not the third one.
    assert points[0]["X"] == pytest.approx(634000.12, abs=EXACT)
    # Without attributes, all points are unclassified single returns.
    assert values(points, "ReturnNumber", "NumberOfReturns") == [(1, 1)] * 3
    assert values(points, "Classification") == [0] * 3
    assert "Red" not in points[0]


@pytest.mark.parametrize(
    ("extension", "compressed", "copc"),
    [("las", False, False), ("laz", True, False), ("copc.laz", True, True)],
    indirect=["extension"],
)
def test_header(session, read_metadata, tmp_path, extension, compressed, copc):
    """File has the format given by the extension and the CRS of the project"""
    output = tmp_path / f"points.{extension}"
    Tools(session=session).v_out_pdal(input="points", output=output)
    metadata = read_metadata(output)
    assert metadata["count"] == 3
    assert metadata["compressed"] is compressed
    assert metadata["copc"] is copc
    assert metadata["minor_version"] == 4
    assert metadata["dataformat_id"] == 6
    assert 'AUTHORITY["EPSG","3358"]' in metadata["srs"]["compoundwkt"]


def test_xy_project(tmp_path, session, read_metadata):
    """Export from a project without CRS creates a file without CRS"""
    project = tmp_path / "xy"
    gs.create_project(project)
    output = tmp_path / "points.las"
    with gs.setup.init(project, env=session.env.copy()) as xy_session:
        tools = Tools(session=xy_session)
        tools.v_in_ascii(input=io.StringIO("1|2|3\n"), output="points", z=3, flags="z")
        tools.v_out_pdal(input="points", output=output)
    metadata = read_metadata(output)
    assert metadata["count"] == 1
    assert not metadata["srs"]["wkt"]


def test_scale(session, read_points, tmp_path):
    """Finer scale preserves more decimal places

    The northing divided by the scale does not fit into a 32-bit integer, so
    this also tests that an offset is used.
    """
    output = tmp_path / "points.las"
    Tools(session=session).v_out_pdal(
        input="points", output=output, las_xyscale=0.001, las_zscale=1
    )
    points = read_points(output)
    assert values(points, "X") == pytest.approx(
        [634000.123, 634010.5, 634020], abs=EXACT
    )
    assert values(points, "Z")[2] == 30
    assert all(z == int(z) for z in values(points, "Z"))


@pytest.mark.parametrize("extension", ["las", "copc.laz"], indirect=True)
@pytest.mark.parametrize(
    "color_columns",
    [
        {"rgb_column": "rgb"},
        {"red_column": "red", "green_column": "green", "blue_column": "blue"},
    ],
)
def test_columns(session, read_points, tmp_path, extension, color_columns):
    """Values from attribute columns are stored in the file"""
    output = tmp_path / f"points.{extension}"
    Tools(session=session).v_out_pdal(
        input="points",
        output=output,
        layer=1,
        return_column="return_n",
        n_returns_column="n_returns",
        class_column="class",
        **color_columns,
    )
    points = read_points(output)
    assert values(points, "ReturnNumber", "NumberOfReturns") == RETURNS
    assert values(points, "Classification") == CLASSES
    assert values(points, "Red", "Green", "Blue") == COLORS


def test_layers_round_trip(session, read_points, tmp_path):
    """Import and another export using layers preserves the points"""
    tools = Tools(session=session)
    first = tmp_path / "first.las"
    second = tmp_path / "second.las"
    layers = {"return_layer": 2, "class_layer": 3, "rgb_layer": 4}
    tools.v_out_pdal(input="points", output=first, **ALL_COLUMNS)
    tools.v_in_pdal(input=first, output="imported", id_layer=1, **layers)
    tools.v_out_pdal(input="imported", output=second, **layers)
    points = read_points(second)
    assert values(points, "X", "Y", "Z") == [
        pytest.approx(xyz, abs=HALF_DEFAULT_SCALE) for xyz in XYZ
    ]
    assert points == read_points(first)


def test_round_trip_coordinates_and_categories(session, tmp_path):
    """Import with v.in.pdal gives the original values (without the pdal tool)"""
    tools = Tools(session=session)
    output = tmp_path / "points.laz"
    tools.v_out_pdal(input="points", output=output, **ALL_COLUMNS)
    tools.v_in_pdal(
        input=output,
        output="imported_again",
        flags="c",
        return_layer=1,
        class_layer=2,
        rgb_layer=3,
    )
    expected = {
        1: [1, 2, 3],
        2: CLASSES,
        3: [(r << 16) + (g << 8) + b + 1 for r, g, b in COLORS],
    }
    for layer, categories in expected.items():
        text = tools.v_out_ascii(
            input="imported_again", layer=layer, separator="comma", precision=3
        ).text
        rows = [tuple(map(float, line.split(","))) for line in text.splitlines()]
        assert [row[:3] for row in rows] == [
            pytest.approx(xyz, abs=HALF_DEFAULT_SCALE) for xyz in XYZ
        ]
        assert [row[3] for row in rows] == categories


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ({"cats": "1,3"}, [0, 2]),
        ({"where": "class = 5"}, [1]),
        ({"where": "class = 5", "class_column": "class"}, [1]),
    ],
)
def test_selection(session, read_points, tmp_path, selection, expected):
    """Only points selected by categories or attributes are exported"""
    output = tmp_path / "points.las"
    Tools(session=session).v_out_pdal(
        input="points", output=output, layer=1, **selection
    )
    points = read_points(output)
    assert values(points, "X") == pytest.approx(
        [XYZ[i][0] for i in expected], abs=HALF_DEFAULT_SCALE
    )


def test_points_without_category(session, read_points, tmp_path):
    """Points without a category in the given layer are not exported"""
    tools = Tools(session=session)
    tools.v_out_pdal(input="points_with_layers", output=tmp_path / "all.las")
    assert values(read_points(tmp_path / "all.las"), "X") == [1, 4]
    tools.v_out_pdal(input="points_with_layers", output=tmp_path / "one.las", layer=2)
    assert values(read_points(tmp_path / "one.las"), "X") == [1]


def test_region(session, read_points, tmp_path):
    """Region limits the export only with the -r flag"""
    tools = Tools(session=session)
    tools.g_region(n=4220015, s=4220005, w=634000, e=634100, res=1)
    tools.v_out_pdal(input="points", output=tmp_path / "all.las")
    assert len(read_points(tmp_path / "all.las")) == 3
    tools.v_out_pdal(input="points", output=tmp_path / "region.las", flags="r")
    points = read_points(tmp_path / "region.las")
    assert values(points, "X") == [634010.5]


def test_empty_selection(session, read_metadata, tmp_path):
    """Empty selection creates a file without points"""
    tools = Tools(session=session)
    tools.g_region(n=10, s=0, w=0, e=10, res=1)
    tools.v_out_pdal(input="points", output=tmp_path / "empty.las", flags="r")
    assert read_metadata(tmp_path / "empty.las")["count"] == 0


@pytest.mark.usefixtures("copc_support")
def test_empty_selection_copc(session, tmp_path):
    """Empty selection is an error for COPC"""
    tools = Tools(session=session)
    tools.g_region(n=10, s=0, w=0, e=10, res=1)
    with pytest.raises(ToolError, match="empty"):
        tools.v_out_pdal(input="points", output=tmp_path / "empty.copc.laz", flags="r")
    assert not (tmp_path / "empty.copc.laz").exists()


def test_color_table(session, read_points, tmp_path):
    """Color table is used for the layer unless disabled by the -w flag"""
    tools = Tools(session=session)
    tools.g_copy(vector=("points", "colored"))
    tools.v_colors(map="colored", use="cat", rules=io.StringIO("1 red\n2 green\n"))
    tools.v_out_pdal(input="colored", output=tmp_path / "colors.las", layer=1)
    points = read_points(tmp_path / "colors.las")
    # The last category is not in the color table.
    assert values(points, "Red", "Green", "Blue") == [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 0),
    ]
    tools.v_out_pdal(
        input="colored", output=tmp_path / "no_colors.las", layer=1, flags="w"
    )
    assert "Red" not in read_points(tmp_path / "no_colors.las")[0]


def test_more_points_than_buffer(session, read_metadata, tmp_path):
    """All points are exported when they do not fit into one PDAL buffer"""
    tools = Tools(session=session)
    tools.g_region(n=100, s=0, w=0, e=100, res=1)
    tools.v_random(output="random", npoints=25000, flags="zb", zmin=0, zmax=10, seed=1)
    tools.v_out_pdal(input="random", output=tmp_path / "random.laz")
    assert read_metadata(tmp_path / "random.laz")["count"] == 25000


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"input": "points_2d"}, "not 3D"),
        ({"output": "Points.XYZ"}, r"output format of\s+<\S*/Points\.XYZ>"),
        ({"output": "missing_directory/points.las"}, "Unable to create file"),
        ({"las_xyscale": 0}, "las_xyscale"),
        ({"cats": "1"}, "specific layer"),
        ({"layer": 1, "class_column": "missing"}, "missing"),
        ({"layer": 1, "class_column": "rgb"}, "not numeric"),
        ({"layer": 1, "rgb_column": "class"}, "not a text column"),
        ({"layer": 1, "class_column": "y"}, "out of range"),
        ({"layer": "missing"}, "<layer>"),
        ({"layer": 0}, "<layer>"),
        ({"return_layer": "missing"}, "<return_layer>"),
        ({"class_layer": 0}, "<class_layer>"),
        ({"rgb_layer": "missing"}, "<rgb_layer>"),
        ({"class_layer": 5}, "no category in layer 5"),
        (
            {"input": "points_with_layers", "class_layer": 2},
            "Category 300 in layer 2 is out of range",
        ),
        (
            {"input": "points_with_layers", "return_layer": 2},
            "Category 300 in layer 2 is not a return category",
        ),
        (
            {"layer": 1, "class_layer": 1, "class_column": "class"},
            "mutually exclusive",
        ),
        ({"layer": 1, "return_column": "return_n"}, "n_returns_column"),
    ],
)
def test_invalid_input(session, tmp_path, parameters, message):
    """Wrong input or parameters end with an error naming the problem"""
    parameters = {"input": "points", "output": "points.las", **parameters}
    parameters["output"] = tmp_path / parameters["output"]
    with pytest.raises(ToolError, match=message):
        Tools(session=session).v_out_pdal(**parameters)
    assert not parameters["output"].exists()


@pytest.mark.parametrize("extension", ["las", "copc.laz"], indirect=True)
def test_too_far_from_offset(session, tmp_path, extension):
    """Coordinates which do not fit are an error and the output is removed"""
    tools = Tools(session=session, overwrite=True)
    tools.v_in_ascii(
        input=io.StringIO("0|0|0\n3000000|0|0\n"), output="far", z=3, flags="z"
    )
    output = tmp_path / f"far.{extension}"
    with pytest.raises(ToolError, match="too far"):
        tools.v_out_pdal(input="far", output=output, las_xyscale=0.001)
    assert not output.exists()
    tools.v_out_pdal(input="far", output=output, las_xyscale=0.01)
    assert output.exists()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("class", "300", "Value 300 .* out of range 0-255"),
        ("class", "NULL", "NULL value"),
        ("return_n", "0", "Value 0 .* out of range 1-15"),
        ("n_returns", "16", "Value 16 .* out of range 1-15"),
        ("return_n", "4", "greater than"),
    ],
)
def test_invalid_attribute(session, tmp_path, column, value, message):
    """Values which are not valid are reported instead of changed"""
    tools = Tools(session=session, overwrite=True)
    tools.g_copy(vector=("points", "invalid"))
    tools.db_execute(sql=f"UPDATE invalid SET {column} = {value} WHERE cat = 2")
    with pytest.raises(ToolError, match=message):
        tools.v_out_pdal(
            input="invalid", output=tmp_path / "invalid.las", **ALL_COLUMNS
        )
    assert not (tmp_path / "invalid.las").exists()
