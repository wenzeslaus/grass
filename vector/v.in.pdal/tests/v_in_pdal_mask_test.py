"""Tests of v.in.pdal vector mask

SPDX-FileCopyrightText: 2026 Vaclav Petras
SPDX-FileCopyrightText: GRASS Development Team
SPDX-License-Identifier: GPL-2.0-or-later
"""

from io import StringIO

import pytest

from grass.tools import ToolError, Tools

# Boxes as west, south, east, north. Their boundaries are away from the points.
LEFT = (16, 13, 19.5, 19)
RIGHT = (20, 13, 24.5, 20)
HOLE = (21.5, 15, 23, 18)
BOTTOM = (21, 10.5, 22, 11.5)


def boundary(box):
    """Return a rectangular boundary in the standard format of v.in.ascii"""
    west, south, east, north = box
    corners = [(west, south), (west, north), (east, north), (east, south)]
    return "B 5\n" + "".join(f"{x} {y}\n" for x, y in [*corners, corners[0]])


def centroid(x, y, layer=1, category=1):
    """Return a centroid in the standard format of v.in.ascii"""
    return f"C 1 1\n{x} {y}\n{layer} {category}\n"


def create_map(tools, name, *features):
    """Create a vector map with topology from features in the standard format"""
    tools.v_in_ascii(
        input=StringIO("".join(features)), output=name, format="standard", flags="n"
    )


def select(points, boxes, hole=None):
    """Return points which are in any of the boxes, but not in the hole"""

    def is_in(point, box):
        west, south, east, north = box
        return west < point[0] < east and south < point[1] < north

    return [
        point
        for point in points
        if any(is_in(point, box) for box in boxes) and not (hole and is_in(point, hole))
    ]


def assert_imported(tools, name, expected, tolerance=1e-6):
    """Check that a vector map has exactly the expected points"""
    text = tools.v_out_ascii(input=name, format="point", separator="comma").text
    imported = sorted(
        tuple(float(value) for value in line.split(",")[:3])
        for line in text.splitlines()
    )
    for actual, reference in zip(
        imported, sorted(point[:3] for point in expected), strict=True
    ):
        assert actual == pytest.approx(reference, abs=tolerance)


@pytest.fixture(scope="module")
def tools(session):
    """Tools in a session with mask maps"""
    tools = Tools(session=session)
    create_map(tools, "mask_one", boundary(LEFT), centroid(17, 17))
    create_map(
        tools,
        "mask_several",
        boundary(LEFT),
        centroid(17, 17),
        boundary(RIGHT),
        centroid(21, 14, category=2),
    )
    create_map(tools, "mask_hole", boundary(RIGHT), centroid(21, 14), boundary(HOLE))
    create_map(
        tools,
        "mask_filled_hole",
        boundary(RIGHT),
        centroid(21, 14),
        boundary(HOLE),
        centroid(22, 16, category=2),
    )
    create_map(
        tools,
        "mask_layers",
        boundary(LEFT),
        centroid(17, 17),
        boundary(BOTTOM),
        centroid(21.5, 11.3, layer=2),
    )
    create_map(tools, "mask_no_areas", boundary(LEFT))
    return tools


@pytest.mark.parametrize(
    ("mask", "boxes", "hole", "count"),
    [
        ("mask_one", [LEFT], None, 5),
        ("mask_several", [LEFT, RIGHT], None, 13),
        ("mask_hole", [RIGHT], HOLE, 7),
        ("mask_filled_hole", [RIGHT], None, 8),
    ],
)
def test_mask(tools, las_file, points, mask, boxes, hole, count):
    """Check that points in the areas are imported and other points with -u"""
    inside = select(points, boxes, hole)
    assert len(inside) == count
    outside = [point for point in points if point not in inside]

    tools.v_in_pdal(input=las_file, output=f"{mask}_in", mask=mask)
    assert_imported(tools, f"{mask}_in", inside)
    tools.v_in_pdal(input=las_file, output=f"{mask}_out", mask=mask, flags="u")
    assert_imported(tools, f"{mask}_out", outside)


@pytest.mark.parametrize(
    ("layer", "boxes", "count"),
    [(None, [LEFT, BOTTOM], 7), (1, [LEFT], 5), (2, [BOTTOM], 2)],
)
def test_mask_layer(tools, las_file, points, layer, boxes, count):
    """Check that areas are selected by layer and all are used by default"""
    expected = select(points, boxes)
    assert len(expected) == count
    name = f"layer_{layer}"
    tools.v_in_pdal(input=las_file, output=name, mask="mask_layers", mask_layer=layer)
    assert_imported(tools, name, expected)


@pytest.mark.parametrize(("flags", "count"), [("", 1), ("u", 3)])
def test_mask_and_other_filters(tools, las_file, points, flags, count):
    """Check that mask combines with other filters and -u inverts only the mask"""
    spatial = (17.2, 10, 24.5, 19)
    in_mask = select(points, [LEFT])
    expected = [
        point
        for point in select(points, [spatial])
        if point[3] == 1
        and point[5] in {3, 4, 5}
        and (point in in_mask) == (flags != "u")
    ]
    assert len(expected) == count
    name = f"filters_{flags}"
    tools.v_in_pdal(
        input=las_file,
        output=name,
        mask="mask_one",
        spatial=spatial,
        return_filter="first",
        class_filter=[3, 4, 5],
        flags=flags,
    )
    assert_imported(tools, name, expected)


def test_point_on_outer_boundary(tools, las_file, points):
    """Check that a point on the outer boundary of an area is in the mask"""
    create_map(tools, "mask_edge", boundary((17.47, 13, 19.5, 19)), centroid(19, 17))
    expected = [point for point in select(points, [LEFT]) if point[0] >= 17.47]
    assert len(expected) == 3
    tools.v_in_pdal(input=las_file, output="outer_boundary", mask="mask_edge")
    assert_imported(tools, "outer_boundary", expected)


def test_point_on_shared_boundary(tools, las_file, points):
    """Check that a point on a boundary between two areas is in the mask"""
    create_map(
        tools,
        "mask_adjacent",
        "B 2\n18.41 13\n18.41 19\n",
        "B 4\n18.41 19\n16 19\n16 13\n18.41 13\n",
        "B 4\n18.41 19\n19.5 19\n19.5 13\n18.41 13\n",
        centroid(17, 17),
        centroid(19, 17, category=2),
    )
    assert tools.v_info(map="mask_adjacent", flags="t", format="json")["areas"] == 2
    expected = select(points, [LEFT])
    # The coordinate survives scaling in the LAS file exactly, unlike, e.g., 18.90.
    assert (18.41, 14.52) in [point[:2] for point in expected]
    tools.v_in_pdal(input=las_file, output="shared_boundary", mask="mask_adjacent")
    assert_imported(tools, "shared_boundary", expected)


def test_point_on_hole_boundary(tools, las_file, points):
    """Check that a point on the boundary of a hole is not in the mask"""
    create_map(
        tools,
        "mask_hole_edge",
        boundary(RIGHT),
        centroid(21, 14),
        boundary((21.27, 15, 23, 18)),
    )
    expected = [
        point for point in select(points, [RIGHT], HOLE) if point[:2] != (21.27, 15.73)
    ]
    assert len(expected) == 6
    tools.v_in_pdal(input=las_file, output="hole_boundary", mask="mask_hole_edge")
    assert_imported(tools, "hole_boundary", expected)


def test_mask_with_reprojection(tools, las_file, points):
    """Check that the mask is applied to the reprojected coordinates

    The CRS given for the input is the CRS of the project in US survey feet
    instead of meters, so reprojection only scales the coordinates. The false
    eastings in the two definitions are rounded and differ by 0.8 mm.
    """
    scale = 1200 / 3937
    west, south, east, north = (value * scale for value in LEFT)
    create_map(
        tools,
        "mask_scaled",
        boundary((west, south, east, north)),
        centroid((west + east) / 2, (south + north) / 2),
    )
    expected = [(x * scale, y * scale, z) for x, y, z, *_ in select(points, [LEFT])]
    tools.v_in_pdal(
        input=las_file,
        output="reprojected_mask",
        input_srs="EPSG:3404",
        mask="mask_scaled",
    )
    assert_imported(tools, "reprojected_mask", expected, tolerance=0.001)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        pytest.param({"mask": "missing"}, "missing.*not found", id="missing_map"),
        pytest.param({"mask": "mask_no_areas"}, "no areas with", id="no_areas"),
        pytest.param(
            {"mask": "mask_one", "mask_layer": "2"}, "no areas with", id="layer"
        ),
        pytest.param({"flags": "u"}, "requires", id="invert_without_mask"),
    ],
)
def test_error(tools, las_file, request, parameters, message):
    """Check that a mask which cannot be used is an error without any output"""
    name = f"error_{request.node.callspec.id}"
    with pytest.raises(ToolError, match=message):
        tools.v_in_pdal(input=las_file, output=name, **parameters)
    assert not tools.g_findfile(element="vector", file=name, errors="ignore").keyval[
        "file"
    ]


def test_mask_as_output(tools, las_file):
    """Check that the mask is not overwritten by the output"""
    create_map(tools, "mask_output", boundary(LEFT), centroid(17, 17))
    with pytest.raises(ToolError, match="used as input"):
        tools.v_in_pdal(
            input=las_file, output="mask_output", mask="mask_output", overwrite=True
        )
    assert tools.v_info(map="mask_output", flags="t", format="json")["areas"] == 1
