# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.flow in fields with flow lines known from their equations

Components of the fields are linear functions of the coordinates, so trilinear
interpolation between the centers of cells is exact.
"""

import io
import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import ToolError, Tools

# Cells are not cubes, and the numbers of depths, rows, and columns differ.
REGION = {"n": 100, "s": 0, "e": 110, "w": 0, "t": 60, "b": 0, "res3": 10, "tbres": 5}
UNIFORM_REGION = {"n": 60, "s": 0, "e": 80, "w": 0, "t": 50, "b": 0, "res3": 10}
RISE = 6


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in an XY project with fields for the tests (scope: module)"""
    project = tmp_path_factory.mktemp("r3_flow_analytic") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**REGION)
        for expression in (
            # Rotation around x = y = 50 by one radian per unit of time
            "rotation_x = 50.0 - y()",
            "rotation_y = x() - 50.0",
            f"rotation_z = double({RISE})",
            # Gradient is (x - 50, 50 - y, (z - 20) / 2).
            "saddle = ((x() - 50.0)^2 - (y() - 50.0)^2) / 2 + (z() - 20.0)^2 / 4",
            "x_coordinate = x()",
        ):
            tools.r3_mapcalc(expression=expression)
        yield session


@pytest.fixture
def tools(session):
    """Tools with the region of the fields"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**REGION)
    return tools


def write_seed(tools, x, y, z):
    """Write one 3D point as a vector map called seed"""
    tools.v_in_ascii(
        input=io.StringIO(f"{x}|{y}|{z}\n"), output="seed", z=3, flags="zt"
    )


def read_lines(tools, name):
    """Read vertices of the lines as a list of arrays with x, y, and z columns"""
    text = tools.v_out_ascii(input=name, format="standard", precision=12).stdout
    rows = [row.split() for row in text.split("VERTI:")[1].splitlines() if row.strip()]
    lines = []
    while rows:
        kind, count, _ = rows.pop(0)
        assert kind == "L"
        lines.append(np.array(rows[: int(count)], dtype=np.float64))
        # Skip also the row with the category.
        rows = rows[int(count) + 1 :]
    return lines


@pytest.mark.parametrize(
    ("direction", "sign", "z"), [("up", 1, 5.5), ("down", -1, 54.5)]
)
def test_helix(tools, direction, sign, z):
    """Flow line in a rotating and rising vector field is a helix"""
    write_seed(tools, 80, 50, z)
    tools.r3_flow(
        vector_field=["rotation_x", "rotation_y", "rotation_z"],
        flowline="lines",
        seed_points="seed",
        direction=direction,
    )
    (line,) = read_lines(tools, "lines")
    # Interpolation uses values outside of the region beyond the last centers.
    line = line[(line[:, 2] > 2.5) & (line[:, 2] < 57.5)]
    angle = np.unwrap(np.arctan2(line[:, 1] - 50, line[:, 0] - 50))
    assert sign * angle[-1] > 2 * np.pi
    assert np.all(sign * np.diff(angle) >= 0)
    np.testing.assert_allclose(
        np.hypot(line[:, 0] - 50, line[:, 1] - 50), 30, atol=1e-5
    )
    np.testing.assert_allclose(line[:, 2], z + RISE * angle, atol=1e-5)


@pytest.mark.parametrize(("direction", "x", "y"), [("up", 54, 92), ("down", 92, 54)])
def test_gradient(tools, direction, x, y):
    """Flow line follows the gradient of a 3D raster computed by the tool"""
    write_seed(tools, x, y, 30.5)
    tools.r3_flow(
        input="saddle", flowline="lines", seed_points="seed", direction=direction
    )
    (line,) = read_lines(tools, "lines")
    line = line[np.all((line[:, :2] > 5) & (line[:, :2] < 95), axis=1)]
    from_center = line[:, :2] - 50
    # The solution of x' = x, y' = -y, and z' = z / 2 relative to the center
    np.testing.assert_allclose(np.prod(from_center, axis=1), 4 * 42, rtol=1e-6)
    time = np.log(from_center[:, 0] / (x - 50))
    assert abs(time[-1]) > 2
    assert np.all(np.diff(time) * (1 if direction == "up" else -1) >= 0)
    np.testing.assert_allclose(line[:, 2], 20 + 10.5 * np.exp(time / 2), atol=1e-5)


def test_both_directions(tools):
    """There is one flow line in each direction from the seed

    The order of the lines is not documented, so this is the current behavior.
    """
    write_seed(tools, 80, 50, 30.5)
    tools.r3_flow(
        vector_field=["rotation_x", "rotation_y", "rotation_z"],
        flowline="lines",
        seed_points="seed",
        direction="both",
    )
    up, down = read_lines(tools, "lines")
    np.testing.assert_array_equal(up[0], [80, 50, 30.5])
    np.testing.assert_array_equal(down[0], [80, 50, 30.5])
    assert up[-1, 2] > 55
    assert down[-1, 2] < 5


@pytest.mark.parametrize("resolution", [10, 0.1])
@pytest.mark.parametrize("source", ["vector_field", "input"])
def test_velocity_at_centers(tools, source, resolution):
    """A flow line starts in each cell with the velocity of the cell

    With the resolution of 0.1, coordinates of centers of cells are rounded.
    """
    cols, rows, depths = 8, 6, 5
    tools.g_region(
        n=rows * resolution,
        s=0,
        e=cols * resolution,
        w=0,
        t=depths * resolution,
        b=0,
        res3=resolution,
    )
    if source == "input":
        tools.r3_mapcalc(
            expression="scalar = 7.0 * row()^2 + 2.0 * col()^3 - depth()^2 * row()"
        )
        tools.r3_gradient(input="scalar", output=["center_x", "center_y", "center_z"])
        inputs = {"input": "scalar"}
    else:
        # Values of neighboring cells differ in all directions.
        for name, factor in (("x", 7), ("y", 5), ("z", 11)):
            tools.r3_mapcalc(
                expression=f"center_{name} = "
                f"1.0 + ({factor} * row() + 5 * col() + 3 * depth()) % 13"
            )
        inputs = {"vector_field": ["center_x", "center_y", "center_z"]}
    tools.r3_mapcalc(expression="velocity = sqrt(center_x^2 + center_y^2 + center_z^2)")
    tools.r3_flow(
        **inputs,
        flowline="lines",
        sampled="velocity",
        flags="a",
        skip=[1, 1, 1],
        direction="up",
        # One step which is too short to change the velocity
        step=1e-6,
        limit=1,
    )
    records = tools.v_db_select(map="lines", format="json")["records"]
    assert len(records) == cols * rows * depths
    np.testing.assert_allclose(
        [record["velocity"] for record in records],
        [record["sampled"] for record in records],
        rtol=1e-4,
    )


def cell_centers(points):
    """Get centers of the cells which contain the points"""
    size = np.array([10, 10, 5])
    return (np.floor(points / size) + 0.5) * size


@pytest.mark.parametrize("source", ["vector_field", "input"])
def test_attributes(tools, source):
    """Each segment has the velocity and the values of cells at its start"""
    write_seed(tools, 54, 92, 30.5)
    inputs = (
        {"input": "saddle"}
        if source == "input"
        else {"vector_field": ["rotation_x", "rotation_y", "rotation_z"]}
    )
    tools.r3_flow(
        **inputs,
        flowline="lines",
        seed_points="seed",
        direction="up",
        sampled="x_coordinate",
        flags="a",
        limit=10,
    )
    segments = np.array(read_lines(tools, "lines"))
    records = tools.v_db_select(map="lines", format="json")["records"]
    assert [record["cat"] for record in records] == list(range(1, len(segments) + 1))
    np.testing.assert_array_equal(segments[0, 0], [54, 92, 30.5])
    np.testing.assert_array_equal(segments[1:, 0], segments[:-1, 1])
    starts = cell_centers(segments[:, 0])
    np.testing.assert_allclose([r["sampled"] for r in records], starts[:, 0], rtol=1e-6)
    # The time is known from the rise in the helix and from x in the saddle.
    path = segments[:, 1] - segments[:, 0]
    if source == "input":
        time = np.log((segments[:, 1, 0] - 50) / (segments[:, 0, 0] - 50))
    else:
        time = path[:, 2] / RISE
    np.testing.assert_allclose(
        [record["velocity"] for record in records],
        np.linalg.norm(path, axis=1) / time,
        rtol=1e-5,
    )
    if source == "input":
        x, y = starts[:, 0] - 50, starts[:, 1] - 50
        np.testing.assert_allclose(
            [record["input"] for record in records],
            (x**2 - y**2) / 2 + (starts[:, 2] - 20) ** 2 / 4,
            rtol=1e-6,
        )


# Directions of flow as axes of the array (depth, row, column)
DIRECTIONS = {
    "east": (2, 1),
    "west": (2, -1),
    "south": (1, 1),
    "north": (1, -1),
    "top": (0, 1),
    "bottom": (0, -1),
}


def compute_accumulation(tools, session, vector, step, direction="up", **options):
    """Compute accumulation of flow in a field with the same vector in all cells"""
    tools.g_region(**UNIFORM_REGION)
    names = [f"uniform_{name}" for name in "xyz"]
    for name, value in zip(names, vector, strict=True):
        tools.r3_mapcalc(expression=f"{name} = double({value})")
    tools.r3_flow(
        vector_field=names,
        flowaccumulation="accumulation",
        direction=direction,
        step=step,
        **options,
    )
    return np.array(garray.array3d("accumulation", null="nan", env=session.env))


def accumulation_along_axis(tools, session, direction, step):
    """Compute accumulation with flow in one direction and the expected values

    There is a flow line from each cell, so the accumulation increases by one
    from each cell to the next one.
    """
    axis, sign = DIRECTIONS[direction]
    # Rows are numbered from the north, so the y component is negative to the south.
    vector = [0, 0, 0]
    vector[2 - axis] = -sign if axis == 1 else sign
    actual = compute_accumulation(tools, session, vector, step)
    counts = np.indices(actual.shape)[axis] + 1
    return actual, counts if sign > 0 else np.flip(counts, axis)


# Steps grow up to five times in uniform fields, so the longest ones are 0.4, 2, and 17
# cells along an axis.
STEPS = [0.05, 0.25, 2]


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_uniform_accumulation(tools, session, direction, step):
    """Accumulation is the number of cells upstream including the cell itself"""
    actual, expected = accumulation_along_axis(tools, session, direction, step)
    np.testing.assert_array_equal(actual, expected)


def crossed_cells(start, direction, shape):
    """Get indices of cells on a straight line from the start to the edge

    The start and the direction are in cells in the order of axes of the array.
    """
    crossings = [0.0]
    for position, component, size in zip(start, direction, shape, strict=True):
        boundaries = np.arange(size + 1)
        times = (boundaries - position) / component
        crossings.extend(times[times > 0])
    crossings = np.sort(crossings)
    # The middle between two crossings is always inside of one cell.
    for time in (crossings[:-1] + crossings[1:]) / 2:
        cell = np.floor(start + time * direction).astype(int)
        if np.any(cell < 0) or np.any(cell >= shape):
            return
        yield tuple(cell)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize(("direction", "sign"), [("up", 1), ("down", -1)])
def test_oblique_accumulation(tools, session, direction, sign, step):
    """Accumulation is the number of straight lines which cross each cell"""
    actual = compute_accumulation(tools, session, [1, 0.7, 0.45], step, direction)
    expected = np.zeros(actual.shape)
    for index in np.ndindex(actual.shape):
        start = np.array(index) + 0.5
        # Rows are numbered from the north.
        vector = sign * np.array([0.45, -0.7, 1])
        for cell in crossed_cells(start, vector, actual.shape):
            expected[cell] += 1
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("vector", [(1, 1, 0), (1, 1, 1), (-1, 1, -1)])
def test_diagonal_accumulation(tools, session, vector, step):
    """Cells which a line only touches in a corner or an edge are not counted"""
    actual = compute_accumulation(tools, session, vector, step=step)
    depth, row, col = np.indices(actual.shape)
    # Number of cells upstream to the edge of the region in each axis
    upstream = [
        {1: index, -1: size - 1 - index}[component]
        for component, index, size in (
            (vector[0], col, actual.shape[2]),
            (vector[1], actual.shape[1] - 1 - row, actual.shape[1]),
            (vector[2], depth, actual.shape[0]),
        )
        if component
    ]
    np.testing.assert_array_equal(actual, np.min(upstream, axis=0) + 1)


@pytest.mark.parametrize("step", STEPS)
def test_accumulation_in_both_directions(tools, session, step):
    """The cell with the start is counted once for flow in both directions"""
    actual = compute_accumulation(tools, session, [1, 0, 0], step, direction="both")
    # Each flow line crosses the whole row.
    np.testing.assert_array_equal(actual, actual.shape[2])


def test_accumulation_with_limit(tools, session):
    """Flow lines which end because of the limit are not counted after their end"""
    actual = compute_accumulation(tools, session, [1, 0, 0], step=0.25, limit=1)
    # The first step grows to five times the given one, which is 2.2 cells here, so
    # it ends two cells from the start.
    cols = np.indices(actual.shape)[2]
    np.testing.assert_array_equal(actual, np.minimum(cols + 1, 3))


def test_accumulation_without_flow(tools, session):
    """Flow lines end where there is no flow and do not start there"""
    tools.g_region(**UNIFORM_REGION)
    tools.r3_mapcalc(expression="part_x = if(col() <= 5, 1.0, 0.0)")
    tools.r3_mapcalc(expression="part_zero = 0.0")
    tools.r3_flow(
        vector_field=["part_x", "part_zero", "part_zero"],
        flowaccumulation="accumulation",
        direction="up",
    )
    actual = np.array(garray.array3d("accumulation", null="nan", env=session.env))
    # Velocity decreases to zero at the center of the sixth column.
    expected = np.broadcast_to([1, 2, 3, 4, 5, 5, 0, 0], actual.shape)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("step", [0.25, 1])
@pytest.mark.parametrize("sink", [41, 49])
def test_accumulation_at_sink(tools, session, sink, step):
    """Flow lines end in a place without flow and are not counted behind it"""
    tools.g_region(**UNIFORM_REGION)
    tools.r3_mapcalc(expression=f"sink_x = {sink} - x()")
    tools.r3_mapcalc(expression="sink_zero = 0.0")
    tools.r3_flow(
        vector_field=["sink_x", "sink_zero", "sink_zero"],
        flowaccumulation="accumulation",
        direction="up",
        step=step,
    )
    actual = np.array(garray.array3d("accumulation", null="nan", env=session.env))
    # The sink is in the fifth column, close to the previous or the next one.
    expected = np.broadcast_to([1, 2, 3, 4, 8, 3, 2, 1], actual.shape)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("step", ["0", "-0.25", "nan", "inf"])
def test_step_not_positive(tools, step):
    """Only a positive and finite step is accepted"""
    with pytest.raises(ToolError, match="Integration step must be a positive number"):
        tools.r3_flow(
            vector_field=["rotation_x", "rotation_y", "rotation_z"],
            flowaccumulation="accumulation",
            step=step,
        )


@pytest.mark.parametrize("direction", ["up", "both"])
def test_accumulation_of_closed_lines(tools, session, direction):
    """A flow line which returns to a cell is counted there once"""
    # Flow lines never end, so the region is small and the limit is low.
    tools.g_region(**REGION | {"t": 10})
    tools.r3_mapcalc(expression="no_rise = 0.0")
    tools.r3_flow(
        vector_field=["rotation_x", "rotation_y", "no_rise"],
        flowaccumulation="accumulation",
        direction=direction,
        limit=300,
    )
    actual = np.array(garray.array3d("accumulation", null="nan", env=session.env))
    # Flow lines are circles around x = y = 50. A circle crosses a cell when its radius
    # is between the distances of the closest and the farthest point of the cell.
    north, x = np.meshgrid(
        np.arange(10) * 10 + 5, np.arange(11) * 10 + 5, indexing="ij"
    )
    x_distance = np.abs(x - 50)
    y_distance = np.abs(100 - north - 50)
    radii = np.hypot(x_distance, y_distance)
    # There is a boundary of cells at the center, so no cell contains it.
    closest = np.hypot(x_distance - 5, y_distance - 5)
    farthest = np.hypot(x_distance + 5, y_distance + 5)
    expected = np.sum(
        (closest[..., None] < radii.ravel()) & (radii.ravel() < farthest[..., None]), -1
    )
    # Larger circles are not complete, because they leave the region.
    complete = np.s_[2:-2, 2:8]
    np.testing.assert_array_equal(
        actual[:, *complete],
        np.broadcast_to(expected[complete], (*actual.shape[:1], 6, 6)),
    )


def test_lines_with_accumulation(tools):
    """Flow lines are the same with and without flow accumulation"""
    lines = []
    for outputs in ({}, {"flowaccumulation": "accumulation"}):
        tools.r3_flow(
            vector_field=["rotation_x", "rotation_y", "rotation_z"],
            flowline="lines",
            skip=[3, 3, 3],
            **outputs,
        )
        lines.append(np.vstack(read_lines(tools, "lines")))
    np.testing.assert_array_equal(*lines)


def test_skip(tools):
    """Flow lines start in centers of cells with the given spacing"""
    tools.g_region(**UNIFORM_REGION)
    for name, value in (("x", 1.0), ("y", 0.0), ("z", 0.0)):
        tools.r3_mapcalc(expression=f"uniform_{name} = {value}")
    tools.r3_flow(
        vector_field=["uniform_x", "uniform_y", "uniform_z"],
        flowline="lines",
        skip=[3, 2, 2],
        direction="up",
        # A line is written only when its first step is inside of the region.
        step=0.05,
    )
    starts = np.array([line[0] for line in read_lines(tools, "lines")])
    assert len(np.unique(starts, axis=0)) == 27
    np.testing.assert_array_equal(np.unique(starts[:, 0]), [5, 35, 65])
    np.testing.assert_array_equal(np.diff(np.unique(starts[:, 1])), [20, 20])
    np.testing.assert_array_equal(np.unique(starts[:, 2]), [5, 25, 45])


@pytest.mark.parametrize("limit", [1, 10])
@pytest.mark.parametrize("direction", ["up", "down"])
def test_vertices(tools, direction, limit):
    """Flow line written as one line has the same vertices as its segments"""
    write_seed(tools, 80, 50, 30.5)
    lines = {}
    for name, flags in (("line", ""), ("segments", "a")):
        tools.r3_flow(
            vector_field=["rotation_x", "rotation_y", "rotation_z"],
            flowline=name,
            seed_points="seed",
            direction=direction,
            limit=limit,
            flags=flags,
        )
        lines[name] = read_lines(tools, name)
    segments = np.array(lines["segments"])
    assert len(segments) == limit
    np.testing.assert_array_equal(
        lines["line"][0], np.vstack([segments[0, :1], segments[:, 1]])
    )
