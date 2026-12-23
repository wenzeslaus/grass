"""Tests of v.in.pdal import without filters

SPDX-FileCopyrightText: 2015 Vaclav Petras
SPDX-FileCopyrightText: GRASS Development Team
SPDX-License-Identifier: GPL-2.0-or-later
"""

import pytest

from grass.tools import Tools


def read_points(tools, name):
    """Return sorted coordinates of points in a vector map"""
    # Layer -1 includes points without a category (import with the c flag).
    text = tools.v_out_ascii(
        input=name, layer=-1, format="point", separator="comma"
    ).text
    return sorted(
        tuple(float(value) for value in line.split(",")[:3])
        for line in text.splitlines()
    )


@pytest.mark.parametrize(
    "flags", [pytest.param("", id="categories"), pytest.param("c", id="no_categories")]
)
def test_coordinates(session, las_file, points, request, flags):
    """Check coordinates of imported points and their categories

    Each point gets a category in layer 1 unless the c flag is used.
    """
    tools = Tools(session=session)
    name = f"coordinates_{request.node.callspec.id}"
    tools.v_in_pdal(input=las_file, output=name, flags=flags)
    imported = read_points(tools, name)
    expected = sorted(point[:3] for point in points)
    for actual, reference in zip(imported, expected, strict=True):
        assert actual == pytest.approx(reference, abs=1e-6)
    categories = tools.v_category(input=name, option="report", format="json")
    if flags:
        assert not categories.json
    else:
        assert categories[0]["count"] == len(expected)
