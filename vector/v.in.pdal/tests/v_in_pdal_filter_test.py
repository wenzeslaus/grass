"""Tests of v.in.pdal filter and selection options

SPDX-FileCopyrightText: 2015 Vaclav Petras
SPDX-FileCopyrightText: GRASS Development Team
SPDX-License-Identifier: GPL-2.0-or-later
"""

import pytest

from grass.tools import Tools


def count_points(tools, name):
    """Return the number of points in a vector map"""
    return tools.v_info(map=name, flags="t", format="json")["points"]


def test_no_filter(session, las_file, points):
    """Check that the input data is as the other tests expect"""
    tools = Tools(session=session)
    tools.v_in_pdal(input=las_file, output="no_filter")
    assert count_points(tools, "no_filter") == len(points)


@pytest.mark.parametrize(
    ("return_filter", "expected"), [("first", 9), ("mid", 5), ("last", 5)]
)
def test_return_filter(session, las_file, return_filter, expected):
    """Check the number of points for each return filter"""
    tools = Tools(session=session)
    name = f"return_{return_filter}"
    tools.v_in_pdal(input=las_file, output=name, return_filter=return_filter)
    assert count_points(tools, name) == expected


@pytest.mark.parametrize(("class_filter", "expected"), [(2, 2), (3, 5), (4, 4), (5, 8)])
def test_class_filter(session, las_file, class_filter, expected):
    """Check the number of points for each class"""
    tools = Tools(session=session)
    name = f"class_{class_filter}"
    tools.v_in_pdal(input=las_file, output=name, class_filter=class_filter)
    assert count_points(tools, name) == expected


@pytest.mark.parametrize(
    ("return_filter", "class_filter", "expected"), [("first", 2, 2), ("last", 5, 3)]
)
def test_return_and_class_filter(
    session, las_file, return_filter, class_filter, expected
):
    """Check that return and class filters combine"""
    tools = Tools(session=session)
    name = f"return_{return_filter}_class_{class_filter}"
    tools.v_in_pdal(
        input=las_file,
        output=name,
        return_filter=return_filter,
        class_filter=class_filter,
    )
    assert count_points(tools, name) == expected


@pytest.mark.parametrize(
    ("zrange", "expected"),
    [
        pytest.param((130.1, 139.9), 3, id="narrow"),
        # One point has z right under and another right above the minimum.
        pytest.param((140.5, 900), 8, id="non_integer_minimum"),
    ],
)
def test_zrange(session, las_file, request, zrange, expected):
    """Check the number of points in a range of z, also with a non-integer limit"""
    tools = Tools(session=session)
    name = f"zrange_{request.node.callspec.id}"
    tools.v_in_pdal(input=las_file, output=name, zrange=zrange)
    assert count_points(tools, name) == expected


def test_zrange_and_class_filter(session, las_file):
    """Check that zrange and class filter combine"""
    tools = Tools(session=session)
    tools.v_in_pdal(
        input=las_file, output="zrange_class", zrange=(141, 900), class_filter=5
    )
    assert count_points(tools, "zrange_class") == 4


def test_zrange_and_return_filter(session, las_file):
    """Check that zrange and return filter combine"""
    tools = Tools(session=session)
    tools.v_in_pdal(
        input=las_file, output="zrange_return", zrange=(141, 900), return_filter="last"
    )
    assert count_points(tools, "zrange_return") == 2
