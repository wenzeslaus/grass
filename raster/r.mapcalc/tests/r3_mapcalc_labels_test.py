# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test the @ operator of r3.mapcalc, which replaces categories by their labels"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The tool reads labels in groups of 64 categories which start at multiples of 64.
FIRST = -70
LAST = 200


@pytest.fixture
def session(tmp_path):
    """Session in a new XY project with one cell for each category"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        Tools(session=session).g_region(
            n=1, s=0, w=FIRST, e=LAST + 1, b=0, t=1, res=1, res3=1
        )
        yield session


def write_labels(name, labels, session):
    """Write labels of the 3D raster map to its category file

    No tool creates labels of 3D raster maps.
    """
    env = gs.gisenv(env=session.env)
    path = Path(env["GISDBASE"], env["LOCATION_NAME"], env["MAPSET"], "grid3", name)
    lines = [f"{category}:{label}" for category, label in labels.items()]
    (path / "cats").write_text(
        "\n".join([f"# {len(lines)} categories", "", "", "0.00 0.00 0.00 0.00", *lines])
        + "\n",
        encoding="utf-8",
    )


def test_labels(session):
    """Each category gets its own label and null when the label is not a number"""
    tools = Tools(session=session)
    tools.r3_mapcalc(expression="categories = round(x() - 0.5)")
    categories = range(FIRST, LAST + 1)
    labels = {category: category * 2 + 0.5 for category in categories if category % 10}
    labels[20] = "forest"
    write_labels("categories", labels, session)

    tools.r3_mapcalc(expression="labels = @categories")
    expected = [
        category * 2 + 0.5 if category % 10 else np.nan for category in categories
    ]
    result = garray.array3d("labels", null="nan", env=session.env)
    np.testing.assert_array_equal(np.asarray(result).ravel(), expected)
