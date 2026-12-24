# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r.li.renyi"""

import io
import math
from collections import Counter

import pytest

import grass.script as gs
from grass.tools import ToolError, Tools

CLASSES = """\
1 1 2 2
1 3 3 2
1 3 3 2
4 4 4 2
"""


@pytest.fixture(scope="module")
def session(tmp_path_factory, rli_config):
    """Session with the classes in rasters cell, fcell, and dcell

    The raster nulls has only null cells. The r.li configuration file whole_region
    defines one sample area which covers the whole region.
    """
    (rli_config.directory / "whole_region").write_text(
        "SAMPLINGFRAME 0|0|1|1\nSAMPLEAREA 0|0|1|1\n"
    )
    project = tmp_path_factory.mktemp("r_li_renyi") / "project"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=rli_config.env) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(s=0, n=4, w=0, e=4, res=1)
        header = "north: 4\nsouth: 0\neast: 4\nwest: 0\nrows: 4\ncols: 4\n"
        tools.r_in_ascii(input=io.StringIO(header + CLASSES), output="cell")
        tools.r_mapcalc(expression="fcell = float(cell)")
        tools.r_mapcalc(expression="dcell = double(cell)")
        tools.r_mapcalc(expression="nulls = null()")
        for name in ("cell", "fcell", "dcell"):
            info = tools.r_info(map=name, format="json")
            assert info["datatype"] == name.upper()
        yield session


@pytest.mark.parametrize("raster", ["cell", "fcell", "dcell"])
@pytest.mark.parametrize("alpha", [0, 0.6, 2])
def test_index_matches_formula(session, rli_config, raster, alpha):
    """Index follows the formula from the documentation for all raster types"""
    tools = Tools(session=session)
    tools.r_li_renyi(input=raster, config="whole_region", alpha=alpha, output="index")

    counts = Counter(CLASSES.split()).values()
    proportions = [count / sum(counts) for count in counts]
    expected = math.log(sum(p**alpha for p in proportions)) / (1 - alpha)
    # The output has one line for each sample area with its number and the value.
    label, value = (rli_config.directory / "output" / "index").read_text().split("|")
    assert label == "RESULT 1"
    assert float(value) == pytest.approx(expected)


def test_only_nulls(session, rli_config):
    """Index of an area with only null cells is null"""
    tools = Tools(session=session)
    tools.r_li_renyi(input="nulls", config="whole_region", alpha=2, output="only_nulls")
    output = rli_config.directory / "output" / "only_nulls"
    assert output.read_text() == "RESULT 1|NULL\n"


def test_alpha_one_is_error(session):
    """Alpha equal to 1 is refused because the formula is not defined for it"""
    tools = Tools(session=session)
    with pytest.raises(ToolError, match="alpha = 1"):
        tools.r_li_renyi(input="cell", config="whole_region", alpha=1, output="one")
