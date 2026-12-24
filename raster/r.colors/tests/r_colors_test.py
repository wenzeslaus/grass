import json

import pytest

# Colors of the grass_series_N tables.
GRASS_SERIES = {
    1: ["#4CB05B"],
    2: ["#6ED079", "#00393F"],
    3: ["#6ED079", "#078738", "#00393F"],
    4: ["#6ED079", "#329F4A", "#006D3F", "#00393F"],
    5: ["#6ED079", "#42AB56", "#078738", "#005F40", "#00393F"],
    6: ["#6ED079", "#4CB35D", "#239641", "#02773C", "#005740", "#00393F"],
}


@pytest.mark.parametrize(
    "color",
    ["viridis", "grey", "srtm_percent", "grass_brand", "grass_brand_wide"],
)
def test_set_color_table(session_tools, color):
    """Check that we can set color table (smoke test)"""
    session_tools.r_mapcalc(expression="raster = row() + col()")
    session_tools.r_colors(map="raster", color=color)


@pytest.mark.parametrize("count", sorted(GRASS_SERIES))
@pytest.mark.parametrize(("start", "step"), [(1, 1), (0, 3)])
def test_grass_series_color_tables(session_tools, count, start, step):
    """N equally spaced values get the N colors of grass_series_N in order"""
    values = [start + step * i for i in range(count)]
    session_tools.g_region(rows=1, cols=count)
    session_tools.r_mapcalc(expression=f"classes = {start} + {step} * (col() - 1)")
    session_tools.r_colors(map="classes", color=f"grass_series_{count}")
    result = session_tools.r_what_color(input="classes", value=values, format="json")
    colors = [item["color"] for item in json.loads(result.text)]
    assert colors == GRASS_SERIES[count]


@pytest.mark.parametrize(
    ("color", "low", "high"),
    [("grass_brand", "#00393F", "#6ED079"), ("grass_brand_wide", "#002D30", "#87E991")],
)
def test_grass_brand_color_tables(session_tools, color, low, high):
    """The continuous brand tables run from their dark to their light end"""
    session_tools.g_region(rows=1, cols=2)
    session_tools.r_mapcalc(expression="ends = col()")
    session_tools.r_colors(map="ends", color=color)
    result = session_tools.r_what_color(input="ends", value=[1, 2], format="json")
    assert [item["color"] for item in json.loads(result.text)] == [low, high]
