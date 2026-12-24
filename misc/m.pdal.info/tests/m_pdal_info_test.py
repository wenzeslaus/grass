# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of m.pdal.info"""

import re

import pytest

from grass.tools import ToolError, Tools

EXTENT_3358 = {
    "north": 222012,
    "south": 222000,
    "east": 637512,
    "west": 637500,
    "top": 109,
    "bottom": 100,
}
EXTENT_6346 = {
    "north": 3958784.01,
    "south": 3958772.11,
    "east": 708740.42,
    "west": 708728.46,
    "top": 109,
    "bottom": 100,
}
TEXT_EXTENT = {
    "north": 25.25,
    "south": 20,
    "east": 4,
    "west": 1.5,
    "top": 7,
    "bottom": -3,
}
# NAD83 / North Carolina in US survey feet with a placeholder for the authority
# and code, which are different in EPSG and ESRI
WKT = (
    'PROJCS["NAD_1983_StatePlane_North_Carolina_FIPS_3200_Feet",'
    'GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
    'SPHEROID["GRS 1980",6378137,298.257222101]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4269"]],'
    'PROJECTION["Lambert_Conformal_Conic_2SP"],'
    'PARAMETER["latitude_of_origin",33.75],PARAMETER["central_meridian",-79],'
    'PARAMETER["standard_parallel_1",34.3333333333333],'
    'PARAMETER["standard_parallel_2",36.1666666666667],'
    'PARAMETER["false_easting",2000000.00261667],PARAMETER["false_northing",0],'
    'UNIT["US survey foot",0.304800609601219]{end}]'
)


def assert_shell_error(session, *paths):
    """Check that there is an error and no incomplete output"""
    result = Tools(session=session, errors="ignore").m_pdal_info(
        input=paths, format="shell"
    )
    assert result.returncode != 0
    assert not result.stdout
    assert "Extent is not available" in result.stderr


def test_las_json(session, las_3358):
    """All items are reported for a LAS file"""
    data = Tools(session=session).m_pdal_info(input=las_3358, format="json").json
    assert list(data) == ["points", "project_extent", "files"]
    assert data["points"] == 10
    assert data["project_extent"] == EXTENT_3358
    assert len(data["files"]) == 1
    info = data["files"][0]
    assert info["file"] == str(las_3358)
    assert info["reader"] == "readers.las"
    assert info["points"] == 10
    assert info["scanned"] is False
    assert info["extent"] == EXTENT_3358
    assert info["project_extent"] == EXTENT_3358
    assert info["reprojected"] is False
    assert info["dimensions"][:4] == ["X", "Y", "Z", "Intensity"]
    assert "Classification" in info["dimensions"]
    assert info["las"].pop("software_id").startswith("PDAL 2.6.2")
    assert info["las"] == {
        "version": "1.2",
        "point_format": 3,
        "compressed": False,
        "scale": {"x": 0.01, "y": 0.01, "z": 0.01},
        "offset": {"x": 0, "y": 0, "z": 0},
        "global_encoding": 0,
        "system_id": "PDAL",
        "creation_year": 2025,
        "creation_day_of_year": 0,
    }


def test_crs_matches_project(session, las_3358):
    """CRS is identified and recognized as the one of the project"""
    data = Tools(session=session).m_pdal_info(input=las_3358, format="json").json
    crs = data["files"][0]["crs"]
    assert crs["name"] == "NAD83(HARN) / North Carolina"
    assert crs["horizontal_code"] == "EPSG:3358"
    assert crs["wkt"].startswith("PROJC")
    assert crs["matches_project"] is True


def test_crs_differs_from_project(session, las_6346):
    """Extent is in both CRSs when the file is not in the CRS of the project"""
    data = Tools(session=session).m_pdal_info(input=las_6346, format="json").json
    info = data["files"][0]
    assert info["crs"]["horizontal_code"] == "EPSG:6346"
    assert info["crs"]["matches_project"] is False
    assert info["extent"] == pytest.approx(EXTENT_6346, abs=1e-6)
    assert info["reprojected"] is True
    # The two files have the same points. The result depends on which datum
    # transformations are available, but the difference is less than a meter.
    assert info["project_extent"] == pytest.approx(EXTENT_3358, abs=1)
    assert data["project_extent"] == info["project_extent"]


@pytest.mark.parametrize(
    ("end", "code"),
    [
        (',AUTHORITY["EPSG","2264"]', "EPSG:2264"),
        (',AUTHORITY["ESRI","102719"]', "ESRI:102719"),
        ("", None),
    ],
)
def test_crs_code_authority(session, las_with_wkt, end, code):
    """Code is reported with its authority, and only when the CRS has a code

    The CRS without a code still contains a code of its geographic CRS.
    """
    path = las_with_wkt(WKT.format(end=end))
    tools = Tools(session=session)
    crs = tools.m_pdal_info(input=path, format="json").json["files"][0]["crs"]
    assert crs["name"] == "NAD_1983_StatePlane_North_Carolina_FIPS_3200_Feet"
    assert crs["horizontal_code"] == code
    lines = tools.m_pdal_info(input=path).text.splitlines()
    code_lines = [line for line in lines if line.startswith("Horizontal CRS code")]
    assert code_lines == ([f"Horizontal CRS code: {code}"] if code else [])


def test_project_extent_same_as_r_in_pdal(session, las_6346):
    """Reprojected extent agrees with r.in.pdal -g

    This pins agreement of the two current implementations. They use a different
    number of points on the sides, so they agree only for small extents.
    """
    tools = Tools(session=session)
    data = tools.m_pdal_info(input=las_6346, format="json").json
    region = tools.r_in_pdal(input=las_6346, flags="g").text
    region = dict(item.split("=") for item in region.split())
    extent = data["project_extent"]
    assert extent["north"] == pytest.approx(float(region["n"]), abs=1e-3)
    assert extent["south"] == pytest.approx(float(region["s"]), abs=1e-3)
    assert extent["east"] == pytest.approx(float(region["e"]), abs=1e-3)
    assert extent["west"] == pytest.approx(float(region["w"]), abs=1e-3)


def test_reprojection_uses_sides(ll_session, las_wide):
    """Reprojected extent includes sides which are curved after reprojection"""
    data = Tools(session=ll_session).m_pdal_info(input=las_wide, format="json").json
    # Latitude of the north side is 36.098 in the corners, but it is higher at
    # the central meridian.
    assert data["project_extent"]["north"] == pytest.approx(36.144718, abs=1e-5)
    assert data["project_extent"]["west"] == pytest.approx(-84.332177, abs=1e-5)


def test_failed_reprojection(session, las_3358, las_not_reprojectable):
    """Extent in project CRS is not reported when only a part can be reprojected"""
    result = Tools(session=session).m_pdal_info(
        input=[las_3358, las_not_reprojectable], format="json"
    )
    assert result["files"][1]["extent"]["east"] == 1e8
    assert result["files"][1]["project_extent"] is None
    assert result["files"][1]["reprojected"] is False
    assert result["files"][0]["project_extent"] == EXTENT_3358
    assert result["project_extent"] is None
    assert "Unable to reproject" in result.stderr
    assert_shell_error(session, las_3358, las_not_reprojectable)


def test_las_without_crs(session, las_without_crs):
    """Missing CRS is reported and coordinates are used as they are"""
    result = Tools(session=session).m_pdal_info(input=las_without_crs, format="json")
    info = result["files"][0]
    assert info["crs"] is None
    assert info["reprojected"] is False
    assert info["extent"] == EXTENT_3358
    assert info["project_extent"] == EXTENT_3358
    assert "CRS" in result.stderr


def test_project_without_crs(xy_session, las_3358):
    """Coordinates are used as they are in a project without CRS"""
    result = Tools(session=xy_session).m_pdal_info(input=las_3358, format="json")
    info = result["files"][0]
    assert info["crs"]["horizontal_code"] == "EPSG:3358"
    assert info["crs"]["matches_project"] is False
    assert info["reprojected"] is False
    assert info["project_extent"] == EXTENT_3358
    assert "CRS" in result.stderr


def test_text_file(session, text_file):
    """Points are read when there is no header with extent"""
    data = Tools(session=session).m_pdal_info(input=text_file, format="json").json
    info = data["files"][0]
    assert info["reader"] == "readers.text"
    assert info["scanned"] is True
    assert info["points"] == 3
    assert info["extent"] == TEXT_EXTENT
    assert info["crs"] is None
    assert info["dimensions"] == ["X", "Y", "Z", "Intensity"]
    assert info["las"] is None


@pytest.mark.parametrize(
    ("content", "points"), [("X,Y,Z\n", 0), ("A,B\n1,2\n3,4\n", 2)]
)
def test_no_extent(session, tmp_path, content, points):
    """Without points or coordinates, extent is null and shell output is an error"""
    path = tmp_path / "points.csv"
    path.write_text(content)
    tools = Tools(session=session)
    data = tools.m_pdal_info(input=path, format="json").json
    assert data["points"] == points
    assert data["project_extent"] is None
    assert data["files"][0]["extent"] is None
    assert data["files"][0]["project_extent"] is None
    assert_shell_error(session, path)


def test_scan(session, las_with_wrong_header):
    """Extent is from the header by default and from points with -s"""
    tools = Tools(session=session)
    data = tools.m_pdal_info(input=las_with_wrong_header, format="json").json
    assert data["files"][0]["scanned"] is False
    assert data["project_extent"]["east"] == 640000
    data = tools.m_pdal_info(input=las_with_wrong_header, format="json", flags="s").json
    assert data["files"][0]["scanned"] is True
    assert data["points"] == 10
    assert data["project_extent"] == EXTENT_3358


def test_shell_sets_region(session, las_3358):
    """Shell output has numbers which can be used in g.region"""
    tools = Tools(session=session)
    result = tools.m_pdal_info(input=las_3358, format="shell")
    assert result.keyval == {
        "files": 1,
        "points": 10,
        "n": 222012,
        "s": 222000,
        "e": 637512,
        "w": 637500,
        "t": 109,
        "b": 100,
    }
    extent = {key: result.keyval[key] for key in "nsewtb"}
    tools.g_region(**extent, res=3, tbres=3)
    region = tools.g_region(flags="p3", format="json").json
    for key, value in EXTENT_3358.items():
        assert region[key] == value


def test_shell_has_only_numbers(session, las_3358, las_6346, text_file):
    """Shell output can be evaluated regardless of names in the files"""
    result = Tools(session=session).m_pdal_info(
        input=[las_3358, las_6346, text_file], format="shell"
    )
    for line in result.stdout.splitlines():
        assert re.fullmatch(r"[a-z]+=[-+.e0-9]+", line)


def test_plain(session, las_6346):
    """Plain text is the default output"""
    lines = Tools(session=session).m_pdal_info(input=las_6346).text.splitlines()
    assert "Points: 10" in lines
    assert "CRS: NAD83(2011) / UTM zone 17N" in lines
    assert "Horizontal CRS code: EPSG:6346" in lines
    assert "CRS matches the project: no" in lines
    assert "  North: 3958784.01" in lines
    assert "Extent in the CRS of the project:" in lines
    assert "LAS version: 1.2" in lines


def test_multiple_files(session, las_3358, text_file):
    """Files are reported separately and together"""
    tools = Tools(session=session)
    data = tools.m_pdal_info(input=[las_3358, text_file], format="json").json
    assert [info["file"] for info in data["files"]] == [str(las_3358), str(text_file)]
    assert data["points"] == 13
    assert data["files"][0]["project_extent"] == EXTENT_3358
    assert data["files"][1]["project_extent"] == TEXT_EXTENT
    assert data["project_extent"] == {
        "north": 222012,
        "south": 20,
        "east": 637512,
        "west": 1.5,
        "top": 109,
        "bottom": -3,
    }
    text = tools.m_pdal_info(input=[las_3358, text_file]).text
    assert text.endswith(
        "Number of files: 2\n"
        "Points in all files: 13\n"
        "Extent of all files in the CRS of the project:\n"
        "  North: 222012\n"
        "  South: 20\n"
        "  East: 637512\n"
        "  West: 1.5\n"
        "  Top: 109\n"
        "  Bottom: -3"
    )


def test_file_without_points_does_not_change_extent(session, las_3358, tmp_path):
    """Extent of all files is known when one of the files has no points"""
    empty = tmp_path / "empty.csv"
    empty.write_text("X,Y,Z\n")
    data = (
        Tools(session=session).m_pdal_info(input=[empty, las_3358], format="json").json
    )
    assert data["points"] == 10
    assert data["project_extent"] == EXTENT_3358


def test_unknown_extent_of_one_file(session, las_3358, tmp_path):
    """Extent of all files is not reported when it would be incomplete"""
    no_xy = tmp_path / "no_xy.csv"
    no_xy.write_text("A,B\n1,2\n")
    data = (
        Tools(session=session).m_pdal_info(input=[las_3358, no_xy], format="json").json
    )
    assert data["points"] == 11
    assert data["files"][0]["project_extent"] == EXTENT_3358
    assert data["project_extent"] is None


def test_file_list(session, las_3358, text_file, tmp_path):
    """Names are read from a file with an empty line and Windows line ends"""
    list_file = tmp_path / "list.txt"
    list_file.write_bytes(f"{las_3358}\r\n\r\n{text_file}\r\n".encode())
    data = Tools(session=session).m_pdal_info(file=list_file, format="json").json
    assert [info["file"] for info in data["files"]] == [str(las_3358), str(text_file)]


def test_invalid_text_in_header(session, las_with_invalid_text):
    """Text which cannot be in JSON is null"""
    data = (
        Tools(session=session)
        .m_pdal_info(input=las_with_invalid_text, format="json")
        .json
    )
    assert data["files"][0]["las"]["software_id"] is None
    assert data["files"][0]["las"]["system_id"] == "PDAL"


@pytest.mark.parametrize(
    ("name", "reader"),
    [("points.laz", "readers.las"), ("points.copc.laz", "readers.copc")],
)
def test_compressed_formats(session, las_3358, translate, name, reader):
    """LAZ and COPC give the same values from the header and from the points"""
    path = translate(las_3358, name)
    tools = Tools(session=session)
    info = tools.m_pdal_info(input=path, format="json").json["files"][0]
    assert info["reader"] == reader
    assert info["scanned"] is False
    assert info["points"] == 10
    assert info["extent"] == EXTENT_3358
    assert info["crs"]["matches_project"] is True
    assert info["las"]["compressed"] is True
    scan = tools.m_pdal_info(input=path, format="json", flags="s").json["files"][0]
    assert scan == {**info, "scanned": True}


def test_compound_crs(session, las_3358, translate):
    """Code is reported as the code of the horizontal part"""
    path = translate(las_3358, "compound.laz", "--writers.las.a_srs=EPSG:3358+5703")
    tools = Tools(session=session)
    crs = tools.m_pdal_info(input=path, format="json").json["files"][0]["crs"]
    assert crs["name"] == "NAD83(HARN) / North Carolina + NAVD88 height"
    assert crs["horizontal_code"] == "EPSG:3358"
    assert crs["matches_project"] is True
    lines = tools.m_pdal_info(input=path).text.splitlines()
    assert "CRS: NAD83(HARN) / North Carolina + NAVD88 height" in lines
    assert "Horizontal CRS code: EPSG:3358" in lines


def test_header_without_extent(session, las_3358, translate):
    """Points are read when the header has their number but not the extent"""
    path = translate(las_3358, "points.pcd")
    data = Tools(session=session).m_pdal_info(input=path, format="json").json
    info = data["files"][0]
    assert info["reader"] == "readers.pcd"
    assert info["scanned"] is True
    assert info["points"] == 10
    assert info["extent"] == EXTENT_3358


@pytest.mark.parametrize("output_format", ["plain", "shell", "json"])
def test_missing_file(session, las_3358, tmp_path, output_format):
    """Missing file is an error and nothing is printed for other files"""
    missing = tmp_path / "missing.las"
    result = Tools(session=session, errors="ignore").m_pdal_info(
        input=[las_3358, missing], format=output_format
    )
    assert result.returncode != 0
    assert not result.stdout
    assert "Unable to open file" in result.stderr


@pytest.mark.parametrize(
    ("name", "message"),
    [("broken.las", "Unable to read"), ("points.unknown", "Cannot determine format")],
)
def test_unreadable_file(session, tmp_path, name, message):
    """File which PDAL cannot read is an error"""
    path = tmp_path / name
    path.write_bytes(b"LASF")
    with pytest.raises(ToolError, match=message):
        Tools(session=session).m_pdal_info(input=path)


def test_url_is_passed_to_pdal(session):
    """URL is not checked as a local file, so the error is from PDAL"""
    # Nothing is expected to listen on this port.
    with pytest.raises(ToolError, match="Unable to read"):
        Tools(session=session).m_pdal_info(input="http://127.0.0.1:1/points.copc.laz")
