# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of the -o flag of r.in.pdal with different file formats"""

import struct

import pytest

from grass.tools import Tools

# One point in each cell of a region with 2 rows and 2 columns
POINTS = [(0.5, 1.5, 10), (1.5, 1.5, 20), (0.5, 0.5, 30), (1.5, 0.5, 40)]


@pytest.fixture
def text_file(tmp_path):
    """Text file with the points"""
    path = tmp_path / "points.csv"
    lines = ["X,Y,Z", *(f"{x},{y},{z}" for x, y, z in POINTS)]
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines) + "\n")
    return path


@pytest.fixture
def las_not_conformant(tmp_path):
    """LAS 1.4 file with the points and without a flag required by the format

    The point format 6 requires a flag saying that the CRS is stored as WKT.
    When the flag is missing, some versions of PDAL (such as 2.6) read the file
    only when the CRS is skipped.
    """
    header_size = 375
    point_format = 6
    point_size = 30
    scale = 0.01
    x, y, z = zip(*POINTS, strict=True)
    header = struct.pack(
        "<4sHH16sBB32s32sHHHIIBHI5I",
        b"LASF",
        0,  # File source ID
        0,  # Global encoding without the WKT flag
        b"",  # Project ID
        1,  # Version
        4,
        b"",  # System ID
        b"",  # Software ID
        1,  # Creation day and year
        2026,
        header_size,
        header_size,  # Offset to points
        0,  # Number of variable length records
        point_format,
        point_size,
        *[0] * 6,  # Numbers of points for old versions (total and by return)
    )
    header += struct.pack("<3d3d", *[scale] * 3, *[0] * 3)  # Scale and offset
    header += struct.pack("<6d", max(x), min(x), max(y), min(y), max(z), min(z))
    # Waveform data, extended records, number of points in total and by return
    header += struct.pack("<QQIQ15Q", 0, 0, 0, len(POINTS), len(POINTS), *[0] * 14)
    assert len(header) == header_size
    points = b""
    for point in POINTS:
        points += struct.pack(
            "<3iHBBBBhHd",
            *(round(value / scale) for value in point),
            0,  # Intensity
            0x11,  # Return 1 of 1
            0,  # Flags
            0,  # Class
            0,  # User data
            0,  # Scan angle
            0,  # Point source ID
            0,  # GPS time
        )
    assert len(points) == point_size * len(POINTS)
    path = tmp_path / "not_conformant.las"
    path.write_bytes(header + points)
    return path


def assert_points(tools, raster, multiple=1):
    """Check raster with sum of Z values in the 2 by 2 region"""
    cells = tools.r_what(
        map=raster,
        coordinates=[value for x, y, _ in POINTS for value in (x, y)],
        format="json",
    )
    assert [cell[raster]["value"] for cell in cells] == [
        multiple * z for _, _, z in POINTS
    ]


def test_text(session, text_file):
    """Text file, which never has a CRS, is imported"""
    tools = Tools(session=session)
    tools.g_region(n=2, s=0, e=2, w=0, res=1)
    tools.r_in_pdal(input=text_file, output="text", method="sum", flags="o")
    assert_points(tools, "text")


def test_las_not_conformant(session, las_not_conformant):
    """LAS file which some versions of PDAL read only without the CRS"""
    tools = Tools(session=session)
    tools.g_region(n=2, s=0, e=2, w=0, res=1)
    tools.r_in_pdal(input=las_not_conformant, output="las", method="sum", flags="o")
    assert_points(tools, "las")


def test_text_and_las(session, tmp_path, text_file, las_not_conformant):
    """Files of different formats are imported together"""
    file_list = tmp_path / "list.txt"
    with open(file_list, "w", encoding="utf-8", newline="\n") as file:
        file.write(f"{text_file}\n{las_not_conformant}\n")
    tools = Tools(session=session)
    tools.g_region(n=2, s=0, e=2, w=0, res=1)
    tools.r_in_pdal(file=file_list, output="both", method="sum", flags="o")
    assert_points(tools, "both", multiple=2)


def test_copc(session, point_cloud_files):
    """COPC file is imported"""
    tools = Tools(session=session)
    tools.g_region(n=18, s=0, e=18, w=0, res=6)
    tools.r_in_pdal(
        input=point_cloud_files["copc"], output="copc_o", method="n", flags="o"
    )
    stats = tools.r_univar(map="copc_o", format="json")
    assert stats["n"] == 9
    assert stats["min"] == 36
    assert stats["max"] == 36
