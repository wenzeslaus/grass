# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test writing raster maps through a GDAL link set by r.external.out"""

from pathlib import Path

from grass.tools import Tools


def test_write_to_absolute_directory(session, tmp_path):
    """A map is written to a file in an absolute directory given to r.external.out"""
    tools = Tools(session=session)
    tools.g_region(n=20, s=0, e=20, w=0, rows=20, cols=20)
    tools.r_external_out(directory=tmp_path, format="GTiff", extension="tif")
    tools.r_mapcalc(expression="written = row() * 100 + col()")
    assert (tmp_path / "written.tif").is_file()
    assert tools.r_univar(map="written", format="json")["max"] == 2020


def test_write_to_relative_directory(session):
    """A relative directory given to r.external.out is in the current mapset"""
    tools = Tools(session=session)
    tools.g_region(n=20, s=0, e=20, w=0, rows=20, cols=20)
    tools.r_external_out(directory="gdal_out", format="GTiff", extension="tif")
    tools.r_mapcalc(expression="written = row() * 100 + col()")
    mapset = tools.g_gisenv(get="GISDBASE,LOCATION_NAME,MAPSET", sep="/")
    assert (Path(mapset.text) / "gdal_out" / "written.tif").is_file()
    assert tools.r_univar(map="written", format="json")["max"] == 2020
