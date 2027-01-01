# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fixtures for tests of the 3D raster library which go through tools"""

import os
from io import StringIO

import numpy as np
import pytest

import grass.script as gs
from grass.tools import Tools


class Volumes:
    """Writes arrays to 3D raster maps and reads them back as arrays

    Arrays are ordered as depths (bottom to top), rows (north to south), and
    columns, and use NaN for null. Map cells are cubes with a size of 10.
    """

    def __init__(self, session, directory):
        self.session = session
        self.directory = directory

    def tools(self, **environment):
        """Get tools which run with additional environment variables"""
        return Tools(env={**self.session.env, **environment}, overwrite=True)

    def set_region_to_array(self, array):
        """Set the 3D region to the extent and resolution of the array"""
        depths, rows, cols = array.shape
        self.tools().g_region(
            n=10 * rows, s=0, e=10 * cols, w=0, t=10 * depths, b=0, res=10, res3=10
        )

    def write(self, name, array, environment=None, order="nsbt", **options):
        """Write an array with r3.in.ascii, which has the storage options"""
        depths, rows, cols = array.shape
        values = array
        if order.startswith("sn"):
            values = values[:, ::-1]
        if order.endswith("tb"):
            values = values[::-1]
        header = (
            f"version: grass7\norder: {order}\n"
            f"north: {10 * rows}\nsouth: 0\neast: {10 * cols}\nwest: 0\n"
            f"top: {10 * depths}\nbottom: 0\n"
            f"rows: {rows}\ncols: {cols}\nlevels: {depths}\n"
        )
        # The repr function gives the shortest text which reads back exactly.
        body = "\n".join(
            " ".join("*" if np.isnan(value) else repr(float(value)) for value in row)
            for row in values.reshape(-1, cols)
        )
        self.tools(**(environment or {})).r3_in_ascii(
            input=StringIO(f"{header}{body}\n"), output=name, **options
        )

    def read(self, name, environment=None):
        """Read a map in the current 3D region as an array of doubles"""
        filename = self.directory / f"{name}.bin"
        self.tools(**(environment or {})).r3_out_bin(
            input=name, output=filename, bytes=8, null="nan"
        )
        region = gs.region(region3d=True, env=self.session.env)
        shape = (region["depths"], region["rows3"], region["cols3"])
        return np.fromfile(filename, dtype=np.float64).reshape(shape)


@pytest.fixture(scope="module")
def volumes(tmp_path_factory):
    """Access to 3D raster maps in a new XY project (scope: module)"""
    directory = tmp_path_factory.mktemp("lib_raster3d")
    project = directory / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield Volumes(session, directory)


@pytest.fixture(scope="module")
def values():
    """Array of doubles with nulls and with sizes which are prime numbers"""
    rng = np.random.default_rng(42)
    array = rng.normal(0, 1000, (11, 13, 17))
    array[rng.random(array.shape) < 0.15] = np.nan
    # Blocks of the same kind of value make tiles which are all null or have
    # no nulls, which the compression stores differently.
    array[:4, :5, :6] = np.nan
    array[6:, 7:, 9:] = rng.normal(0, 1e-3, array[6:, 7:, 9:].shape)
    return array
