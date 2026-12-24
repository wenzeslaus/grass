# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test byte order in files written by r3.out.v5d and read by r3.in.v5d"""

import os
import shutil
import struct

import pytest

import grass.script as gs
from grass.tools import Tools


def test_big_endian(tmp_path):
    """Exported file is big endian and r3.in.v5d imports it"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        if not shutil.which("r3.out.v5d", path=session.env["PATH"]):
            pytest.skip("r3.out.v5d is not available")
        tools.g_region(n=30, s=0, e=30, w=0, t=30, b=0, res3=10)
        tools.r3_mapcalc(expression="volume = 1.5")
        output = tmp_path / "volume.v5d"
        tools.r3_out_v5d(input="volume", output=output)
        content = output.read_bytes()
        # The identifier at the beginning is written as an integer.
        assert content.startswith(b"V5D\n")
        # The values of the only grid are at the end of the file.
        assert content.endswith(struct.pack(">27f", *[1.5] * 27))

        tools.r3_in_v5d(input=output, output="imported")
        info = tools.r3_info(map="imported", flags="r", format="shell").keyval
        assert (info["min"], info["max"]) == (1.5, 1.5)
