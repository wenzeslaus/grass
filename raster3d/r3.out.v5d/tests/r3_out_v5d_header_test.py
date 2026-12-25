# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test header of files written by r3.out.v5d"""

import os
import shutil
import struct

import pytest

import grass.script as gs
from grass.tools import Tools

# Tags defined in v5d.c
TAG_VERT_ARGS = 2100
TAG_PROJ_ARGS = 3100


def read_arguments(content, tag):
    """Read array of arguments with the given tag from the content of the file

    A tag is followed by the length of its data in bytes. The data are the number
    of arguments and the arguments.
    """
    # The first tag is the identifier of the file and it has no data.
    position = 8
    while position < len(content):
        current, length = struct.unpack_from(">2i", content, position)
        position += 8
        if current == tag:
            count = struct.unpack_from(">i", content, position)[0]
            assert length == 4 + 4 * count
            return struct.unpack_from(f">{count}f", content, position + 4)
        position += length
    pytest.fail(f"Tag {tag} not found")


@pytest.mark.parametrize(
    ("flags", "projection", "vertical"),
    [("", (0, 0, 1, 1), (0, 1)), ("m", (60, 20, 10, -5), (7, 2))],
)
def test_arguments(tmp_path, flags, projection, vertical):
    """Values set by the tool are followed only by zeros in the arrays"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        if not shutil.which("r3.out.v5d", path=session.env["PATH"]):
            pytest.skip("r3.out.v5d is not available")
        tools.g_region(n=60, s=30, w=20, e=40, b=7, t=17, nsres3=10, ewres3=5, tbres=2)
        tools.r3_mapcalc(expression="volume = 1.5")
        output = tmp_path / "volume.v5d"
        tools.r3_out_v5d(input="volume", output=output, flags=flags)
    content = output.read_bytes()
    for tag, expected in ((TAG_PROJ_ARGS, projection), (TAG_VERT_ARGS, vertical)):
        arguments = read_arguments(content, tag)
        assert arguments[: len(expected)] == expected
        assert not any(arguments[len(expected) :])
