# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests of the state of the GIS library after importing grass.lib.gis

The C library needs to be initialized before use, which tools do with
G_gisinit(). These tests show what a Python process gets from the import
alone, without a session. Each test runs in a subprocess because the
initialization happens once per process and cannot be undone.
"""

import sys

import pytest

IMPORT_CODE = """
    import json

    import grass.lib.gis as libgis
"""


@pytest.mark.skipif(
    sys.byteorder != "little",
    reason="Byte swapping happens only on little-endian machines",
)
def test_import_sets_byte_order_for_portable_output(
    run_code_in_environment, clean_subprocess_environment
):
    """Check that portable (XDR) values are written in big-endian order

    The library decides whether to swap the bytes from a flag which is set
    during the initialization. Without the initialization, the value is
    written in the byte order of the machine.
    """
    code = (
        IMPORT_CODE
        + """
    from ctypes import byref, c_double, create_string_buffer

    buffer = create_string_buffer(8)
    libgis.G_xdr_put_double(buffer, byref(c_double(1.0)))
    print(json.dumps({"bytes": buffer.raw.hex()}))
"""
    )
    result = run_code_in_environment(code, env=clean_subprocess_environment)
    assert result["bytes"] == "3ff0000000000000"


def test_gisinit_without_session_does_not_end_the_process(
    run_code_in_environment, clean_subprocess_environment
):
    """Check that G_gisinit() can be called without a session

    Modules of grass.pygrass call G_gisinit() when they are imported, and
    they are imported without a session, e.g., during test collection.
    This pins the current behavior: G_gisinit() returns early after the
    import and does not check the mapset, although its documentation says
    it does.
    """
    code = (
        IMPORT_CODE
        + """
    libgis.G_gisinit("test")
    print(json.dumps({"survived": True}))
"""
    )
    result = run_code_in_environment(code, env=clean_subprocess_environment)
    assert result["survived"]


def test_pygrass_importable_without_session(
    run_code_in_environment, clean_subprocess_environment
):
    """Check that the grass.pygrass modules import without a session"""
    code = """
    import json

    import grass.pygrass.gis
    import grass.pygrass.raster
    import grass.pygrass.utils
    import grass.pygrass.vector

    print(json.dumps({"imported": True}))
"""
    result = run_code_in_environment(code, env=clean_subprocess_environment)
    assert result["imported"]
