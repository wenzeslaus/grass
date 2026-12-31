# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test 3D raster maps which store only a part of the mantissa bits"""

import re
import struct
import sys
import zlib

import numpy as np
import pytest


def truncate_mantissa(array, map_type, precision):
    """Keep only the given number of the leading mantissa bits"""
    if map_type == "float":
        bits = array.astype(np.float32).view(np.uint32)
        dropped = 23 - precision
        result = (bits >> dropped << dropped).view(np.float32).astype(np.float64)
    else:
        bits = array.view(np.uint64)
        dropped = np.uint64(52 - precision)
        result = (bits >> dropped << dropped).view(np.float64)
    return np.where(np.isnan(array), np.nan, result)


def replace_in_header(filename, **items):
    """Replace values of the given keys in the header file of a map"""
    text = filename.read_text()
    for key, value in items.items():
        text, count = re.subn(rf"(?m)^({key}: *).*$", rf"\g<1>{value}", text)
        assert count == 1
    filename.write_text(text)


# The precisions are on both sides of each byte boundary of the stored bits, the
# smallest one, the largest reduced one, and the one of a float for doubles.
# With 5x4x3 tiles, the map has clipped tiles with a few cells. With the largest
# reduced precision, these are one byte longer than the values.
@pytest.mark.parametrize(
    ("map_type", "precision"),
    [
        *(("float", precision) for precision in (0, 7, 8, 15, 16, 22)),
        *(
            ("double", precision)
            for precision in (0, 4, 5, 12, 13, 20, 21, 23, 28, 29, 36, 37, 44, 45, 51)
        ),
    ],
)
def test_precision(volumes, values, map_type, precision):
    """Precision is the number of the mantissa bits which are kept"""
    volumes.set_region_to_array(values)
    name = f"precision_{map_type}_{precision}"
    volumes.write(
        name, values, type=map_type, precision=precision, tiledimension="5x4x3"
    )
    np.testing.assert_array_equal(
        volumes.read(name), truncate_mantissa(values, map_type, precision)
    )


@pytest.mark.parametrize(
    ("map_type", "precision"),
    [("float", 0), ("float", 10), ("float", 22)]
    + [("double", 0), ("double", 10), ("double", 23), ("double", 51)],
)
def test_precision_error(volumes, map_type, precision):
    """Error is within the documented limits for all magnitudes of numbers"""
    number_type = {"float": np.float32, "double": np.float64}[map_type]
    limits = np.finfo(number_type)
    exponents = np.linspace(limits.minexp - limits.nmant, limits.maxexp - 1, 119)
    mantissas = np.random.default_rng(3).uniform(1, 2, 119)
    positive = np.ldexp(mantissas, exponents.astype(int)).astype(number_type)
    original = np.array([0, *positive, 0, *-positive], dtype=np.float64)
    original = original.reshape(4, 6, 10)
    assert (np.abs(original[original != 0]) < limits.tiny).any()
    volumes.set_region_to_array(original)
    name = f"error_{map_type}_{precision}"
    volumes.write(name, original, type=map_type, precision=precision)
    result = volumes.read(name)
    assert (np.abs(result) <= np.abs(original)).all()
    assert (np.signbit(result) == np.signbit(original)).all()
    # For subnormal numbers, the limit is the one of the smallest normal number.
    magnitude = np.maximum(np.abs(original), float(limits.tiny))
    assert (np.abs(original - result) < 2.0**-precision * magnitude).all()


def test_precision_without_compression(volumes, values):
    """Precision is ignored without compression"""
    volumes.set_region_to_array(values)
    volumes.write(
        "not_compressed", values, type="double", precision=10, compression="none"
    )
    np.testing.assert_array_equal(volumes.read("not_compressed"), values)


@pytest.mark.parametrize("map_type", ["float", "double"])
def test_precision_from_environment(volumes, values, map_type):
    """Tools without an option for precision use the environment variable"""
    volumes.set_region_to_array(values)
    volumes.write("exact", values, type=map_type)
    volumes.tools(RASTER3D_PRECISION="10").r3_mapcalc(expression="reduced = exact")
    np.testing.assert_array_equal(
        volumes.read("reduced"), truncate_mantissa(values, map_type, 10)
    )


# Files with the cells of maps written by GRASS 8.6.0 on x86_64 from a map with
# values col * 1.5 - 5, null in column 3, 8 columns, 2 rows, and 2 depths.
MASK_FROM_860 = (
    "080000000100000020000000000000003178016360b0000206ec0000166d00e11000000000000000"
)
REDUCED_FROM_860 = (
    "080000000100000020000000000000003178016360600102066a0200054b00111000000000000000"
)


@pytest.mark.skipif(sys.byteorder != "little", reason="Little-endian files")
@pytest.mark.parametrize(
    ("cells", "map_type", "precision", "null_columns"),
    [
        # Made by r3.mask with maskvalues=-0.5-4, which leaves out the null.
        (MASK_FROM_860, "float", 0, [3, 4, 5]),
        # Made by r3.mapcalc with RASTER3D_PRECISION=10
        (REDUCED_FROM_860, "double", 10, [2]),
    ],
    ids=["mask", "reduced"],
)
def test_reduced_precision_from_860(volumes, cells, map_type, precision, null_columns):
    """Nulls in maps written by GRASS 8.6.0 are read with a warning

    The other values lost their sign and exponent in the file, so they are not
    compared. Masks have only nulls and zeros.
    """
    expected = np.zeros((2, 2, 8))
    expected[:, :, null_columns] = np.nan
    volumes.set_region_to_array(expected)
    volumes.write("affected", expected, type=map_type, precision=precision)
    directory = volumes.directory / "xy_test/PERMANENT/grid3/affected"
    (directory / "cell").write_bytes(bytes.fromhex(cells))
    replace_in_header(directory / "cellhd", useXdr=0)

    result = volumes.read("affected")
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    if cells == MASK_FROM_860:
        np.testing.assert_array_equal(result, expected)
    messages = volumes.tools().r3_out_ascii(input="affected").stderr
    assert "Values in 3D raster map <affected> are lost" in messages


@pytest.mark.parametrize("compressed", [True, False])
def test_run_length_encoding(volumes, compressed):
    """Tile with run-length encoding is decoded

    The file is built here in the format which the reader expects. It was not
    compared with a file from a release before 7.0, which wrote such tiles.
    """
    values = np.repeat([-3.5, 0.1, np.nan, 1000], 16).reshape(4, 4, 4)
    volumes.set_region_to_array(values)
    volumes.write("rle", values, type="float", tiledimension="4x4x4")
    directory = volumes.directory / "xy_test/PERMANENT/grid3/rle"
    replace_in_header(directory / "cellhd", useXdr=1, useRle=1)

    # Values are stored as all first bytes, all second bytes, and so on. Only
    # the first bytes are encoded, as pairs of length and byte with an end mark.
    numbers = values.astype(">f4").tobytes()
    numbers = numbers.replace(np.array(np.nan, dtype=">f4").tobytes(), b"\xff" * 4)
    first, *others = (numbers[i::4] for i in range(4))
    runs = b"".join(bytes([16, byte]) for byte in first[::16])
    tile = b"\x01" + runs + b"\xff\xff" + b"".join(others)
    tile = b"1" + zlib.compress(tile) if compressed else b"0" + tile
    start = 16
    (directory / "cell").write_bytes(
        struct.pack(">ii", 8, 1)
        + struct.pack("<q", start + len(tile))
        + tile
        + struct.pack("<q", start)
    )
    np.testing.assert_array_equal(volumes.read("rle"), values.astype(np.float32))
