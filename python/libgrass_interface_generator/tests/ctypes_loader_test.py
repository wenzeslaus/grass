# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tests of the library loader of the ctypes wrappers (grass.lib.ctypes_loader)

The Windows loader is tested on all platforms with ctypes.CDLL and
ctypes.WinDLL replaced, so these tests check which load modes the loader
asks for, not how Windows resolves the dependencies in that mode.
"""

import ctypes
import os
import re

import pytest

from grass.lib import ctypes_loader


def new_platform_loader():
    """Create a loader for this platform without the directories of grass.lib"""
    return type(ctypes_loader.load_library)()


def load_error(path):
    """Return the error message of loading a file with ctypes"""
    try:
        ctypes.CDLL(path)
    except OSError as error:
        return str(error)
    msg = f"{path} loaded as a library"
    raise AssertionError(msg)


def test_error_lists_each_path_once(tmp_path):
    """Check that the error tells which files were tried and why they failed"""
    name = "grass_test_not_a_library"
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    missing_dir = tmp_path / "missing"
    paths = []
    missing_paths = []
    for name_format in ctypes_loader.load_library.name_formats:
        path = existing_dir / (name_format % name)
        path.write_text("not a library")
        paths.append(os.fspath(path))
        missing_paths.append(os.fspath(missing_dir / (name_format % name)))
    loader = new_platform_loader()
    loader.other_dirs = [os.fspath(existing_dir)] * 2 + [os.fspath(missing_dir)]
    tried = []

    def lookup(path):
        tried.append(path)
        return type(loader).Lookup(path)

    loader.Lookup = lookup

    with pytest.raises(ImportError) as excinfo:
        loader(name)

    message = str(excinfo.value)
    assert message.startswith(f"Could not load {name}. Tried:\n")
    for path in paths:
        assert message.count(f"  {path}: ") == 1
        assert tried.count(path) == 1
    assert load_error(paths[0]) in message
    for path in missing_paths:
        assert message.splitlines().count(f"  {path}: file not found") == 1
        assert path not in tried


def test_error_for_missing_library():
    """Check that a library which is nowhere still raises ImportError

    The generator and the code importing the wrappers expect an ImportError.
    """
    with pytest.raises(ImportError, match=r"Could not load grass_test_missing\."):
        new_platform_loader()("grass_test_missing")


def test_windows_loader_adds_no_dll_directories(monkeypatch, tmp_path):
    """Check that the directories on PATH are not added for all DLL loads"""
    added = []
    monkeypatch.setattr(os, "add_dll_directory", added.append, raising=False)
    monkeypatch.setenv("PATH", os.fspath(tmp_path))
    ctypes_loader.WindowsLibraryLoader()
    assert added == []


class FakeLibrary:
    """Record how ctypes.CDLL or ctypes.WinDLL was called, fail when asked"""

    def __init__(self, calls, failing_modes, kind):
        self.calls = calls
        self.failing_modes = failing_modes
        self.kind = kind

    def __call__(self, path, winmode=None):
        self.calls.append((self.kind, path, winmode))
        if winmode in self.failing_modes:
            msg = f"{self.kind} failed with mode {winmode}"
            raise OSError(msg)
        return f"{self.kind} handle"


@pytest.fixture
def fake_libraries(monkeypatch):
    """Replace ctypes.CDLL and ctypes.WinDLL, return the calls and failing modes"""
    calls = []
    failing_modes = set()
    monkeypatch.setattr(
        ctypes, "CDLL", FakeLibrary(calls, failing_modes, "CDLL"), raising=False
    )
    monkeypatch.setattr(
        ctypes, "WinDLL", FakeLibrary(calls, failing_modes, "WinDLL"), raising=False
    )
    return calls, failing_modes


@pytest.fixture
def dll_path(tmp_path):
    """Path of an existing file to load"""
    path = tmp_path / "grass_test.dll"
    path.write_text("")
    return os.fspath(path)


def test_windows_lookup_uses_default_mode_first(fake_libraries, dll_path):
    """Check that the default search of ctypes, without PATH, is used first"""
    calls, _ = fake_libraries
    lookup = ctypes_loader.WindowsLibraryLoader.Lookup(dll_path)
    assert calls == [("CDLL", dll_path, None), ("WinDLL", dll_path, None)]
    assert lookup.access == {"cdecl": "CDLL handle", "stdcall": "WinDLL handle"}


def test_windows_lookup_falls_back_to_path(fake_libraries, dll_path):
    """Check that the search on PATH is used when the default search fails"""
    calls, failing_modes = fake_libraries
    failing_modes.add(None)
    mode = ctypes_loader.LOAD_WITH_ALTERED_SEARCH_PATH
    lookup = ctypes_loader.WindowsLibraryLoader.Lookup(dll_path)
    assert calls == [
        ("CDLL", dll_path, None),
        ("CDLL", dll_path, mode),
        ("WinDLL", dll_path, mode),
    ]
    assert lookup.access == {"cdecl": "CDLL handle", "stdcall": "WinDLL handle"}


def test_windows_lookup_reports_both_errors(fake_libraries, dll_path):
    """Check that the error tells why the load failed with and without PATH"""
    _, failing_modes = fake_libraries
    mode = ctypes_loader.LOAD_WITH_ALTERED_SEARCH_PATH
    failing_modes.update([None, mode])
    expected = (
        f"CDLL failed with mode None (with dependencies from PATH: "
        f"CDLL failed with mode {mode})"
    )
    with pytest.raises(OSError, match=f"^{re.escape(expected)}$"):
        ctypes_loader.WindowsLibraryLoader.Lookup(dll_path)


def test_windows_lookup_skips_path_for_missing_file(fake_libraries, tmp_path):
    """Check that a file which does not exist is not tried again with PATH"""
    calls, failing_modes = fake_libraries
    failing_modes.add(None)
    path = os.fspath(tmp_path / "missing.dll")
    with pytest.raises(OSError, match="CDLL failed with mode None"):
        ctypes_loader.WindowsLibraryLoader.Lookup(path)
    assert calls == [("CDLL", path, None)]
