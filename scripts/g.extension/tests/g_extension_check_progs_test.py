# SPDX-License-Identifier: GPL-2.0-or-later
"""Test the check for the programs which get and build addons"""

import importlib.util
import sys
from pathlib import Path

import pytest

import grass.script as gs
from grass.exceptions import ScriptError


@pytest.fixture(scope="module")
def g_extension():
    """The g.extension script imported as a module"""
    path = Path(__file__).parents[1] / "g.extension.py"
    spec = importlib.util.spec_from_file_location("g_extension", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_programs(g_extension, monkeypatch, cmake_build, missing=()):
    """Run the check and return the programs it asked for

    The build system of GRASS and the presence of the programs are replaced,
    so the test does not depend on how GRASS and the machine are set up.
    """
    checked = []

    def find_program(prog, *args, **kwargs):
        checked.append(prog)
        return prog not in missing

    monkeypatch.setattr(gs, "find_program", find_program)
    monkeypatch.setattr(
        g_extension.RuntimePaths, "is_cmake_build", property(lambda self: cmake_build)
    )
    monkeypatch.setattr(g_extension, "MAKE", "make")
    g_extension.check_progs()
    return checked


@pytest.mark.parametrize(
    ("cmake_build", "expected"),
    [(True, {"cmake", "git"}), (False, {"make", "git"})],
)
def test_programs_checked(g_extension, monkeypatch, cmake_build, expected):
    """The current list of checked programs, which has no compiler in it"""
    assert set(checked_programs(g_extension, monkeypatch, cmake_build)) == expected


@pytest.mark.parametrize(("cmake_build", "missing"), [(True, "cmake"), (False, "make")])
def test_missing_program(g_extension, monkeypatch, cmake_build, missing):
    """A missing program ends with a message naming it"""
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match=f"'{missing}' required"):
            checked_programs(g_extension, monkeypatch, cmake_build, missing=[missing])
    finally:
        gs.set_raise_on_error(previous)


def run_main(g_extension, monkeypatch, url, operation="add", flags="", missing=()):
    """Run main() and return the programs it checked and the steps it took

    The functions which main() calls after the check (cloning, listing,
    installing, removing) are replaced, so the test needs neither network nor
    a build. The replaced functions are those main() calls now, so the tests
    follow its structure. Programs are checked as with an Autotools build of
    GRASS.
    """
    checked = []

    def find_program(prog, *args, **kwargs):
        checked.append(prog)
        return prog not in missing

    monkeypatch.setattr(gs, "find_program", find_program)
    monkeypatch.setattr(
        g_extension.RuntimePaths, "is_cmake_build", property(lambda self: False)
    )
    monkeypatch.setattr(g_extension, "MAKE", "make")
    monkeypatch.setattr(g_extension, "VERSION", ["8", "6", "0"], raising=False)
    monkeypatch.setattr(
        g_extension,
        "options",
        {
            "extension": "g.example",
            "operation": operation,
            "url": url,
            "branch": "",
            "proxy": "",
            "prefix": "",
        },
        raising=False,
    )
    monkeypatch.setattr(
        g_extension,
        "flags",
        {flag: flag in flags for flag in "acdfgilost"},
        raising=False,
    )
    monkeypatch.setattr(
        g_extension, "resolve_install_prefix", lambda path, to_system: path
    )
    monkeypatch.setattr(g_extension, "validate_url", lambda url: True)
    monkeypatch.setattr(g_extension, "get_version_branch", lambda version: "grass8")
    steps = []
    for name in (
        "check_dirs",
        "get_addons_paths",
        "list_available_extensions",
        "install_extension",
        "remove_extension",
    ):
        monkeypatch.setattr(
            g_extension, name, lambda *args, name=name, **kwargs: steps.append(name)
        )
    g_extension.main()
    return set(checked), steps


@pytest.fixture
def sources(tmp_path):
    """Local sources of an addon, and URLs of remote ones, by source type"""
    (tmp_path / "g.example").mkdir()
    (tmp_path / "g.example.zip").touch()
    (tmp_path / "g.example.tar.gz").touch()
    return {
        "official": "",
        "remote": "https://example.com/g.example.zip",
        "dir": str(tmp_path / "g.example"),
        "zip": str(tmp_path / "g.example.zip"),
        "tar": str(tmp_path / "g.example.tar.gz"),
    }


@pytest.mark.skipif(sys.platform == "win32", reason="Nothing is checked on Windows")
@pytest.mark.parametrize(
    ("source", "operation", "flags", "expected"),
    [
        pytest.param("official", "add", "", {"make", "git"}, id="official"),
        pytest.param("dir", "add", "o", {"make", "git"}, id="fork"),
        pytest.param("remote", "add", "", {"make", "git"}, id="remote"),
        pytest.param("dir", "add", "", {"make"}, id="dir"),
        pytest.param("zip", "add", "", {"make"}, id="zip"),
        pytest.param("tar", "add", "", {"make"}, id="tar"),
        pytest.param("official", "add", "l", {"git"}, id="list-official"),
        pytest.param("dir", "add", "lo", {"git"}, id="list-fork"),
        pytest.param("remote", "add", "l", set(), id="list-remote"),
        pytest.param("dir", "add", "l", set(), id="list-dir"),
        pytest.param("official", "remove", "", set(), id="remove"),
    ],
)
def test_programs_checked_by_source(
    g_extension, monkeypatch, sources, source, operation, flags, expected
):
    """git is checked unless the source is local, make only for installing"""
    checked, _steps = run_main(
        g_extension, monkeypatch, sources[source], operation=operation, flags=flags
    )
    assert checked == expected


@pytest.mark.skipif(sys.platform == "win32", reason="Nothing is checked on Windows")
def test_local_directory_without_git(g_extension, monkeypatch, sources):
    """An addon in a local directory is installed when git is missing"""
    _checked, steps = run_main(
        g_extension, monkeypatch, sources["dir"], missing=["git"]
    )
    assert "install_extension" in steps


@pytest.mark.skipif(sys.platform == "win32", reason="Nothing is checked on Windows")
def test_official_without_git(g_extension, monkeypatch, sources):
    """The official repository needs git, and nothing is cloned without it"""
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match="'git' required"):
            run_main(g_extension, monkeypatch, sources["official"], missing=["git"])
    finally:
        gs.set_raise_on_error(previous)
