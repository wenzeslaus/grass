"""Test getting the precompiled addons for MS-Windows

The functions under test build and check URLs and install from a ZIP, none of
which needs MS-Windows, so the test runs on every platform against a local
HTTP server, a file:// URL, and local ZIP files.
"""

import functools
import http.server
import importlib.util
import os
import threading
import zipfile
from pathlib import Path

import pytest

import grass.script as gs
from grass.exceptions import ScriptError

VERSION = "8.6.0dev"
PLATFORM = "osgeo4w-x86_64"

# Base directory on the server and the directory with the files under it
# for each supported layout.
LAYOUTS = {
    "platform": f"platform/{PLATFORM}/{VERSION}",
    "version": f"version/{VERSION}",
    "files": "files",
}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session mirrored into os.environ, which the messages of the script use

    The mirroring goes through monkeypatch, so the environment is restored
    for the tests which run after this module.
    """
    tmp_path = tmp_path_factory.mktemp("g_extension_addon_server")
    gs.create_project(tmp_path / "test")
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        gs.setup.init(tmp_path / "test", env=os.environ.copy()) as session,
    ):
        for key, value in session.env.items():
            if os.environ.get(key) != value:
                monkeypatch.setenv(key, value)
        yield session


@pytest.fixture(scope="module")
def g_extension(session):
    """The g.extension script imported as a module for a GRASS 8.6 dev build"""
    path = Path(__file__).parents[1] / "g.extension.py"
    spec = importlib.util.spec_from_file_location("g_extension", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.VERSION = VERSION.split(".")
    module.BUILD_PLATFORM = "x86_64-w64-mingw32"
    return module


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serve the files, but answer 503 under /down/ as an overloaded server"""

    def do_GET(self):
        if self.path.startswith("/down/"):
            self.send_error(503)
            return
        super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module", params=["http", "file"])
def server(request, tmp_path_factory):
    """URL of a server with the three supported layouts, over HTTP or file://"""
    root = tmp_path_factory.mktemp("addon_server")
    for directory in LAYOUTS.values():
        (root / directory).mkdir(parents=True)
        (root / directory / "modules.xml").write_text("<addons/>")
        (root / directory / "r.tpi.zip").write_bytes(b"")
    if request.param == "file":
        yield root.as_uri()
        return
    handler = functools.partial(Handler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    # The requests must not go to a proxy from the environment of the machine.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize(("base", "directory"), LAYOUTS.items())
def test_layouts(g_extension, server, monkeypatch, base, directory):
    """Each layout is found with and without a trailing slash in the base"""
    for suffix in ["", "/"]:
        monkeypatch.setenv("GRASS_ADDONS_BASE_URL", f"{server}/{base}{suffix}")
        assert g_extension.windows_addons_directory() == f"{server}/{directory}"


def test_zip_source(g_extension, server):
    """The ZIP in the chosen directory is a source, a missing one is an error"""
    directory = f"{server}/{LAYOUTS['version']}"
    source, url = g_extension.resolve_source_code(url=f"{directory}/r.tpi.zip")
    if server.startswith("http"):
        assert (source, url) == ("remote_zip", f"{directory}/r.tpi.zip")
    else:
        assert source == "zip"
        assert Path(url).is_file()
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match="Cannot open URL") as error:
            g_extension.resolve_source_code(url=f"{directory}/r.missing.zip")
    finally:
        gs.set_raise_on_error(previous)
    assert f"{directory}/r.missing.zip" in str(error.value)


def test_no_listing(g_extension, server, monkeypatch):
    """A base without the list in any layout ends with an error naming the URLs"""
    monkeypatch.setenv("GRASS_ADDONS_BASE_URL", f"{server}/missing")
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match=r"modules\.xml") as error:
            g_extension.windows_addons_directory()
    finally:
        gs.set_raise_on_error(previous)
    for directory in [f"{PLATFORM}/{VERSION}", VERSION, ""]:
        url = f"{server}/missing/{directory}".rstrip("/") + "/modules.xml"
        assert url in str(error.value)
        if server.startswith("http"):
            assert f"{url} (HTTP Error 404" in str(error.value)


def test_server_failure(g_extension, server, monkeypatch):
    """An HTTP error other than a missing file is not taken for a missing file"""
    if not server.startswith("http"):
        pytest.skip("only an HTTP server has status codes")
    monkeypatch.setenv("GRASS_ADDONS_BASE_URL", f"{server}/down")
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match="Cannot open URL") as error:
            g_extension.windows_addons_directory()
    finally:
        gs.set_raise_on_error(previous)
    assert f"{server}/down/{PLATFORM}/{VERSION}/modules.xml" in str(error.value)
    assert "HTTP Error 503" in str(error.value)


def test_file_url_with_host(g_extension, monkeypatch):
    """A file:// URL with a host (two slashes) is reported, not probed"""
    for url in ["file://D:/grass-addons", "file://server/share"]:
        monkeypatch.setenv("GRASS_ADDONS_BASE_URL", url)
        previous = gs.set_raise_on_error(True)
        try:
            with pytest.raises(ScriptError, match="file:///D:/"):
                g_extension.windows_addons_directory()
        finally:
            gs.set_raise_on_error(previous)


def test_base_url_without_scheme(g_extension, monkeypatch):
    """A base URL without a scheme is reported, not probed"""
    monkeypatch.setenv("GRASS_ADDONS_BASE_URL", "addons.example.org/addons")
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match="https://"):
            g_extension.windows_addons_directory()
    finally:
        gs.set_raise_on_error(previous)


def test_default_server(g_extension, monkeypatch):
    """Without a setting, the project server directory is used without a request"""
    monkeypatch.delenv("GRASS_ADDONS_BASE_URL", raising=False)
    monkeypatch.setattr(gs, "gisenv", lambda *args, **kwargs: {})
    assert (
        g_extension.windows_addons_directory()
        == f"https://grass.osgeo.org/addons/grass8/binaries/{PLATFORM}/{VERSION}"
    )


def write_zip(path, files):
    """Write a ZIP with the given directories (ending in /) and files"""
    with zipfile.ZipFile(path, "w") as archive:
        for name in files:
            archive.writestr(name, "" if name.endswith("/") else f"# {name}\n")


@pytest.fixture
def install_win(g_extension, tmp_path, monkeypatch):
    """Call install_extension_win with a temporary prefix and directory"""
    prefix = tmp_path / "addons"
    prefix.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    # The function changes the current directory to its temporary directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(g_extension, "TMPDIR", str(work), raising=False)

    def install(name, zip_path):
        monkeypatch.setattr(
            g_extension,
            "options",
            {"extension": name, "prefix": str(prefix)},
            raising=False,
        )
        return g_extension.install_extension_win(name, url=str(zip_path))

    return install, prefix


def test_zip_with_directories_only(install_win, tmp_path):
    """A ZIP with only directories (a build without files) is an error"""
    install, prefix = install_win
    zip_path = tmp_path / "r.empty.zip"
    write_zip(
        zip_path, ["bin/", "docs/", "docs/html/", "docs/man/", "docs/man/man1/", "etc/"]
    )
    previous = gs.set_raise_on_error(True)
    try:
        with pytest.raises(ScriptError, match="<r.empty> contains no files"):
            install("r.empty", zip_path)
    finally:
        gs.set_raise_on_error(previous)
    assert not any(prefix.iterdir())


def test_zip_with_files(install_win, tmp_path):
    """A ZIP in the layout of the project server is installed"""
    install, prefix = install_win
    zip_path = tmp_path / "r.full.zip"
    write_zip(
        zip_path,
        [
            "bin/",
            "bin/r.full.bat",
            "docs/html/r.full.html",
            "etc/",
            "scripts/r.full.py",
        ],
    )
    code, modules, files = install("r.full", zip_path)
    assert {Path(file).name for file in files} == {
        "r.full.bat",
        "r.full.html",
        "r.full.py",
    }
    assert code == 0
    assert modules == {"r.full"}
    assert (prefix / "scripts" / "r.full.py").is_file()


def test_zip_with_files_only_in_etc(install_win, tmp_path):
    """A GUI addon with files only under etc is installed"""
    install, prefix = install_win
    zip_path = tmp_path / "wx.gui.zip"
    write_zip(zip_path, ["bin/", "docs/", "docs/html/", "etc/", "etc/wxpython/gui.py"])
    code, modules, files = install("wx.gui", zip_path)
    assert code == 0
    assert modules == set()
    assert (prefix / "etc" / "wxpython" / "gui.py").is_file()
