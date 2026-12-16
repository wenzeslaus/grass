# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later
"""Test building an addon with CMake against the installed GRASS"""

import os
import shutil
import subprocess
import sys

import pytest

import grass.script as gs
from grass.app.runtime import RuntimePaths

TOOL_SOURCE = """\
#!/usr/bin/env python3

# %module
# % description: Tests import of a module installed to etc.
# % keyword: general
# %end

import grass.script as gs

gs.utils.set_path(modulename="{name}")

from {module} import run  # noqa: E402

if __name__ == "__main__":
    gs.parser()
    run()
"""

CMAKELISTS = """\
cmake_minimum_required(VERSION 3.22)

project({name} LANGUAGES NONE)

include(build_addon)

add_files_to_etc_dir(${{PROJECT_NAME}} FILES {module}.py)

build_addon(${{PROJECT_NAME}} SOURCES {name}.py DOCFILES {name}.md {name}.html)
"""

runtime_paths = RuntimePaths()


@pytest.mark.skipif(not runtime_paths.is_cmake_build, reason="Needs a CMake build")
@pytest.mark.skipif(not shutil.which("cmake"), reason="Needs cmake")
def test_docs_import_module_from_etc(tmp_path):
    """Test that a script finds its module in etc when docs are generated

    The build directory is outside of the source directory and its path does
    not contain the tool name, so only the build can tell the script where
    the module is.
    """
    name = "g.test.etcmodule"
    module = "test_etc_module"
    source = tmp_path / "source"
    source.mkdir()
    (source / f"{name}.py").write_text(TOOL_SOURCE.format(name=name, module=module))
    (source / f"{module}.py").write_text("def run():\n    pass\n")
    (source / f"{name}.md").write_text("## DESCRIPTION\n\nThis is a test tool.\n")
    (source / f"{name}.html").write_text(
        "<h2>DESCRIPTION</h2>\n\nThis is a test tool.\n"
    )
    (source / "CMakeLists.txt").write_text(CMAKELISTS.format(name=name, module=module))
    build = tmp_path / "build"
    prefix_path = runtime_paths.grass_cmake_config_dir
    if runtime_paths.grass_cmake_prefix_path:
        prefix_path += f";{runtime_paths.grass_cmake_prefix_path}"

    project = tmp_path / "project"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        for command in (
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(build),
                f"-DCMAKE_PREFIX_PATH={prefix_path}",
                f"-DCMAKE_MODULE_PATH={runtime_paths.grass_cmake_module_dir}",
                f"-DPython3_EXECUTABLE={sys.executable}",
            ],
            ["cmake", "--build", str(build)],
        ):
            result = subprocess.run(
                command, env=session.env, capture_output=True, text=True, check=False
            )
            assert result.returncode == 0, result.stdout + result.stderr

    docs = build / "output" / "docs"
    assert (docs / "mkdocs" / "source" / f"{name}.md").exists()
    assert (docs / "html" / f"{name}.html").exists()
