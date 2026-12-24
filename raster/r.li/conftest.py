# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fixtures for tests of r.li tools"""

import os
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def rli_config(tmp_path_factory):
    """Environment for a session and the r.li configuration directory it leads to

    The r.li tools read configuration files from the directory and write text
    results to its output subdirectory. The directory is where G_config_path()
    points when GRASS_CONFIG_DIR is set as in the returned environment.
    """
    base = tmp_path_factory.mktemp("rli_config")
    env = os.environ.copy()
    env["GRASS_CONFIG_DIR"] = str(base)
    if sys.platform == "win32":
        config_directory = base / "GRASS8"
    elif sys.platform == "darwin":
        config_directory = base / "Library" / "GRASS8"
    else:
        config_directory = base / ".grass8"
    directory = config_directory / "r.li"
    directory.mkdir(parents=True)
    return SimpleNamespace(env=env, directory=directory)
