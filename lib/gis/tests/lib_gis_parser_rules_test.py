# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of rules for options and flags in the parser"""

import pytest

from grass.tools import ToolError

# Each rule as defined in a script, arguments which break it, and the error message.
RULES = [
    (
        "exclusive: one, two, -a",
        ["one=1", "-a"],
        "Options <one>, <two> and <-a> are mutually exclusive",
    ),
    (
        "required: one, two, -a",
        [],
        "At least one of the following options is required: <one>, <two> and <-a>",
    ),
    ("requires: one, two", ["one=1"], "Option <one> requires <two>"),
    (
        "requires: -a, one, two",
        ["-a"],
        "Option <-a> requires at least one of <one> or <two>",
    ),
    (
        "requires_all: one, two, -a",
        ["one=1", "-a"],
        "Option <one> requires all of <two> and <-a>",
    ),
    (
        "excludes: -a, one, two",
        ["-a", "two=1"],
        "Option <-a> is mutually exclusive with all of <one> and <two>",
    ),
    (
        "collective: one, two",
        ["two=1"],
        "Either all or none of <one> and <two> must be given",
    ),
]


def write_script(path, rules):
    """Write a tool interface with two options, a flag, and the given rules"""
    lines = ["%module", "% description: Test", "%end"]
    for key in ("one", "two"):
        lines += ["%option", f"% key: {key}", "% type: string", "%end"]
    lines += ["%flag", "% key: a", "% description: Test flag", "%end"]
    lines += ["%rules", *[f"% {rule}" for rule in rules], "%end"]
    path.write_text("".join(f"# {line}\n" for line in lines))
    return path


@pytest.mark.parametrize(
    ("rule", "arguments", "message"), RULES, ids=[rule for rule, _, _ in RULES]
)
def test_rule_error(tools, tmp_path, rule, arguments, message):
    """Check the error message for a broken rule"""
    script = write_script(tmp_path / "script.py", [rule])
    with pytest.raises(ToolError) as error:
        tools.call_cmd(["g.parser", "-s", str(script), *arguments])
    assert message in error.value.errors
