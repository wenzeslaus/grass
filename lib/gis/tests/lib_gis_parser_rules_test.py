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
    ("requires_all: one, two", ["one=1"], "Option <one> requires <two>"),
    ("requires_all: -a, one", ["-a"], "Option <-a> requires <one>"),
    (
        "excludes: -a, one, two",
        ["-a", "two=1"],
        "Option <-a> is mutually exclusive with all of <one> and <two>",
    ),
    (
        "excludes: one, two",
        ["one=1", "two=1"],
        "Options <one> and <two> are mutually exclusive",
    ),
    (
        "excludes: -a, one",
        ["-a", "one=1"],
        "Options <-a> and <one> are mutually exclusive",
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


@pytest.mark.parametrize(
    "rule_type", ["exclusive", "requires", "requires_all", "excludes", "collective"]
)
def test_rule_with_one_name(tools, tmp_path, rule_type):
    """Check that a rule which relates an option to no other one has no effect"""
    script = write_script(tmp_path / "script.py", [f"{rule_type}: one"])
    tools.call_cmd(["g.parser", "-s", str(script), "one=1"])


def test_required_with_one_name(tools, tmp_path):
    """Check that one option can be required by a rule"""
    script = write_script(tmp_path / "script.py", ["required: one"])
    tools.call_cmd(["g.parser", "-s", str(script), "one=1"])
    with pytest.raises(ToolError, match="options is required: <one>"):
        tools.call_cmd(["g.parser", "-s", str(script), "two=1"])
