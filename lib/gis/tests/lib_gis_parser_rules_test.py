# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of rules for options and flags in the parser"""

import pytest

from grass.tools import ToolError, Tools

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


@pytest.mark.parametrize("name", ["one", "-a"])
@pytest.mark.parametrize(
    "rule_type", ["exclusive", "requires", "requires_all", "excludes", "collective"]
)
def test_rule_with_one_name(tools, tmp_path, rule_type, name):
    """Check that a rule without other names is ignored with a warning"""
    script = write_script(tmp_path / "script.py", [f"{rule_type}: {name}"])
    # The call ends with an error if the rule is not ignored.
    result = tools.call_cmd(["g.parser", "-s", str(script), "one=1", "-a"])
    # The rule types are written as in the XML interface description.
    rule_type = rule_type.replace("_", "-")
    assert (
        f"Rule '{rule_type}' with only one option or flag <{name}> has no effect"
    ) in " ".join(result.stderr.split())  # Long messages are wrapped.


def test_rule_with_one_unknown_name(tools, tmp_path):
    """Check that a rule with only a name which does not exist is ignored"""
    script = write_script(tmp_path / "script.py", ["requires: three"])
    result = tools.call_cmd(["g.parser", "-s", str(script), "one=1"])
    assert 'Unknown option "three" in rule' in result.stderr
    assert "has no effect" not in result.stderr


@pytest.mark.parametrize(
    "argument", ["--help", "--interface-description", "--md-description", "--json"]
)
def test_warning_not_in_output(xy_session_for_module, tmp_path, argument):
    """Check that the warning is only in stderr and the rule is not in stdout"""
    # A result is needed also for --help which has no stdout.
    tools = Tools(session=xy_session_for_module, consistent_return_value=True)
    script = tmp_path / "script.py"
    # The option is given only for JSON because the others need to be the first.
    arguments = [argument, "one=1"] if argument == "--json" else [argument]
    command = ["g.parser", str(script), *arguments]
    write_script(script, [])
    without_rule = tools.call_cmd(command)
    write_script(script, ["requires: one"])
    with_rule = tools.call_cmd(command)
    assert with_rule.stdout == without_rule.stdout
    assert "has no effect" not in without_rule.stderr
    assert "has no effect" in with_rule.stderr


def test_required_with_one_name(tools, tmp_path):
    """Check that one option can be required by a rule"""
    script = write_script(tmp_path / "script.py", ["required: one"])
    result = tools.call_cmd(["g.parser", "-s", str(script), "one=1"])
    assert "has no effect" not in result.stderr
    with pytest.raises(ToolError, match="options is required: <one>"):
        tools.call_cmd(["g.parser", "-s", str(script), "two=1"])
