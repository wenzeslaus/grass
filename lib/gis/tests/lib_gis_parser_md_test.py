# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of --md-description CLI"""

import pytest

TABS = [
    '=== "Command line"',
    '=== "Python (grass.tools)"',
    '=== "Python (grass.script)"',
]

RULES_HEADING = "\n### Parameter rules\n\n"

# Rules as defined in a script and as listed in its Markdown description.
RULES = {
    "exclusive: one, two, -a": (
        "Options **one**, **two** and **-a** are mutually exclusive"
    ),
    "required: one, two, -a": (
        "At least one of the following options is required: **one**, **two** and **-a**"
    ),
    "requires: one, two": "Option **one** requires **two**",
    "requires: -a, one, two": (
        "Option **-a** requires at least one of **one** or **two**"
    ),
    "requires_all: one, -a": "Option **one** requires **-a**",
    "requires_all: one, two, -a": "Option **one** requires all of **two** and **-a**",
    "excludes: -a, one": "Options **-a** and **one** are mutually exclusive",
    "excludes: -a, one, two": (
        "Option **-a** is mutually exclusive with all of **one** and **two**"
    ),
    "collective: one, two": "Either all or none of **one** and **two** must be given",
}


def script_md(tools, path, rules):
    """Get Markdown description of a script with two options, a flag, and rules"""
    lines = ["%module", "% description: Test", "%end"]
    for key in ("one", "two"):
        lines += ["%option", f"% key: {key}", "% type: string", "%end"]
    lines += ["%flag", "% key: a", "% description: Test flag", "%end"]
    lines += ["%rules", *[f"% {rule}" for rule in rules], "%end"]
    path.write_text("".join(f"# {line}\n" for line in lines))
    return tools.call_cmd(["g.parser", str(path), "--md-description"]).text


@pytest.fixture(scope="module")
def rules_md(tools, tmp_path_factory):
    """Markdown description of a script with rules of all types"""
    return script_md(tools, tmp_path_factory.mktemp("rules") / "script.py", RULES)


@pytest.fixture(scope="module")
def r_univar_md(tools):
    """Markdown description of a tool with options, flags, and a format option"""
    return tools.call_cmd(["r.univar", "--md-description"]).text


def test_front_matter(r_univar_md):
    """Check the front matter and the page title"""
    lines = r_univar_md.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    keys = [line.split(":", maxsplit=1)[0] for line in lines[1:end]]
    assert keys[:3] == ["name", "description", "keywords"]
    assert lines[1] == "name: r.univar"
    assert lines[end + 2] == "# r.univar"


def test_interface_tabs(r_univar_md):
    """Check that each interface has a tab in the usage and in the parameters"""
    usage, parameters = r_univar_md.split("\n## Parameters\n")
    for part in (usage, parameters):
        positions = [part.index(tab) for tab in TABS]
        assert positions == sorted(positions)
        assert all(part.count(tab) == 1 for tab in TABS)


def test_rules_after_parameter_tabs(rules_md):
    """Check that the rules are listed once, after the tabs and outside of them"""
    assert rules_md.count(RULES_HEADING) == 1
    before, rules = rules_md.split(RULES_HEADING)
    parameters = before.split("\n## Parameters\n")[1]
    assert all(parameters.count(tab) == 1 for tab in TABS)
    # An indented line would belong to the last tab.
    assert all(line.startswith("- ") for line in rules.splitlines())


def test_rule_descriptions(rules_md):
    """Check that rules of all types are described in the order of definition"""
    rules = rules_md.split(RULES_HEADING)[1]
    assert rules.splitlines() == [f"- {text}" for text in RULES.values()]


def test_no_rules(r_univar_md):
    """Check that a tool without rules has no section for them"""
    assert "Parameter rules" not in r_univar_md
    # The indented content of the last tab is the end of the output.
    assert r_univar_md.rstrip().splitlines()[-1].startswith("    ")


def test_rule_with_one_name(tools, tmp_path):
    """Check that there is no section when the only rule has no effect"""
    text = script_md(tools, tmp_path / "script.py", ["requires: one"])
    assert "Parameter rules" not in text
