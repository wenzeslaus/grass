# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of --md-description CLI"""

import ast
import json
import keyword
import shlex
import subprocess
import sys

import pytest

TABS = [
    '=== "Command line"',
    '=== "Python (grass.tools)"',
    '=== "Python (grass.script)"',
]


def get_examples(text):
    """Return code of the example from each interface tab in the order of TABS"""
    usage = text.split("\n## Parameters\n")[0]
    examples = []
    for tab in TABS:
        example = usage.split(tab)[1].split("Example:")[1]
        code = example.split("```")[1]
        # The first line is the language of the code block.
        lines = code.splitlines()[1:]
        examples.append("\n".join(line.removeprefix("    ") for line in lines).strip())
    return examples


def get_python_parameters(code):
    """Return keyword arguments of the tool call which is the last statement"""
    call = ast.parse(code).body[-1].value
    return {item.arg: ast.literal_eval(item.value) for item in call.keywords}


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


def test_python_examples_have_import(r_univar_md):
    """Check that each Python example starts with the import it needs"""
    unused, tools_example, script_example = get_examples(r_univar_md)
    assert tools_example.startswith(
        "from grass.tools import Tools\n\ntools = Tools()\ntools.r_univar("
    )
    assert script_example.startswith("import grass.script as gs\n\ngs.")


def test_command_line_example_quotes_space(tools):
    """Check that a value with a space is one quoted argument in a shell"""
    text = tools.call_cmd(["v.db.addcolumn", "--md-description"]).text
    example = get_examples(text)[0]
    assert "columns=name type" in shlex.split(example)
    assert 'columns="name type"' in example


@pytest.mark.parametrize(
    ("tool", "parameter", "value"),
    [
        ("r.viewshed", "coordinates", (0.0, 0.0)),
        ("r.rescale", "to", (0, 0)),
        # The option is also multiple, i.e., it accepts several tuples.
        ("m.measure", "coordinates", (0.0, 0.0)),
        ("d.geodesic", "coordinates", (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_examples_have_all_tuple_items(tools, tool, parameter, value):
    """Check that a tuple has all its items in the form each interface accepts"""
    text = tools.call_cmd([tool, "--md-description"]).text
    cli_example, *python_examples = get_examples(text)
    cli_value = ",".join(str(item) for item in value)
    assert f"{parameter}={cli_value}" in shlex.split(cli_example)
    for example in python_examples:
        # Compare the text to distinguish integers from floats.
        assert repr(get_python_parameters(example)[parameter]) == repr(value)


def test_examples_with_default_values(tools, tmp_path):
    """Check default values with several numbers and with special characters"""
    # The defaults of existing tools with such values depend on the build
    # (m.nviz.image) or on the session (db.login).
    script = tmp_path / "test.defaults.py"
    script.write_text(
        "# %module\n"
        "# % description: Test tool\n"
        "# %end\n"
        "# %option\n"
        "# % key: size\n"
        "# % type: integer\n"
        "# % key_desc: width,height\n"
        "# % required: yes\n"
        "# % answer: 640,480\n"
        "# %end\n"
        "# %option\n"
        "# % key: levels\n"
        "# % type: integer\n"
        "# % multiple: yes\n"
        "# % required: yes\n"
        "# % answer: 1,2,3\n"
        "# %end\n"
        "# %option\n"
        "# % key: database\n"
        "# % type: string\n"
        "# % required: yes\n"
        "# % answer: $GISDBASE/sqlite.db\n"
        "# %end\n"
        "# %option\n"
        "# % key: title\n"
        "# % type: string\n"
        "# % required: yes\n"
        "# % answer: It's $5\n"
        "# %end\n"
    )
    text = tools.call_cmd(["g.parser", str(script), "--md-description"]).text
    cli_example, *python_examples = get_examples(text)
    assert " database='$GISDBASE/sqlite.db' " in cli_example
    parameters = {
        "size": "640,480",
        "levels": "1,2,3",
        "database": "$GISDBASE/sqlite.db",
        "title": "It's $5",
    }
    assert shlex.split(cli_example)[1:] == [
        f"{key}={value}" for key, value in parameters.items()
    ]
    for example in python_examples:
        assert get_python_parameters(example) == parameters


def test_python_keyword_has_underscore(tools):
    """Check option named as a Python keyword in each place of each interface"""
    text = tools.call_cmd(["v.distance", "--md-description"]).text
    usage, parameters = text.split("\n## Parameters\n")
    # The part before the first tab is empty or common to all interfaces.
    cli_usage, *python_usages = usage.split("\n=== ")[1:]
    cli_parameters, *python_parameters = parameters.split("\n=== ")[1:]
    assert "**from**=" in cli_usage
    assert " from=name " in cli_usage
    assert "**from**=" in cli_parameters
    assert "**from_**" not in cli_usage + cli_parameters
    for part in python_usages:
        assert "**from_**," in part
        assert 'from_="name"' in part
        assert "**from**" not in part
    for part in python_parameters:
        assert "**from_** : " in part
        assert "**from**" not in part


@pytest.mark.parametrize(
    ("tool", "parameter"),
    [
        ("v.distance", "from_"),
        ("r.smooth.edgepreserve", "lambda_"),
        ("r3.gwflow", "yield_"),
    ],
)
def test_python_examples_with_keyword_parse(tools, tool, parameter):
    """Check that Python can parse examples with an option named as a keyword"""
    text = tools.call_cmd([tool, "--md-description"]).text
    for example in get_examples(text)[1:]:
        assert parameter in get_python_parameters(example)


def test_python_examples_with_all_keywords(tools, tmp_path):
    """Check that the parser knows all keywords of the current Python version"""
    names = [name for name in keyword.kwlist if name.islower()]
    script = tmp_path / "test.keywords.py"
    options = "".join(
        f"# %option\n# % key: {name}\n# % type: string\n# % required: yes\n# %end\n"
        for name in names
    )
    script.write_text(f"# %module\n# % description: Test tool\n# %end\n{options}")
    text = tools.call_cmd(["g.parser", str(script), "--md-description"]).text
    for example in get_examples(text)[1:]:
        assert list(get_python_parameters(example)) == [f"{name}_" for name in names]


def get_parameter_lists(text):
    """Return the list of parameters from each interface tab in the order of TABS"""
    parameters = text.split("\n## Parameters\n")[1]
    # The part before the first tab is empty.
    tabs = parameters.split("\n=== ")[1:]
    tabs = [tab.split("\n\n", maxsplit=1)[1] for tab in tabs]
    # In one of the tabs, the list is followed by a description of the result.
    return [tab.split("\n    Returns:\n")[0].rstrip("\n") for tab in tabs]


@pytest.fixture(scope="module")
def parameter_lists(tools, tmp_path_factory):
    """Lists of parameters of a tool which uses all parts of a description"""
    script = tmp_path_factory.mktemp("parameters") / "test.parameters.py"
    script.write_text(
        "# %module\n"
        "# % description: Test tool\n"
        "# %end\n"
        "# %option\n"
        "# % key: method\n"
        "# % type: string\n"
        "# % required: yes\n"
        "# % label: Method to use\n"
        "# % description: Fast is less precise\n"
        "# % options: fast,slow\n"
        "# % descriptions: fast;Fast method;slow;Slow method\n"
        "# % answer: slow\n"
        "# %end\n"
        "# %flag\n"
        "# % key: a\n"
        "# % label: Align region\n"
        "# % description: Uses the input map\n"
        "# %end\n"
    )
    text = tools.call_cmd(["g.parser", str(script), "--md-description"]).text
    return get_parameter_lists(text)


def test_option_is_list_item(parameter_lists):
    """Check that an option is a list item with a nested list of its values"""
    description = (
        "      Method to use  \n"
        "      Fast is less precise  \n"
        "      Allowed values: *fast, slow*  \n"
        "      Default: *slow*\n"
        "        - **fast**: Fast method\n"
        "        - **slow**: Slow method\n"
        "    - "
    )
    cli, *python = parameter_lists
    assert cli.startswith(f"    - **method**=*string* **[required]**  \n{description}")
    for item in python:
        assert item.startswith(f"    - **method** : str, *required*  \n{description}")


def test_flag_is_list_item(parameter_lists):
    """Check that a flag is a list item, nested under the flags in Python"""
    cli, *python = parameter_lists
    assert (
        "\n    - **-a**  \n      Align region  \n      Uses the input map\n    - "
        in cli
    )
    for item in python:
        assert (
            "\n    - **flags** : str, *optional*  \n"
            "      Allowed values: *a*\n"
            "        - **a**  \n"
            "          Align region  \n"
            "          Uses the input map\n"
            "    - "
        ) in item


def test_value_has_thumbnail(tools):
    """Check that a thumbnail is in the list item of the value it shows"""
    text = tools.call_cmd(["r.colors", "--md-description"]).text
    for item in get_parameter_lists(text):
        assert "\n        - ![viridis](colortables/viridis.png) **viridis**: " in item


@pytest.mark.parametrize(
    "tool",
    [
        "r.slope.aspect",
        "v.import",
        # Descriptions with a line break followed by tabs
        "v.out.ogr",
        # Descriptions with a line break at the end
        "r.solute.transport",
    ],
)
def test_parameters_are_one_list(tools, tool):
    """Check that there are no entities, empty lines, or lines outside of items"""
    text = tools.call_cmd([tool, "--md-description"]).text
    assert "&nbsp;" not in text
    parameter_lists = get_parameter_lists(text)
    assert len(parameter_lists) == len(TABS)
    for item in parameter_lists:
        for line in item.splitlines():
            assert line.strip()
            assert line.startswith(("    - **", "      "))


# Prints the description of a tool with one option for each pair of a label and
# a description. An interface in a script cannot have a line break in a text.
DESCRIPTION_SCRIPT = """
import json
import sys
from ctypes import POINTER, c_char, cast, create_string_buffer

from grass.lib.gis import (
    G_define_module,
    G_define_option,
    G_parser,
    G_set_program_name,
    TYPE_STRING,
    String,
)

# C keeps only pointers to the texts, so Python needs to keep the texts.
texts = []


def to_c(text):
    if text is None:
        return String(None)
    texts.append(text.encode())
    return String(texts[-1])


G_set_program_name(b"test.descriptions")
G_define_module().contents.description = to_c("Test tool")
for i, (label, description) in enumerate(json.loads(sys.argv[1])):
    option = G_define_option().contents
    option.key = to_c(f"option{i}")
    option.type = TYPE_STRING
    option.label = to_c(label)
    option.description = to_c(description)
arguments = [
    cast(create_string_buffer(item), POINTER(c_char))
    for item in (b"test.descriptions", b"--md-description")
]
G_parser(2, (POINTER(c_char) * 3)(*arguments, None))
"""


def test_descriptions_with_blank_lines(xy_session_for_module):
    """Check that lines without text are left out because they end a list"""
    cases = [
        (("", ""), []),
        ((None, " \n"), []),
        (("Label", ""), ["Label"]),
        (("Label", None), ["Label"]),
        (("", "Description"), ["Description"]),
        ((None, "\nFirst"), ["First"]),
        ((None, "First\n"), ["First"]),
        ((None, "First\n\nSecond"), ["First", "Second"]),
        ((None, "First\n \t\nSecond"), ["First", "Second"]),
        ((None, "\n \nFirst"), ["First"]),
        ((None, "First:\n\t\tSecond"), ["First:", "Second"]),
        ((None, "First\tsecond"), ["First second"]),
    ]
    result = subprocess.run(
        [sys.executable, "-c", DESCRIPTION_SCRIPT, json.dumps([c[0] for c in cases])],
        env=xy_session_for_module.env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli, *python = get_parameter_lists(result.stdout)
    # The options are followed by flags which all tools have.
    items = cli.split("\n    - ")[: len(cases)]
    for (_texts, lines), item in zip(cases, items, strict=True):
        assert [line.strip() for line in item.split("  \n")][1:] == lines
    for item in [cli, *python]:
        for line in item.splitlines():
            assert line.strip()
            assert line.startswith(("    - **", "      "))
