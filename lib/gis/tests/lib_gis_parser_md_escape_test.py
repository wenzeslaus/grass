# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of escaping in the output of --md-description"""

import re


def test_dollar_signs_escaped_outside_of_code(tools):
    """Check that a dollar sign is escaped in text, but not in code

    The database option of db.login is required and its default is the path in
    the database connection of the mapset, so the path with dollar signs is both
    in the parameters and in the examples of all three interfaces.
    """
    tools.db_connect(flags="c")
    text = tools.call_cmd(["db.login", "--md-description"]).text
    code_block = re.compile(r"^ *```.*?^ *```$", flags=re.DOTALL | re.MULTILINE)
    examples = code_block.findall(text)
    assert len(examples) == 3
    for example in examples:
        assert "$GISDBASE/$LOCATION_NAME/$MAPSET/sqlite/sqlite.db" in example
    text = code_block.sub("", text)
    assert r"\$GISDBASE/\$LOCATION_NAME/\$MAPSET/sqlite/sqlite.db" in text
    assert not re.search(r"(?<!\\)\$", text)
