# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of the check of alternative text of images in Markdown pages"""

import importlib.util
from pathlib import Path

import pytest

UTILS = Path(__file__).parents[1]
GOOD = "![Viewshed in yellow on shaded relief](r_viewshed.png)"
BAD = "![r.viewshed example](r_viewshed.png)"


@pytest.fixture(scope="module")
def checker():
    """Provide the script as a module"""
    spec = importlib.util.spec_from_file_location(
        "check_image_alt_text", UTILS / "check_image_alt_text.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(checker, tmp_path, monkeypatch, capsys):
    """Provide a function to run the script with a page and an allowlist"""
    monkeypatch.chdir(tmp_path)
    page = Path("raster/r.viewshed/r.viewshed.md")
    page.parent.mkdir(parents=True)
    allowlist = Path("allowlist.txt")

    def run_main(text, entries=(), *args):
        page.write_text(text, encoding="utf-8")
        allowlist.write_text(
            "".join(f"{entry}\n" for entry in entries), encoding="utf-8"
        )
        code = checker.main(["--allowlist", str(allowlist), *args, str(page)])
        return (
            code,
            capsys.readouterr().out,
            allowlist.read_text(encoding="utf-8").splitlines(),
        )

    return run_main


def categories(checker, text, path="raster/r.viewshed/r.viewshed.md"):
    """Get categories of all findings in the text"""
    return [finding.category for finding in checker.check_text(text, path)]


@pytest.mark.parametrize(
    ("image", "category"),
    [
        ("![](a.png)", "empty"),
        ("![ ](a.png)", "empty"),
        ("![-](a.png)", "empty"),
        ("![icon](icons/open.png)", "generic"),
        ("![Example image](a.png)", "generic"),
        ("![Figure 1:](a.png)", "generic"),
        ("![r.viewshed](a.png)", "tool-name"),
        ("![Example image: r3.flow](a.png)", "tool-name"),
        ("![*r.viewshed* `example`](a.png)", "tool-name"),
        ("![_r.viewshed_ example](a.png)", "tool-name"),
        ("![r.li.padsd formula](rlipadsd.png)", "tool-name"),
        ("![r_flow_line.png](r_flow_line.png)", "file-name"),
        ("![r flow line](images/r_flow_line.png)", "file-name"),
        ("![my.long.name](my.long.name.png)", "file-name"),
        ("![*r_flow_line*](r_flow_line.png)", "file-name"),
        ("![Elevation map](a.png)", "short"),
        ("![v.net.alloc example using time](a.png)", "short"),
        ("![Data catalog - screenshot](a.png)", "short"),
        ("![[SDF]](a.png)", "short"),
    ],
)
def test_bad_alt_text(checker, image, category):
    """Check that each kind of a bad text is found"""
    assert categories(checker, image) == [category]


@pytest.mark.parametrize("word", ["figure", "icon", "image", "plot", "screenshot"])
def test_generic_word_with_other_words(checker, word):
    """Check that generic words do not count as words, but are allowed"""
    assert categories(checker, f"![Slope map {word}](a.png)") == ["short"]
    assert categories(checker, f"![Classified slope map {word}](a.png)") == []


def test_page_name_is_tool_name(checker):
    """Check that a page which is not named as a tool counts as a tool name"""
    text = "![wxGUI example](a.png)"
    assert categories(checker, text, path="gui/wxGUI.md") == ["tool-name"]


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        "![Output of r.viewshed for one observer](a.png)",
        "![Slope [degrees] of the terrain](a.png)",
        # Names of buttons are short and similar to the names of the icons.
        "![Pan](icons/pan.png) *Pan*:",
        "![Zoom in](icons/zoom-in.png)",
        "![Zoom in](icons/zoom-in.png)\n*Zoom in*:\nInteractive zooming",
        r"\![](a.png)",
        "[r.viewshed](r.viewshed.md)",
    ],
)
def test_accepted_text(checker, text):
    """Check that there are no findings for right texts"""
    assert categories(checker, text) == []


@pytest.mark.parametrize(
    "caption",
    [
        "*Viewshed from a hill*",
        "*Viewshed from\na hill.*",
        "_Figure: Viewshed from a hill_",
        "*Figure 2: Viewshed from a [hill](hill.md)*",
        "*Fig.: Viewshed from a hill*",
        "*Viewshed from *a* hill*",
        "*Viewshed [from](from.md) a hill*",
        "*Viewshed from a hill in the north*",
        "*Viewshed from a hill, with the observer\nas a dot*",
        "Viewshed from a hill",
        "Viewshed from a hill (subset)",
    ],
)
def test_same_as_caption(checker, caption):
    """Check that the caption is found in the forms used in the pages"""
    text = f"![Viewshed from a hill](a.png)  \n{caption}\n\nText\n"
    assert categories(checker, text) == ["caption"]


@pytest.mark.parametrize(
    "following",
    [
        "  \n*Viewshed from a hillside*",
        "  \n*Viewshed from*",
        "  \n*Result of viewshed from a hill*",
        "",
        "\n",
        "\n\n*Viewshed from a hill*",
        " *Viewshed from a hill*",
    ],
)
def test_not_same_as_caption(checker, following):
    """Check that other captions and texts are not findings"""
    assert categories(checker, f"![Viewshed from a hill](a.png){following}") == []


def test_caption_of_images_in_row(checker):
    """Check that all images in a row are compared with their caption"""
    image = "![Viewshed from a hill](a.png)"
    caption = "*Viewshed from a hill*"
    assert categories(checker, f"{image} {GOOD}\n{caption}\n") == ["caption"]
    assert categories(checker, f"{image}\n{GOOD}\n{caption}\n") == ["caption"]
    assert categories(checker, f"{image}\n\n{GOOD}\n{caption}\n") == []


def test_caption_of_image_in_link(checker):
    """Check that the caption is found when the image is the text of a link"""
    link = "[![Viewshed from a hill](a.png)](https://example.com/a?b=c)"
    caption = "*Viewshed from a hill*"
    assert categories(checker, f"{link}\n{caption}") == ["caption"]
    assert categories(checker, f"{link} [{GOOD}](b.html)\n{caption}") == ["caption"]


def test_same_text_of_images(checker):
    """Check that a text of another image is not taken as a caption"""
    image = "![Viewshed from a hill](a.png)"
    assert categories(checker, f"{image}\n{image}\n") == []


def test_title(checker):
    """Check that a title is found with a right and with a bad text"""
    assert categories(checker, GOOD.replace(")", ' "Title")')) == ["title"]
    assert categories(checker, BAD.replace(")", " 'Title')")) == ["tool-name", "title"]


@pytest.mark.parametrize(
    "text",
    [
        "```markdown\n{}\n```\n",
        "~~~\n```\n{}\n~~~\n",
        "````\n```\n{}\n```\n{}\n````\n",
        "- Item\n\n    ```sh\n    {}\n    ```\n",
        "- ```\n  {}\n  ```\n",
        "Use `{}` here",
        "Use `` ` {} `` here",
        "Use `text\n{}` here",
    ],
)
def test_code_is_ignored(checker, text):
    """Check that only the image after the code is found"""
    text = text.replace("{}", BAD)
    assert categories(checker, text) == []
    lines = text.count("\n")
    findings = checker.check_text(f"{text}\n\n{BAD}\n", "page.md")
    assert [finding.line for finding in findings] == [lines + 3]


def test_unpaired_backtick(checker):
    """Check that a backtick does not start code which spans paragraphs"""
    assert categories(checker, f"A ` here\n\n{BAD}\n\nand ` there") == ["tool-name"]


def test_triple_backticks_on_one_line(checker):
    """Check that code on one line does not start a code block"""
    assert categories(checker, f"```code``` here\n{BAD}") == ["tool-name"]


def test_text_on_two_lines(checker):
    """Check that a text with a line break is reported on its first line"""
    (finding,) = checker.check_text("Text\n![r.viewshed\nexample](a.png)", "p.md")
    assert finding.line == 2
    assert finding.entry == "p.md: ![r.viewshed example](a.png)"


def test_report(run):
    """Check the output and the exit code"""
    code, output, unused = run(f"# Title\n\n{GOOD}\n{BAD}\n")
    assert code == 1
    assert output.splitlines()[0] == (
        "raster/r.viewshed/r.viewshed.md:4: "
        "Alternative text 'r.viewshed example' is only the name of the tool or page"
    )
    code, output, unused = run(f"{GOOD}\n")
    assert (code, output) == (0, "")


def test_allowlist(run):
    """Check that an entry is valid on any line, but only for the same image"""
    entries = [f"raster/r.viewshed/r.viewshed.md: {BAD}"]
    assert run(f"{BAD}\n", entries)[0] == 0
    assert run(f"New text\n\n{BAD}\n", entries)[0] == 0
    code, output, unused = run(f"{BAD}\n![dem](dem.png)\n", entries)
    assert code == 1
    assert "'dem'" in output
    assert "r.viewshed example" not in output


def test_allowlist_covers_copies(run):
    """Check that one entry is enough for copies of an image in a page"""
    entries = [f"raster/r.viewshed/r.viewshed.md: {BAD}"]
    assert run(f"{BAD}\n\n{BAD}\n", entries, "--remove-stale")[::2] == (0, entries)


def test_missing_allowlist(checker, tmp_path, monkeypatch, capsys):
    """Check the message when the script runs in a wrong directory"""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        checker.main(["page.md"])
    assert error.value.code == 2
    assert "run from the root directory of the repository" in capsys.readouterr().err


def test_stale_entry(run):
    """Check that entries which are not needed fail and can be removed"""
    Path("other.md").touch()
    page = "raster/r.viewshed/r.viewshed.md"
    kept = [f"other.md: {BAD}", f"{page}: {BAD}"]
    stale = [f"missing.md: {BAD}", f"{page}: ![dem](dem.png)"]
    entries = sorted(kept + stale)

    code, output, after = run(f"{BAD}\n", entries)
    assert code == 1
    for entry in stale:
        line = entries.index(entry) + 1
        assert (
            f"allowlist.txt:{line}: Entry which is not needed anymore: {entry}\n"
            in output
        )
    # The other page was not checked, so nothing can be said about its entry.
    assert "other.md" not in output
    assert after == entries

    code, output, after = run(f"{BAD}\n", entries, "--remove-stale")
    assert code == 1
    assert output.count("Removed entry") == len(stale)
    assert after == kept
    assert run(f"{BAD}\n", kept, "--remove-stale") == (0, "", kept)
