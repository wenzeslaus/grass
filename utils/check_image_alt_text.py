#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check the alternative text of images in Markdown pages.

The rule is in the section Images of doc/development/style_guide.md. The script
is used as a pre-commit hook which passes the names of the files to check.
Run it from the root directory of the repository, because the paths in the
allowlist are relative to it.

The allowlist contains images which do not follow the rule yet, one per line, as
"path: ![alternative text](source)". There are no line numbers, so the entries
stay valid when other parts of a page change. One entry covers all copies of the
same image with the same text in a page. An entry which does not match any
finding is an error, so that the list only shrinks. The hook uses --remove-stale
to remove such entries.

Only inline images, ![text](source), are checked. Images in fenced code blocks
and in inline code are ignored.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import NamedTuple

DEFAULT_ALLOWLIST = Path("utils/image_alt_text_allowlist.txt")
MIN_WORDS = 3

# Words which only say that there is an image.
GENERIC_WORDS = {
    "diagram",
    "example",
    "figure",
    "formula",
    "graph",
    "icon",
    "illustration",
    "image",
    "img",
    "photo",
    "picture",
    "plot",
    "screenshot",
}

TOOL_NAME = re.compile(r"(?:d|db|g|i|m|ps|r|r3|t|v)(?:\.[a-z0-9]+)+")
FENCE = re.compile(r"(?:\s|[-*+]\s)*(?P<fence>`{3,}(?!.*`)|~{3,})")
# Line break inside of a paragraph, i.e., the next line is not empty.
LINE_BREAK = r"\n(?![ \t]*\n)"
INLINE_CODE = re.compile(
    rf"(?<!`)(?P<ticks>`+)(?!`)(?:[^\n]|{LINE_BREAK})+?(?<!`)(?P=ticks)(?!`)"
)
IMAGE = re.compile(
    # Alternative text can contain paired brackets.
    rf"(?<!\\)!\[(?P<alt>(?:[^\[\]\n]|{LINE_BREAK}|\[[^\[\]]*\])*)\]"
    r"\((?P<source>[^\s)]*)(?:\s+(?P<title>\"[^\"]*\"|'[^']*'))?\)"
)
# An image can be the text of a link.
END_OF_LINK = r"(?:\]\([^)\n]*\))?"
NEXT_IMAGE = re.compile(rf"{END_OF_LINK}(?:[ \t]|{LINE_BREAK})*\[?{IMAGE.pattern}")
# Text directly under the image. It should be in italics, but not all pages
# follow that.
CAPTION = re.compile(
    rf"{END_OF_LINK}[ \t]*{LINE_BREAK}(?P<caption>(?:[^\n]|{LINE_BREAK})+)"
)


class Finding(NamedTuple):
    """Image which does not follow the rule"""

    path: str
    line: int
    category: str
    message: str
    image: str

    @property
    def entry(self) -> str:
        """Line for the allowlist"""
        return f"{self.path}: {self.image}"


def mask_code(text: str) -> str:
    """Replace code by null characters and keep positions and line breaks"""

    def mask(code):
        return re.sub(r"[^\n]", "\0", code)

    lines = []
    fence = None
    for line in text.splitlines(keepends=True):
        if fence:
            lines.append(mask(line))
            end = line.strip()
            if len(end) >= len(fence) and set(end) == {fence[0]}:
                fence = None
        elif match := FENCE.match(line):
            fence = match["fence"]
            lines.append(mask(line))
        else:
            lines.append(line)
    return INLINE_CODE.sub(lambda match: mask(match[0]), "".join(lines))


def strip_markup(text: str) -> str:
    """Remove emphasis and code markup, but keep underscores inside of names"""
    return re.sub(r"[*`]|(?<!\w)_|_(?!\w)", "", text)


def normalize_name(text: str) -> str:
    """Get a form of a file name which can be compared with a text"""
    return re.sub(r"[\s_.-]+", " ", text).strip().casefold()


def caption_words(text: str) -> list[str]:
    """Get words of a caption without its label (e.g., "Figure 1:")"""
    text = re.sub(r"\[([^\[\]]*)\]\([^()]*\)", r"\1", text)
    text = strip_markup(text).strip().casefold()
    text = re.sub(r"^(figure|fig\.?)\s*\d*\s*[:.]", "", text)
    return re.findall(r"\w+", text)


def repeats_caption(alt: str, caption: str) -> bool:
    """Tell if the text is the same as the caption or as its beginning"""
    words = caption_words(alt)
    return caption_words(caption)[: len(words)] == words


def check_alt_text(
    alt: str, source: str, page: str, caption: str | None
) -> tuple[str, str] | None:
    """Return category and message for the first problem or None

    An icon in a directory called icons has the name of its button as the
    alternative text, for example, "Pan" for pan.png. So, it can be short,
    similar to the file name, and the same as the label next to the icon.
    """
    plain = strip_markup(alt)
    words = [word.strip(".,:;()\"'") for word in plain.casefold().split()]
    words = [word for word in words if re.search(r"\w", word)]
    if not words:
        return "empty", "Alternative text is empty"
    specific = [
        word for word in words if word not in GENERIC_WORDS and not word.isdigit()
    ]
    if not specific:
        return "generic", f"Alternative text '{alt}' does not say what is shown"
    informative = [
        word for word in specific if not TOOL_NAME.fullmatch(word) and word != page
    ]
    if not informative:
        return (
            "tool-name",
            f"Alternative text '{alt}' is only the name of the tool or page",
        )
    if Path(source).parent.name == "icons":
        return None
    file_name = source.rsplit("/", maxsplit=1)[-1]
    if normalize_name(plain) in {
        normalize_name(file_name),
        normalize_name(Path(file_name).stem),
    }:
        return "file-name", f"Alternative text '{alt}' is the file name"
    if caption and repeats_caption(alt, caption):
        return "caption", f"Alternative text '{alt}' repeats the caption"
    if len(informative) < MIN_WORDS:
        message = (
            f"Alternative text '{alt}' has fewer than {MIN_WORDS} words "
            "besides tool names and words such as example"
        )
        return "short", message
    return None


def check_text(text: str, path: str) -> list[Finding]:
    """Return findings for all images in a text of a page"""
    masked = mask_code(text)
    findings = []
    for match in IMAGE.finditer(masked):
        # Code in the alternative text is masked, so use the original text.
        alt = " ".join(text[slice(*match.span("alt"))].split())
        source = match["source"]
        title = " ".join((match["title"] or "").split())
        # Images next to each other can share one caption after the last one.
        end = match.end()
        while image := NEXT_IMAGE.match(masked, end):
            end = image.end()
        caption = CAPTION.match(masked, end)
        caption = text[slice(*caption.span("caption"))] if caption else None

        line = text.count("\n", 0, match.start()) + 1
        image_text = f"![{alt}]({f'{source} {title}'.strip()})"
        if problem := check_alt_text(alt, source, Path(path).stem.casefold(), caption):
            findings.append(Finding(path, line, *problem, image_text))
        if title:
            message = f"Image has a title {title}, use only the alternative text"
            findings.append(Finding(path, line, "title", message, image_text))
    return findings


def main(args: list[str] | None = None) -> int:
    """Check the files and return the exit code"""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("files", nargs="*", help="Markdown files to check")
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=DEFAULT_ALLOWLIST,
        help="File with images which are not reported (default: %(default)s)",
    )
    parser.add_argument(
        "--remove-stale",
        action="store_true",
        help="Remove entries which are not needed anymore from the allowlist",
    )
    options = parser.parse_args(args)
    if not options.allowlist.is_file():
        parser.error(
            f"Allowlist {options.allowlist} not found, "
            "run from the root directory of the repository"
        )

    allowlist = options.allowlist.read_text(encoding="utf-8").splitlines()
    paths = {Path(name).as_posix() for name in options.files}
    findings = []
    for path in sorted(paths):
        findings += check_text(Path(path).read_text(encoding="utf-8"), path)

    allowed = set(allowlist)
    reported = [finding for finding in findings if finding.entry not in allowed]
    for finding in reported:
        print(f"{finding.path}:{finding.line}: {finding.message}")
    if reported:
        print("See the section Images in doc/development/style_guide.md")

    needed = {finding.entry for finding in findings}
    kept = []
    for line, entry in enumerate(allowlist, start=1):
        path = entry.split(": ", maxsplit=1)[0]
        # Entries of existing pages which were not checked cannot be judged.
        if entry in needed or (path not in paths and Path(path).exists()):
            kept.append(entry)
        else:
            action = "Removed entry" if options.remove_stale else "Entry"
            print(
                f"{options.allowlist.as_posix()}:{line}: "
                f"{action} which is not needed anymore: {entry}"
            )
    is_stale = len(kept) < len(allowlist)
    if is_stale and options.remove_stale:
        text = "".join(f"{entry}\n" for entry in kept)
        options.allowlist.write_text(text, encoding="utf-8", newline="\n")
    return 1 if reported or is_stale else 0


if __name__ == "__main__":
    sys.exit(main())
