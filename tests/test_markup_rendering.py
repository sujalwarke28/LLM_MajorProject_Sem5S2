"""Tests that raw HTML never leaks into the page as literal text.

Streamlit renders `st.markdown(..., unsafe_allow_html=True)` through a
CommonMark parser before the browser sees it, and CommonMark has two rules
that quietly destroy hand-written HTML:

1. An HTML block ends at the first blank line.
2. Any line indented four or more spaces is an indented code block.

Multi-line HTML written at the indentation of the surrounding Python
therefore renders as visible markup rather than as a card, and the literal
`<div>` text forces the page to scroll sideways. The failure is value
dependent: a template only breaks once an optional `{slot}` happens to
evaluate to an empty string, so it can survive manual testing and appear
later in front of a user.

These tests parse every HTML literal in the app with the worst case
substituted -- every slot empty -- and assert the parser still produces HTML.
"""

from __future__ import annotations

import pathlib
import re

import pytest
from markdown_it import MarkdownIt

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _html_literals() -> list[tuple[str, int, str]]:
    """Every triple-quoted string in the app that contains markup."""
    files = [REPO_ROOT / "app.py", REPO_ROOT / "src" / "ui.py"]
    files += sorted((REPO_ROOT / "pages").glob("*.py"))
    found = []
    for path in files:
        src = path.read_text()
        for match in re.finditer(r'"""(.*?)"""', src, re.S):
            body = match.group(1)
            if "<div" not in body and "<span" not in body:
                continue
            line = src[: match.start()].count("\n") + 1
            found.append((path.relative_to(REPO_ROOT).as_posix(), line, body))
    return found


def _blank_every_slot(text: str) -> str:
    """Replace each f-string `{...}` slot with an empty string.

    This is the worst case a template can be asked to render: no reranker
    score, no section, no optional note. Brace-matching handles the nested
    braces of format specs and dict subscripts.
    """
    out: list[str] = []
    i = depth = 0
    while i < len(text):
        char = text[i]
        if char == "{":
            if text[i : i + 2] == "{{" and depth == 0:
                out.append("{")
                i += 2
                continue
            depth += 1
        elif char == "}":
            if text[i : i + 2] == "}}" and depth == 0:
                out.append("}")
                i += 2
                continue
            if depth:
                depth -= 1
            i += 1
            continue
        elif depth == 0:
            out.append(char)
        i += 1
    return "".join(out)


LITERALS = _html_literals()


def test_the_app_actually_contains_html_literals_to_check() -> None:
    """Guards the guard: a broken collector would make every test below pass."""
    assert len(LITERALS) > 40, f"only found {len(LITERALS)} HTML literals"


@pytest.mark.parametrize(
    "where,markup",
    [(f"{f}:{line}", body) for f, line, body in LITERALS],
    ids=[f"{f}:{line}" for f, line, _ in LITERALS],
)
def test_html_literal_never_renders_as_a_code_block(where: str, markup: str) -> None:
    """No HTML literal degrades into literal text, even with every slot empty."""
    rendered = MarkdownIt("commonmark").render(_blank_every_slot(markup))
    assert "<pre>" not in rendered, (
        f"{where}: CommonMark turned this markup into a code block, so the raw "
        f"HTML would be shown to the user. Remove the leading indentation and "
        f"the blank lines from the literal, and concatenate optional {{slots}} "
        f"onto an adjacent line so an empty slot cannot leave a blank line."
    )


# A `<style>` element is a CommonMark type-1 HTML block: it runs to the closing
# `</style>` whatever the indentation, so the stylesheet is exempt from the
# indentation rule below. The render test above still covers it.
_INDENT_CHECKED = [(f, line, body) for f, line, body in LITERALS if "<style>" not in body]


@pytest.mark.parametrize(
    "where,markup",
    [(f"{f}:{line}", body) for f, line, body in _INDENT_CHECKED],
    ids=[f"{f}:{line}" for f, line, _ in _INDENT_CHECKED],
)
def test_html_literal_has_no_indented_lines(where: str, markup: str) -> None:
    """The structural invariant, checked directly rather than via the parser."""
    offenders = [
        line
        for line in markup.split("\n")[1:]
        if line.strip() and len(line) - len(line.lstrip()) >= 4
    ]
    assert not offenders, (
        f"{where}: {len(offenders)} line(s) indented four or more spaces. "
        f"CommonMark reads these as an indented code block. First: "
        f"{offenders[0].strip()[:70]!r}"
    )
