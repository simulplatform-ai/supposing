"""Turning file contents into the text a judge reads: decoding, removing control characters, HTML to text.

Shared by the local readers (``supposing rank`` on a folder or a table file) and the hosted API's upload, so a
document is judged on the same text wherever it is ranked.
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

# C0 controls except tab, newline and carriage return; DEL; lone UTF-16 surrogates (they cannot be stored or sent).
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


def clean_text(text: str) -> str:
    """``text`` with line endings made ``\\n`` and control characters removed: NUL and the other C0 controls
    except tab and newline, DEL, and lone surrogates. Nothing else changes."""
    return _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _bomless_utf16(data: bytes) -> str | None:
    """"utf-16-le" or "utf-16-be" for an even-length text with no BOM whose high bytes are mostly NUL."""
    head = data[:4096]
    if len(data) < 4 or len(data) % 2 or len(head) < 4:
        return None
    pairs = len(head) // 2
    odd, even = head[1::2].count(0), head[0::2].count(0)
    if odd >= 0.6 * pairs and even <= 0.1 * pairs:
        return "utf-16-le"
    if even >= 0.6 * pairs and odd <= 0.1 * pairs:
        return "utf-16-be"
    return None


def decode_text(data: bytes) -> tuple[str, str | None]:
    """Bytes of a text file as cleaned text, and a note when the encoding had to be guessed.

    UTF-32 or UTF-16 with a byte-order mark; UTF-16 without one when most of its odd (little-endian) or even
    (big-endian) bytes are NUL, as Notepad and PowerShell write it; then UTF-8 (a BOM is dropped); else
    Windows-1252, which reads any byte (with the note "not UTF-8; read as Windows-1252")."""
    note = None
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        text = data.decode("utf-32", errors="replace")
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    elif (encoding := _bomless_utf16(data)) is not None:
        text = data.decode(encoding, errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text, note = data.decode("cp1252", errors="replace"), "not UTF-8; read as Windows-1252"
    return clean_text(text), note


_DROP = frozenset({"script", "style", "noscript", "template", "svg", "head", "iframe", "object", "canvas"})
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCKS = frozenset({"p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "blockquote",
                     "pre", "ul", "ol", "dl", "dt", "dd", "table", "thead", "tbody", "tfoot", "tr", "figure",
                     "figcaption", "form", "fieldset", "address", "hr", "body", "html"})
_VOID = frozenset({"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track",
                   "wbr", "param"})


class _Text(HTMLParser):
    """One pass over the markup, linear in its length; never raises on malformed input."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.line: list[str] = []
        self.skip = 0  # depth inside a dropped element
        self.title: list[str] = []
        self.in_title = False
        self.h1: list[str] | None = None
        self.h1_done = False
        self.pre = 0

    def _break(self) -> None:
        text = "".join(self.line)
        text = text.strip("\n") if self.pre else re.sub(r"[ \t\f\v ]+", " ", text.replace("\n", " ")).strip()
        if text:
            self.lines.append(text)
        self.line = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self.in_title = True
            return
        if tag in _DROP:
            if tag not in _VOID:
                self.skip += 1
            return
        if self.skip:
            return
        if tag in _HEADINGS:
            self._break()
            self.line.append("#" * _HEADINGS[tag] + " ")
            if tag == "h1" and not self.h1_done:
                self.h1 = []
        elif tag == "li":
            self._break()
            self.line.append("- ")
        elif tag in ("td", "th"):
            if "".join(self.line).strip():
                self.line.append(" | ")
        elif tag == "br":
            self._break()
        elif tag in _BLOCKS:
            self._break()
            if tag == "pre":
                self.pre += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("br", "hr") and not self.skip:
            self._break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
            return
        if tag in _DROP:
            if tag not in _VOID:
                self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag in _HEADINGS or tag in _BLOCKS or tag == "li":
            if tag == "pre":
                self._break()
                self.pre = max(0, self.pre - 1)
            else:
                self._break()
            if tag == "h1" and self.h1 is not None:
                self.h1_done = True

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title.append(data)
            return
        if self.skip:
            return
        if self.h1 is not None and not self.h1_done:
            self.h1.append(data)
        if self.pre:
            for k, part in enumerate(data.split("\n")):
                if k:
                    self._break()
                self.line.append(part)
        else:
            self.line.append(data)


def html_to_text(markup: str) -> tuple[str, str | None]:
    """The readable text of an HTML document, and its title (``<title>``, else the first ``<h1>``; None if neither).

    Scripts, styles, the head and other non-text elements are dropped; headings become ``# ...`` lines, paragraphs,
    list items (``- ...``) and table rows (cells joined with `` | ``) become lines, separated by blank lines; entities
    are unescaped and runs of spaces collapsed. Linear time; never raises on malformed markup."""
    parser = _Text()
    parser.feed(clean_text(markup))
    parser.close()
    parser._break()
    lines = [ln for ln in parser.lines if ln.strip("#- |")]
    title = re.sub(r"\s+", " ", html.unescape("".join(parser.title))).strip()
    if not title and parser.h1:
        title = re.sub(r"\s+", " ", "".join(parser.h1)).strip()
    return "\n\n".join(lines), (title[:300] or None)
