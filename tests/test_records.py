"""Reading table files and folders into items (sp-m1d.44), and the shared text clean-up (sp-m1d.30, sp-m1d.32)."""
from __future__ import annotations

import csv
import json

import pytest

from supposing import clean_text, decode_text, html_to_text
from supposing.cli import main
from supposing.cloud.folder import read_folder
from supposing.cloud.records import RecordsError, read_records

PARAGRAPHS = "First paragraph.\nSecond paragraph.\n\n- bullet one\n- bullet two"


def _csv(path, rows, **kw):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, **kw)
        w.writerows(rows)
    return path


def test_multiline_quoted_cell_keeps_its_line_breaks(tmp_path):
    p = _csv(tmp_path / "t.csv", [["id", "text"], ["a", PARAGRAPHS], ["b", "one\r\ntwo"]])
    recs = read_records(p)
    assert [r.text for r in recs.items] == [PARAGRAPHS, "one\ntwo"]


def test_long_cell_loads(tmp_path):
    p = _csv(tmp_path / "long.csv", [["id", "text"], ["a", "x" * 200_000], ["b", "short"]])
    assert len(read_records(p).items[0].text) == 200_000


def test_semicolon_csv_is_read(tmp_path):
    p = _csv(tmp_path / "eu.csv", [["id", "text"], ["a", "un, deux"], ["b", "trois"]], delimiter=";")
    assert [r.text for r in read_records(p).items] == ["un, deux", "trois"]


def test_jsonl_with_raw_line_separator_loads(tmp_path):
    p = tmp_path / "ls.jsonl"
    rows = [{"id": "a", "text": "one two\u0085three\x0cfour"}, {"id": "b", "text": "fine"}]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\r\n", encoding="utf-8")
    recs = read_records(p)
    assert [r.source_id for r in recs.items] == ["a", "b"]
    assert recs.items[0].text == "one two\u0085threefour"  # the form feed is a control character: removed


def test_bad_json_is_a_records_error(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('[{"text": "a"},', encoding="utf-8")
    with pytest.raises(RecordsError, match="bad.json is not valid JSON"):
        read_records(p)


def test_unterminated_quote_is_a_records_error(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text('id,text\na,"never closed\nb,more\n', encoding="utf-8")
    with pytest.raises(RecordsError, match="bad.csv could not be read"):
        read_records(p)


def test_cli_exits_2_on_bad_files(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    code = main(["rank", str(tmp_path / "bad.json"), "--rubric", "x", "--judge", "mock", "--json"])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid_file"


def test_cli_ranks_a_csv_with_long_multiline_cells(tmp_path, capsys):
    p = _csv(tmp_path / "long.csv", [["id", "text"], ["a", "y " * 100_000], ["b", PARAGRAPHS], ["c", "z"]])
    assert main(["rank", str(p), "--rubric", "x", "--judge", "mock", "--rounds", "1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run"]["status"] == "done"


def test_cp1252_and_utf16_files_decode(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "latin.txt").write_bytes("café naïve".encode("cp1252"))
    (folder / "u16.txt").write_bytes("Grüße".encode("utf-16"))
    (folder / "u16le.txt").write_bytes("plain words".encode("utf-16-le"))
    (folder / "nul.md").write_bytes(b"has\x00 nul")
    got = dict(read_folder(folder).items)
    assert got == {"latin.txt": "café naïve", "u16.txt": "Grüße", "u16le.txt": "plain words", "nul.md": "has nul"}


def test_folder_html_is_read_as_text(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "p.html").write_text("<!doctype html><html><head><title>My Proposal</title><style>body{color:red}"
                                   "</style><script>var x = 1;</script></head><body><h1>Flood maps</h1>"
                                   "<p>We will map &amp; model flood risk.</p></body></html>", encoding="utf-8")
    (folder / "empty.html").write_text("<html><script>x()</script></html>", encoding="utf-8")
    out = read_folder(folder)
    assert out.items == [("p.html", "# Flood maps\n\nWe will map & model flood risk.")]
    assert out.skipped == [("empty.html", "empty")]


def test_html_to_text_structure_and_title():
    text, title = html_to_text("<html><head><title> My\n Proposal </title></head><body>"
                               "<h2>Plan</h2><ul><li>one</li><li>two &lt;3</li></ul>"
                               "<table><tr><th>Item</th><th>Cost</th></tr><tr><td>Boat</td><td>$5</td></tr></table>"
                               "<p>Line<br>break</p><pre>  keep\n  indent</pre><noscript>no</noscript></body></html>")
    assert title == "My Proposal"
    assert text == "## Plan\n\n- one\n\n- two <3\n\nItem | Cost\n\nBoat | $5\n\nLine\n\nbreak\n\n  keep\n\n  indent"
    assert html_to_text("<h1>Only <b>heading</b></h1>")[1] == "Only heading"
    assert html_to_text("<script>x</script>") == ("", None)


def test_html_to_text_is_linear_on_hostile_input():
    import time

    started = time.monotonic()
    html_to_text("<div" * 50_000 + "<p>" * 50_000 + "&amp" * 50_000)
    assert time.monotonic() - started < 5


def test_clean_text_is_idempotent_and_keeps_tabs_and_newlines():
    raw = "a\x00b\tc\r\nd\re\x1bf\x7fg\ud800h"
    once = clean_text(raw)
    assert once == "ab\tc\nd\nefgh"
    assert clean_text(once) == once


def test_decode_text_notes_a_guessed_encoding():
    assert decode_text("é".encode("cp1252")) == ("é", "not UTF-8; read as Windows-1252")
    assert decode_text("﻿hi".encode()) == ("hi", None)
    assert decode_text("hi".encode("utf-32")) == ("hi", None)
    assert decode_text("ok".encode("utf-16-be")) == ("ok", None)
