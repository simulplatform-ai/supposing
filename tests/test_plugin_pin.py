"""The Claude Code plugin launches exactly this package's version, never a range or @latest.

Anthropic's plugin directory blocks an unpinned launcher: "Pin every package that a launcher runs to an exact
version, such as `npx <package>@1.2.3` or `uvx <package>==1.2.3`, not a range or `@latest`"
(https://claude.com/docs/plugins/pre-submission-checklist.md). An exact pin also means a user never runs an old
engine from uv's cache. Bump the version and these files move together; scripts/release-engine.sh refuses a mismatch.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugins" / "supposing"
# A package spec for supposing as a launcher sees it: supposing, supposing[mcp], supposing==1.2.3, supposing@latest...
SPEC = re.compile(r"""(?<![\w/.-])supposing(\[[a-z,]+\])?(?:\s*(==|>=|<=|~=|!=|>|<|@)\s*([\w.]+))?(?=["'\s]|$)""")
LAUNCH = re.compile(r"\b(uvx|uv run|uv tool run|pipx run)\b")


def version() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    assert m, "no version in pyproject.toml"
    return m.group(1)


def launched_specs() -> list[tuple[str, str]]:
    """(where, spec) for every supposing package the plugin's MCP config or a skill's command line launches."""
    out: list[tuple[str, str]] = []
    for name, server in json.loads((PLUGIN / ".mcp.json").read_text())["mcpServers"].items():
        for arg in server.get("args", []):
            if SPEC.fullmatch(arg):
                out.append((".mcp.json %s" % name, arg))
    for skill in sorted(PLUGIN.glob("skills/*/SKILL.md")):
        for n, line in enumerate(skill.read_text().splitlines(), 1):
            if not LAUNCH.search(line):
                continue
            for m in SPEC.finditer(line.split("#")[0]):
                out.append(("%s:%d" % (skill.relative_to(PLUGIN), n), m.group(0)))
    return out


def test_the_plugin_launches_this_exact_version():
    specs = launched_specs()
    assert any(where.startswith(".mcp.json") for where, _ in specs), "the MCP server no longer launches supposing?"
    wrong = [(where, spec) for where, spec in specs
             if (m := SPEC.fullmatch(spec)) is None or m.group(2) != "==" or m.group(3) != version()]
    assert not wrong, "pin these to ==%s: %s" % (version(), wrong)


def test_the_check_sees_the_forms_it_must_refuse():
    for bad in ("supposing", "supposing[mcp]", "supposing@latest", "supposing[mcp]@latest", "supposing>=0.6.1"):
        m = SPEC.fullmatch(bad)
        assert m and not (m.group(2) == "==" and m.group(3) == version()), bad
    assert SPEC.fullmatch("supposing[mcp]==%s" % version())
