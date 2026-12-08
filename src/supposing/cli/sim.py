"""Simulation commands: ``supposing ask`` (a chat with a population), ``survey``, ``variants``, ``react``,
``experiment``, ``market``, ``populations``, ``sim`` and ``chats``.

Each command builds the spec for its type and sends it to the hosted API (``client.simulations``), where the
simulation engine runs: it needs an API key (``supposing login`` or SUPPOSING_API_KEY) and is paid from the
workspace's credit. Every command shows the estimate before anything is spent, takes ``--json``, and exits non-zero
with a stable error code and a hint. The API checks every spec and population; this module only reads the flags.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..cloud import Client, CloudError, resolve
from ..cloud.sim import (
    LIBRARY_PREFIX,
    UUID_RE,
    ChatEstimate,
    ChatMessage,
    Simulation,
    SimulationEstimate,
    described,
    source_words,
)
from .output import (
    AUTH,
    NEEDS_CREDIT,
    OK,
    RUN_FAILED,
    USAGE,
    CliError,
    ProgressLine,
    emit_json,
    info,
    table,
)
from .shared import confirm
from .simtext import caution_lines, chat_lines, estimate_line, pct, result_lines, status_line

# The rule that keeps the simulation platform out of ranking's public docs while it is unannounced. Every docs check
# that walks the CLI's commands, the local MCP server's tools or the error codes in the code skips what it names
# (docs/tests/test_docs.py); engine/tests/test_sim_cli.py checks the rule matches what is registered.
SIM_DOCS_URL = "https://supposing.app/docs"
SIM_COMMANDS = ("ask", "survey", "variants", "react", "experiment", "market", "populations", "personas", "sim",
                "chats")
SIM_TOOLS = ("list_populations", "create_population", "import_population", "add_personas", "edit_persona",
             "ask_population", "run_survey", "test_variants",
             "get_reactions", "run_experiment", "estimate_simulation", "run_simulation", "list_simulations",
             "cancel_simulation", "get_simulation")


def is_sim_module(path: str | Path) -> bool:
    """Whether a module of ``supposing/cli`` or ``supposing/cloud`` belongs to the simulation platform: its file name
    starts with ``sim`` (``cli/sim.py``, ``cli/simtext.py``, ``cloud/sim.py``)."""
    return Path(path).name.startswith("sim")


DEFAULT_POPULATION = LIBRARY_PREFIX + "us-adults-age-party"  # the library's preselected starter
LEVELS_TEXT = "quick, economy, balanced or thorough"
MODEL_HELP = ("a level: %s, one model each (default: the level this type of simulation is made for, named in its "
              "estimate)" % LEVELS_TEXT)
MODEL_HINT = "Use --model %s: a simulation runs on a level, one model each." % LEVELS_TEXT


# --- arguments ----------------------------------------------------------------------------------------------------
def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a whole number" % value) from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more, not %d" % n)
    return n


def _whole(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a whole number" % value) from None
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or more, not %d" % n)
    return n


def _usd(value: str) -> float:
    try:
        x = float(value.lstrip("$"))
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a number" % value) from None
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("must be a number above 0, not %s" % value)
    return x


def run_flags(p: argparse.ArgumentParser, population: bool = True, repeats: bool = True) -> None:
    """Who, which model, and the spend: the flags every simulation command shares."""
    if population:
        g = p.add_argument_group("who is simulated")
        g.add_argument("--population", "-p", metavar="REF", help="library:<id> (see `supposing populations list`), "
                       "a saved population's id, a .json file, or a one-line description such as \"US adults who "
                       "cook at home\" (default: %s)" % DEFAULT_POPULATION)
        g.add_argument("--segment", dest="segments", action="append", metavar="NAME=DESCRIPTION",
                       help="a segment of a described population, e.g. \"Under 35=Adults aged 18 to 34\"; repeat for "
                       "each")
    g = p.add_argument_group("model and spend")
    g.add_argument("--model", "-m", help=MODEL_HELP)
    if repeats:
        g.add_argument("--repeats", type=_positive_int, help="how many times each call is asked, with the option "
                       "order changed between repeats (default 2, Experiment 4; the range and the noise floor come from them)")
    g.add_argument("--max-cost", type=_usd, metavar="USD", help="hard spend cap: no call starts that could take the "
                   "cost past USD")
    g.add_argument("--estimate", "--dry-run", dest="estimate", action="store_true",
                   help="show the calls and the cost, then stop: nothing is spent")
    g.add_argument("-y", "--yes", action="store_true", help="start without asking, even if it costs money")
    g = p.add_argument_group("the simulation")
    g.add_argument("--name", help="a name for the simulation (default: the type and population)")
    g.add_argument("--detach", action="store_true", help="start it and print its id, without waiting")
    g.add_argument("--with-calls", action="store_true", help="also show every reply (\"calls\" in --json): who answered "
                   "and what they said")


# --- the model ----------------------------------------------------------------------------------------------------
def parse_model(value: str | None) -> Any:
    """--model as a simulation request sends it: None for the API's default (the type's own level), a level (a
    level's model id is sent as its level), or ``{provider, model}`` for ``provider:model`` (local development). A
    usage error says which values work: the hosted API runs a level, never another model (owner, 2026-12-07)."""
    import difflib

    from ..cloud.judges import LEVELS

    if value is None:
        return None
    v = value.strip()
    kind, sep, chosen = v.partition(":")
    if v in LEVELS or v == "mock":
        return v
    level = next((k for k, m in LEVELS.items() if m == v), None)
    if level:
        return level
    if "/" in v:
        raise CliError("Simulations run on a level, not a model: %s isn't one." % v, code="invalid_model",
                       exit_code=USAGE, hint=MODEL_HINT)
    if sep and kind and chosen.strip():
        return {"provider": kind, "model": chosen.strip()}
    near = difflib.get_close_matches(v, list(LEVELS), n=1, cutoff=0.6)
    raise CliError("Unknown model %r.%s" % (v, " Did you mean %s?" % near[0] if near else ""), code="invalid_model",
                   exit_code=USAGE, hint=MODEL_HINT)


def model_label(m: dict[str, Any]) -> str:
    """quick (anthropic/claude-haiku-5.5), a model id, or the provider and its model."""
    if m.get("level"):
        return "%s (%s)" % (m["level"], m["model"])
    if m.get("provider") in ("openrouter", None):
        return str(m.get("model"))
    return m["provider"] if m.get("model") in (m["provider"], None) else "%s (%s)" % (m["provider"], m["model"])


SIM_KEYS_URL = "https://supposing.app/app/developers"  # where a simulation user creates an API key
NO_KEY_HINT = "Run `supposing login`, or set SUPPOSING_API_KEY. Create a key at %s." % SIM_KEYS_URL


def _client(args: argparse.Namespace) -> Client:
    url = getattr(args, "api_url", None)
    if not resolve(api_url=url).api_key:
        raise CliError("No API key: simulations run on the Supposing API.", code="no_api_key", exit_code=AUTH,
                       hint=NO_KEY_HINT)
    return Client(api_url=url, source="cli")


# --- inputs -------------------------------------------------------------------------------------------------------
def read_text_arg(value: str | None, what: str) -> str | None:
    """Text, or the contents of a .md or .txt file it names (without the blank lines around it)."""
    if value is None:
        return None
    path = Path(value)
    if path.suffix.lower() in (".md", ".txt") and "\n" not in value:
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise CliError("Can't read the %s file %s (%s)." % (what, value, exc.strerror), code="invalid_file",
                           exit_code=USAGE, hint="Pass the path of a .md or .txt file, or the %s in quotes." % what
                           ) from exc
    return value


IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
               ".gif": "image/gif"}
MAX_IMAGE_BYTES = 5_000_000  # the most the API takes per image
MAX_PAGE_BYTES = 5_000_000  # a page larger than this is cut before it is read
PAGE_CHARS = 12_000  # a page's text is cut to this, as the API's limit for a material's text
PAGE_CUT = "\n\n[The page was cut here for length.]"


def _image(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise CliError("%s is %.1f MB; an image can be at most 5 MB." % (path.name, len(data) / 1e6),
                       code="invalid_material", exit_code=USAGE, hint="Resize or compress it.")
    return {"kind": "image", "title": path.name, "text": "",
            "images": [{"media_type": IMAGE_TYPES[path.suffix.lower()], "data": base64.b64encode(data).decode(),
                        "name": path.name}]}  # uploaded by the client before the spec is sent, under this name


def _page(url: str) -> dict[str, Any]:
    """A web page, fetched from this machine and reduced to its readable text: the API never fetches it."""
    import httpx

    from ..text import html_to_text

    try:
        with httpx.Client(timeout=20.0, follow_redirects=True, headers={
                "User-Agent": "supposing (page reader)", "Accept": "text/html,*/*;q=0.5"}) as http, \
                http.stream("GET", url) as response:
            if response.status_code >= 400:
                raise CliError("%s answered HTTP %d." % (url, response.status_code), code="page_unavailable",
                               exit_code=USAGE, hint="Check the address, or pass the page's text instead.")
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > MAX_PAGE_BYTES:
                    break
            charset, final = response.charset_encoding or "utf-8", str(response.url)
    except httpx.HTTPError as exc:
        raise CliError("Could not fetch %s (%s)." % (url, type(exc).__name__), code="page_unavailable",
                       exit_code=USAGE, hint="Check the address and your network, or pass the page's text instead.") \
            from None
    text, title = html_to_text(body.decode(charset, errors="replace"))
    if not text.strip():
        raise CliError("%s has no readable text (it may be built by scripts in the browser)." % url,
                       code="page_unavailable", exit_code=USAGE, hint="Pass a screenshot of it as an image instead.")
    if len(text) > PAGE_CHARS:
        text = text[:PAGE_CHARS].rstrip() + PAGE_CUT
    return {"kind": "page", "title": title or final, "text": text, "url": final}


def material_arg(value: str, n: int = 1) -> dict[str, Any]:
    """Material from one argument: a web address (the page, fetched from this machine), an image file, a .md, .txt
    or .html file (titled by its name, or by a markdown file's leading "# Title" line), or the text itself."""
    path = Path(value) if "\n" not in value and len(value) < 1024 else None
    suffix = path.suffix.lower() if path else ""
    if re.match(r"^https?://", value, re.I):
        d = _page(value)
    elif path and suffix in IMAGE_TYPES and path.is_file():
        d = _image(path)
    elif path and suffix in (".md", ".txt", ".html", ".htm") and path.is_file():
        raw = path.read_text(encoding="utf-8", errors="replace")
        if suffix in (".html", ".htm"):
            from ..text import html_to_text

            raw, _ = html_to_text(raw)
        title = path.name
        heading = re.match(r"#[ \t]+(.+)\n+", raw) if suffix == ".md" else None
        if heading:  # a markdown file's leading "# Title" is its title
            title, raw = heading.group(1).strip(), raw[heading.end():]
        d = {"kind": "text", "title": title, "text": raw.strip()}
    else:
        d = {"kind": "text", "title": "", "text": value}
    d["id"] = "m%d" % n
    if not d.get("title"):
        d["title"] = "Material %d" % n
    return d


def read_json(path: str | Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise CliError("Can't read the %s file %s (%s)." % (what, path, exc.strerror), code="invalid_file",
                       exit_code=USAGE) from exc
    except ValueError as exc:
        raise CliError("The %s file %s is not valid JSON: %s." % (what, path, exc), code="invalid_file",
                       exit_code=USAGE) from exc


def _segments(raw: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for s in raw or []:
        name, sep, desc = s.partition("=")
        if not sep or not name.strip():
            raise CliError("--segment %r is not NAME=DESCRIPTION." % s, code="usage", exit_code=USAGE,
                           hint="For example --segment \"Under 35=Adults aged 18 to 34\".")
        out[name.strip()] = desc.strip()
    return out


def population_ref(args: argparse.Namespace) -> tuple[str, Any]:
    """What --population and --segment name: ("id", "library:<slug>" or a uuid), ("inline", a population dict),
    or ("none", None) for the general public. The API checks an inline population."""
    ref = (getattr(args, "population", None) or "").strip()
    segments = _segments(getattr(args, "segments", None))
    if not ref and segments:
        raise CliError("--segment divides a population you describe.", code="usage", exit_code=USAGE,
                       hint="Add --population \"who they are, in one line\".")
    ref = ref or DEFAULT_POPULATION
    if ref.lower() in ("none", "general", "general-public"):
        return "none", None
    if ref.startswith(LIBRARY_PREFIX) or UUID_RE.match(ref):
        if segments:
            raise CliError("--segment divides a population you describe, not %s." % ref, code="usage",
                           exit_code=USAGE, hint="Save a copy with your segments: supposing populations create.")
        return "id", ref
    if ref.lower().endswith(".json") and "\n" not in ref:
        if segments:
            raise CliError("--segment divides a population you describe; %s has its own segments." % ref,
                           code="usage", exit_code=USAGE)
        body = read_json(ref, "population")
        if not isinstance(body, dict):
            raise CliError("%s is not a population: a JSON object with a description and segments." % ref,
                           code="invalid_population", exit_code=USAGE)
        return "inline", body
    return "inline", described(ref, segments or None)


def population_of(args: argparse.Namespace, spec: dict[str, Any], default: bool) -> tuple[str, Any]:
    """The population to simulate: --population and --segment when given, else the spec's own (a reference, a dict,
    or null for the general public), else the library's starter when ``default`` (the typed commands), else none
    ("absent": the spec says nothing, and the engine's default applies)."""
    if getattr(args, "population", None) or getattr(args, "segments", None):
        return population_ref(args)
    if "population" in spec:
        p = spec["population"]
        if p is None:
            return "none", None
        if isinstance(p, str):
            args.population = p
            return population_ref(args)
        return "inline", p
    return population_ref(args) if default else ("absent", None)


def _who(spec: dict[str, Any], kind: str, value: Any) -> str:
    """Who is simulated, in words, for the estimate line."""
    if spec.get("type") == "population":
        return "a population from your brief"
    if kind == "id":
        return str(value)
    pop = value if kind == "inline" and isinstance(value, dict) else {}
    if not pop:
        return "the general public"
    n = len(pop.get("segments") or [])
    return "%s%s" % (pop.get("name") or pop.get("description") or "the population",
                     " (%d segments)" % n if n > 1 else "")


def cautions_link(result: dict[str, Any]) -> str:
    """Where the docs explain the result's cautions: the caution's own heading when there is one code."""
    codes = list(dict.fromkeys(str(c["code"]) for c in result.get("cautions") or [] if c.get("code")))
    url = "%s/how-numbers-are-made" % SIM_DOCS_URL
    return "What these mean: %s" % (url + "#" + codes[0] if len(codes) == 1 else url + "#cautions")


def _print_result(result: dict[str, Any], footer: list[str]) -> None:
    """The sentence, each caution once, the numbers behind it, then where it ran and how to see every call."""
    print(result.get("summary") or "No result yet.")
    cautions = caution_lines(result)
    if cautions:
        print()
        for c in cautions:
            print("! " + c)
        print(cautions_link(result))
    body = result_lines(result)
    if body:
        print()
        print("\n".join(body))
    print()
    for line in footer:
        print(line)


def _print_calls(rows: list[dict[str, Any]]) -> None:
    for c in rows:
        print("%s · %s · %s" % (c["key"], c["kind"], c["status"]))
        if c.get("reply"):
            print("  " + str(c["reply"]).strip().replace("\n", "\n  ")[:2000])
        if c.get("error"):
            print("  error: %s" % c["error"])


def _blocker(sp: Client, est: SimulationEstimate | ChatEstimate) -> CliError:
    from . import _from_cloud, billing

    b = est.blockers[0]
    if b.get("code") == "insufficient_credit":
        return CliError(str(b.get("message") or "Not enough credit."), code="insufficient_credit",
                        exit_code=NEEDS_CREDIT, hint="Top up, or lower the cost: fewer repeats or segments, or a "
                        "cheaper model (--model economy).", extra=billing.topup_hint(sp))
    return _from_cloud(CloudError(_flags(b.get("message")), code=str(b.get("code")), hint=_flags(b.get("hint")) or None))


def _flags(text: Any) -> str:
    """The API's words for its fields, as this command's flags."""
    return str(text or "").replace("max_cost_usd", "--max-cost")


def _cloud_line(est: SimulationEstimate, spec: dict[str, Any], pop_label: str) -> str:
    line = "%s with %s, %s" % (pop_label, model_label({**est.model, "level": est.model.get("level")}),
                               estimate_line(est.raw))
    if est.billed and est.balance_usd is not None and est.balance_after_usd is not None:
        after = est.balance_after_usd
        line += ("; balance $%.2f, short by $%.2f" % (est.balance_usd, -after) if after < 0 else
                 "; balance $%.2f, $%.2f after at most" % (est.balance_usd, after))
    return line


def start(args: argparse.Namespace, spec: dict[str, Any], kind: str, value: Any) -> int:
    """Estimate, confirm, create and follow one simulation on the hosted API."""
    spec = {k: v for k, v in spec.items() if k != "population"}
    kw: dict[str, Any] = {"population": value if kind in ("id", "inline") else None,
                          "model": parse_model(args.model), "max_cost_usd": args.max_cost}
    with _client(args) as sp:
        est = sp.simulations.estimate(spec, **kw)
        line = _cloud_line(est, spec, _who(spec, kind, value))
        short = _blocker(sp, est) if est.blockers else None
        if args.estimate:
            blocked = ({"code": short.code, "message": short.message, "hint": short.hint, **(short.extra or {})}
                       if short else None)
            if args.json:
                emit_json({"estimate": est.raw, "spec": spec, "can_start": blocked is None, "blocked_by": blocked})
            else:
                info("Estimate: %s" % line)
                if short:
                    top_up = (short.extra or {}).get("topup_command")
                    info("Can't start yet: %s %s%s" % (short.message, short.hint or "",
                                                       " Top up: %s" % top_up if top_up else ""))
                else:
                    info("Start it: the same command without --estimate.")
            return OK
        if short:
            raise short
        confirm(args, line, (est.max_usd or 0) == 0, what="simulation",
                rerun_hint="Add --max-cost USD to cap the spend.")
        created = sp.simulations.create(spec, name=getattr(args, "name", None), **kw)
        if not args.json:
            info("Started simulation %s." % created.id)
        if args.detach:
            if args.json:
                emit_json({"simulation": created.raw, "estimate": est.raw, "result": None, "spec": spec})
            else:
                print(created.id)
                info("Follow it: supposing sim get %s --wait" % created.id)
            return OK
        return follow(sp, args, created.id, est.raw)


def follow(sp: Client, args: argparse.Namespace, simulation_id: str, est: dict[str, Any] | None) -> int:
    """Wait for a cloud simulation, then print it: shared by every command and `sim show --wait`."""
    args.interrupt_hint = ("The simulation keeps going on the server. Follow it again: supposing sim get %s --wait"
                           % simulation_id)
    bar = ProgressLine()
    sim = sp.simulations.wait(simulation_id, poll_interval=1.0, on_progress=lambda s: bar.update(
        "%s · %d/%d calls · $%.4f" % (s.status, s.calls.done, max(s.calls.planned, s.calls.max), s.spent_usd)))
    bar.end()
    return show(sp, args, sim, est)


def show(sp: Client, args: argparse.Namespace, sim: Simulation, est: dict[str, Any] | None) -> int:
    rows = [c.raw for c in sp.simulations.all_calls(sim.id)] if getattr(args, "with_calls", False) else None
    view = {k: v for k, v in sim.raw.items() if k not in ("result", "spec")}
    if args.json:
        doc = {"simulation": view, "estimate": est, "result": sim.result, "spec": sim.spec}
        if rows is not None:
            doc["calls"] = rows
        emit_json(doc)
    else:
        if sim.status != "done" and sim.result:
            info(status_line(sim.raw))
        model = sim.model or {}
        footer = ["%s · %d calls · $%.4f · simulation %s" % (model_label({**model, "level": model.get("level")})
                                                             if model.get("provider") else sim.type,
                                                             sim.calls.done, sim.spent_usd, sim.id)]
        if sim.stopped_by:
            footer.append("Stopped by its budget: the result rests on the calls made.")
        kept = keep_population(args, sim.result)
        if kept:
            footer.append(kept)
        if rows is None:
            footer.append("Every call and its reply: supposing sim calls %s" % sim.id)
        if sim.result:
            _print_result(sim.result, footer)
        else:
            print(status_line(sim.raw))
        if rows is not None:
            print()
            _print_calls(rows)
    return OK if sim.status == "done" else RUN_FAILED


def execute(args: argparse.Namespace, spec: dict[str, Any], default_population: bool = True) -> int:
    """Run one simulation spec on the hosted API, after its estimate. ``default_population``: with no population in
    the flags or the spec, simulate the library's starter (the typed commands) rather than none (sim run)."""
    if getattr(args, "repeats", None):
        spec["repeats"] = args.repeats
    kind, value = population_of(args, spec, default_population)
    return start(args, spec, kind, value)


# --- commands: one spec builder each ----------------------------------------------------------------------------------
def _options(raw: list[str] | None) -> list[str] | None:
    """--options Yes No, or --options Yes,No."""
    if not raw:
        return None
    if len(raw) == 1 and "," in raw[0]:
        return [o.strip() for o in raw[0].split(",") if o.strip()]
    return [o.strip() for o in raw]


def _anchor(raw: str | None, options: list[str] | None) -> Any:
    """--anchor 38 (the first option's share), 38,62 (every option's), or Yes=38."""
    if raw is None:
        return None
    try:
        if "=" in raw:
            return {k.strip(): float(v) for k, v in (p.split("=", 1) for p in raw.split(","))}
        if "," in raw:
            return [float(x) for x in raw.split(",")]
        return float(raw)
    except ValueError:
        raise CliError("--anchor %r is not a share." % raw, code="invalid_anchor", exit_code=USAGE,
                       hint="Give the share you know: --anchor 38 (the first option), --anchor 38,62, or "
                       "--anchor %s=38." % ((options or ["Yes"])[0])) from None


def _material(args: argparse.Namespace) -> dict[str, Any] | None:
    return material_arg(args.material) if getattr(args, "material", None) else None


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    """The flags that were given, so a flag left out keeps the spec file's value."""
    return {k: v for k, v in d.items() if v is not None}


def _one_question(args: argparse.Namespace) -> dict[str, Any]:
    """`survey -q`: a survey of one question: the share choosing each option, by segment."""
    options = _options(args.options)
    question = _drop_none({"id": "q1", "text": args.question, "type": args.type, "options": options,
                           "min": args.min, "max": args.max})
    spec = _drop_none({"type": "survey", "questions": [question], "voices": args.voices,
                       "context": read_text_arg(args.context, "context"), "material": _material(args)})
    anchor = _anchor(args.anchor, options)
    if anchor is not None:
        spec["anchors"] = {"q1": {"shares": anchor}}
    return spec


def question_line(line: str, n: int) -> dict[str, Any]:
    """One questionnaire line: "Text" (open), "Text | A | B | C" (choice; Yes | No is yes/no), or
    "Text | scale 1-5"."""
    parts = [p.strip() for p in line.split("|")]
    q: dict[str, Any] = {"id": "q%d" % n, "text": parts[0]}
    rest = [p for p in parts[1:] if p]
    m = re.match(r"^scale\s+(-?\d+)\s*(?:-|to)\s*(-?\d+)$", rest[0], re.I) if len(rest) == 1 else None
    if m:
        q.update(type="scale", min=int(m.group(1)), max=int(m.group(2)))
    elif rest:
        q["options"] = rest
    return q


def read_questions(path: Path) -> dict[str, Any]:
    """A questionnaire file: JSON (a list of questions, or {questions, material, context, anchors}), or text with
    one question per line (see question_line); lines starting with # are skipped."""
    if path.suffix.lower() == ".json":
        data = read_json(path, "questionnaire")
        return {"questions": data} if isinstance(data, list) else dict(data)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CliError("Can't read the questionnaire %s (%s)." % (path, exc.strerror), code="invalid_file",
                       exit_code=USAGE, hint="Pass a .json file, or a .txt file with one question per line.") from exc
    qs = [question_line(ln, n) for n, ln in enumerate((x for x in lines if x.strip() and not x.lstrip().startswith("#")),
                                                       1)]
    return {"questions": qs}


def cmd_survey(args: argparse.Namespace) -> int:
    if args.question:
        if args.questionnaire:
            raise CliError("Give a questionnaire file or --question, not both.", code="usage", exit_code=USAGE,
                           hint="Put the question in the file, or leave the file out.")
        return execute(args, _one_question(args))
    if not args.questionnaire:
        raise CliError("Which questions?", code="usage", exit_code=USAGE,
                       hint="Pass a questionnaire file (supposing survey questions.txt), or one question: "
                       "supposing survey -q \"Would you try it?\" -o Yes No")
    flags = [f for f, v in (("--options", args.options), ("--type", args.type), ("--min", args.min),
                            ("--max", args.max), ("--anchor", args.anchor)) if v is not None]
    if flags:
        raise CliError("%s go%s with --question." % (", ".join(flags), "es" if len(flags) == 1 else ""),
                       code="usage", exit_code=USAGE, hint="In a questionnaire, put options on the question's line: "
                       "Text | A | B, and anchors in a .json questionnaire.")
    body = read_questions(args.questionnaire)
    spec = {**body, "type": "survey", **_drop_none({"voices": args.voices,
                                                   "context": read_text_arg(args.context, "context"),
                                                   "material": _material(args)})}
    return execute(args, spec)


def cmd_react(args: argparse.Namespace) -> int:
    materials = [material_arg(v, n) for n, v in enumerate(args.materials, 1)]
    questions = [question_line(q, n) for n, q in enumerate(args.question or [], 1)] or None
    spec = _drop_none({"type": "reactions", "materials": materials, "questions": questions, "task": args.task,
                       "per_segment": args.per_segment, "samples": args.samples})
    return execute(args, spec)


def variant_arg(value: str, n: int) -> dict[str, Any]:
    """One variant: its words, or an image file (an ad's creative) alone or with its words after a tab or " | "
    ("ad.png | Flat tyre? Fixed by tonight"). The image is uploaded by the client before the spec is sent."""
    for sep in ("\t", " | ", ""):
        if sep and sep not in value:
            continue
        head, _, words = value.partition(sep) if sep else (value, "", "")
        path = Path(head.strip()) if "\n" not in head and len(head) < 1024 else None
        if path and path.suffix.lower() in IMAGE_TYPES and path.is_file():
            words = words.strip()  # an image alone is named by its file, one with words by them (as the engine does)
            return _drop_none({"id": "v%d" % n, "text": words, "title": None if words else path.name,
                               "images": _image(path)["images"]})
    return {"id": "v%d" % n, "text": value}


def cmd_variants(args: argparse.Namespace) -> int:
    texts = list(args.variants or [])
    if args.file:
        try:
            texts += [ln.strip() for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError as exc:
            raise CliError("Can't read %s (%s)." % (args.file, exc.strerror), code="invalid_file",
                           exit_code=USAGE) from exc
    if len(texts) < 2:
        raise CliError("Variants compares 2 to 50 variants; got %d." % len(texts), code="usage", exit_code=USAGE,
                       hint="Pass them in quotes (or image files), or --file variants.txt with one per line.")
    spec = _drop_none({"type": "variants", "variants": [variant_arg(t, i) for i, t in enumerate(texts, 1)],
                       "decision": args.decision, "context": read_text_arg(args.context, "context"),
                       "by_segment": False if args.no_segments else None})
    return execute(args, spec)


_PAIR = re.compile(r",(?=\s*[A-Za-z_][A-Za-z0-9_]*\s*=)")


def scenario_arg(raw: str, fields: list[str], revenue: bool) -> dict[str, Any]:
    """--scenario price=$49,value=49, or for an offer with one placeholder just $49. ``value`` (money per success)
    is a number; for a revenue objective it defaults to the number in the scenario's one value."""
    out: dict[str, Any] = {}
    if "=" not in raw:
        if len(fields) != 1:
            raise CliError("--scenario %r names no placeholder, and the offer has %d." % (raw, len(fields)),
                           code="invalid_scenario", exit_code=USAGE,
                           hint="Give each: --scenario %s." % ",".join("%s=..." % f for f in fields or ["price"]))
        out[fields[0]] = raw.strip()
    else:
        for part in _PAIR.split(raw):
            k, _, v = part.partition("=")
            out[k.strip()] = v.strip()
    if "value" in out:
        try:
            out["value"] = float(str(out["value"]).replace(",", "").lstrip("$"))
        except ValueError:
            raise CliError("value=%r is not a number." % out["value"], code="invalid_scenario",
                           exit_code=USAGE) from None
    elif revenue and len(fields) == 1:
        nums = re.findall(r"\d+(?:[.,]\d+)*", str(out.get(fields[0], "")))
        if len(nums) == 1:
            out["value"] = float(nums[0].replace(",", ""))
    return out


def cmd_experiment(args: argparse.Namespace) -> int:
    fields = re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", args.offer)
    revenue = args.objective == "revenue"
    scenarios = [scenario_arg(s, fields, revenue) for s in args.scenario or []]
    if args.scenarios:
        data = read_json(args.scenarios, "scenarios")
        scenarios += list(data if isinstance(data, list) else data.get("scenarios") or [])
    anchor = None
    if args.anchor:
        sid, sep, share = args.anchor.rpartition("=")
        try:
            anchor = {"scenario": sid.strip() or None, "share": float(share)} if sep else {"share": float(share)}
        except ValueError:
            raise CliError("--anchor %r is not SCENARIO=SHARE." % args.anchor, code="invalid_anchor", exit_code=USAGE,
                           hint="For example --anchor 49=4 (4% say yes at the first scenario today).") from None
    spec = _drop_none({"type": "experiment", "offer": args.offer, "scenarios": scenarios, "decision": args.decision,
                       "options": _options(args.options), "success": args.success, "objective": args.objective,
                       "reference": args.reference, "anchor": _drop_none(anchor) if anchor else None,
                       "elicitation": args.elicitation, "context": read_text_arg(args.context, "context")})
    return execute(args, spec)


def cmd_market(args: argparse.Namespace) -> int:
    body = read_json(args.spec, "market spec")
    spec = {**body, "type": "market", **_drop_none({"periods": args.periods, "draws": args.draws, "seed": args.seed})}
    return execute(args, spec)


def cmd_sim_run(args: argparse.Namespace) -> int:
    spec = read_json(args.spec, "simulation spec")
    if not isinstance(spec, dict) or not spec.get("type"):
        raise CliError("%s is not a simulation spec: a JSON object with a \"type\"." % args.spec, code="invalid_spec",
                       exit_code=USAGE, hint="For example {\"type\": \"survey\", \"questions\": [{\"text\": \"...\", "
                       "\"options\": [\"Yes\", \"No\"]}]}.")
    return execute(args, spec, default_population=False)


def cmd_sim_estimate(args: argparse.Namespace) -> int:
    args.estimate = True
    return cmd_sim_run(args)


def cmd_sim_get(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        if args.wait:
            return follow(sp, args, args.simulation_id, None)
        return show(sp, args, sp.simulations.get(args.simulation_id), None)


def cmd_sim_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.simulations.list(type=args.type, status=args.status, limit=args.limit)
    if args.json:
        emit_json({"data": [s.raw for s in page.data], "next_cursor": page.next_cursor})
    elif not page.data:
        print("No simulations yet. Start one: supposing survey -q 'Would you pay $9 a month for this?' -o Yes No")
    else:
        print(table([[s.id, s.type, s.status, "%d/%d" % (s.calls.done, max(s.calls.planned, s.calls.max)),
                      "$%.4f" % s.spent_usd, (s.summary or s.name)[:70]] for s in page.data],
                    ["id", "type", "status", "calls", "cost", "result"], right={3, 4}))
    return OK


def cmd_sim_calls(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.simulations.calls(args.simulation_id, kind=args.kind, key_prefix=args.key, limit=args.limit)
    if args.json:
        emit_json({"data": [c.raw for c in page.data], "next_cursor": page.next_cursor})
        return OK
    _print_calls([c.raw for c in page.data])
    if page.next_cursor:
        print("More: --json shows next_cursor, or narrow with --kind and --key.")
    return OK


def cmd_sim_cancel(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        sim = sp.simulations.cancel(args.simulation_id)
    if args.json:
        emit_json(sim.raw)
    else:
        print(status_line(sim.raw))
    return OK


def cmd_sim_types(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        kinds = sp.simulations.types()
    if args.json:
        emit_json({"data": kinds})
    else:
        print("\n".join(kinds))
    return OK


# --- chats: supposing ask, supposing chats ----------------------------------------------------------------------------
def _chat_population(args: argparse.Namespace) -> tuple[str, Any]:
    kind, value = population_ref(args)
    if kind == "none":
        raise CliError("A chat is with a population.", code="usage", exit_code=USAGE,
                       hint="Pass --population library:<id>, a saved population's id, or who they are in one line.")
    return kind, value


def _chat_footer(chat_id: str, msg: ChatMessage, model: dict[str, Any] | None) -> list[str]:
    answered = sum(1 for s in msg.segments if s.status == "done")
    head = [model_label({**model, "level": model.get("level")})] if model else []
    lines = [" · ".join(head + ["%d call%s" % (answered, "" if answered == 1 else "s"), "$%.4f" % msg.spent_usd,
                                    "chat %s" % chat_id]),
             "Reply in this chat: supposing ask --chat %s \"...\"" % chat_id]
    if msg.simulation_id:
        lines.append("The calls behind it: supposing sim calls %s" % msg.simulation_id)
    return lines


def print_message(msg: ChatMessage) -> None:
    print(msg.summary or status_line({"status": msg.status, "calls": {}}))
    body = chat_lines(msg.raw)
    if body:
        print()
        print("\n".join(body))


def cmd_ask(args: argparse.Namespace) -> int:
    """A message to a population: estimate, confirm, start the chat (free) or reply in one, then wait for every
    segment's replies."""
    text = (args.message or "").strip()
    if not text:
        raise CliError("The message is empty.", code="usage", exit_code=USAGE,
                       hint="For example: supposing ask \"Would you pay $9 a month for this?\"")
    if args.chat and (args.population or args.segments or args.model):
        raise CliError("A chat keeps the population and the model it started with.", code="usage",
                       exit_code=USAGE, hint="Leave out --population, --segment and --model, or start a new chat by "
                       "leaving out --chat.")
    with _client(args) as sp:
        model: dict[str, Any] | None = None
        if args.chat:
            chat = sp.chats.get(args.chat)
            model = chat.model
            who = chat.population_name or "the population"
            est = sp.chats.estimate(text, chat_id=chat.id, segment_ids=args.only)
            kind, population, chosen = "chat", None, None
        else:
            kind, population = _chat_population(args)
            chosen = parse_model(args.model)
            who = _who({}, kind, population)
            est = sp.chats.estimate(text, population=population, model=chosen, segment_ids=args.only)
        # Who is asked by name with its segments (one call each), and the model, as every other estimate line says.
        if est.population_name:
            who = est.population_name + (" (%d segments)" % est.calls if est.calls > 1 else "")
        if est.model.get("model") or est.model.get("provider"):
            who += " with %s" % model_label(est.model)
        line = "%s, %s" % (who, estimate_line(est.raw))
        if est.billed and est.balance_usd is not None:
            line += "; balance $%.2f" % est.balance_usd
        short = _blocker(sp, est) if est.blockers else None
        if args.estimate:
            blocked = ({"code": short.code, "message": short.message, "hint": short.hint, **(short.extra or {})}
                       if short else None)
            if args.json:
                emit_json({"estimate": est.raw, "can_send": blocked is None, "blocked_by": blocked})
            else:
                info("Estimate: %s" % line)
                info("Can't send yet: %s %s" % (short.message, short.hint or "") if short else
                     "Send it: the same command without --estimate.")
            return OK
        if short:
            raise short
        confirm(args, line, (est.max_usd or 0) == 0, what="message", verb="send", rerun_hint="")
        if kind != "chat":
            made = sp.chats.create(population, model=chosen)
            chat_id, model = made.id, made.model
        else:
            chat_id = args.chat
        sent = sp.chats.send(chat_id, text, wait=False, segment_ids=args.only)
        args.interrupt_hint = "The replies keep coming on the server. Read them: supposing chats get %s" % chat_id
        bar = ProgressLine()
        msg = sp.chats.wait(chat_id, sent.id, poll_interval=1.0, on_progress=lambda m: bar.update(
            "%s · %d of %d segments answered" % (m.status, sum(1 for s in m.segments if s.status != "pending"),
                                                    len(m.segments))))
        bar.end()
        if args.json:
            emit_json({"chat_id": chat_id, "message": msg.raw, "estimate": est.raw})
        else:
            print_message(msg)
            print()
            print("\n".join(_chat_footer(chat_id, msg, model)))
    return OK if msg.status == "done" else RUN_FAILED


def cmd_chats_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        page = sp.chats.list(limit=args.limit)
    if args.json:
        emit_json({"data": [c.raw for c in page.data], "next_cursor": page.next_cursor})
        return OK
    if not page.data:
        info("No chats yet. Start one: supposing ask \"Would you pay $9 a month for this?\"")
        return OK
    print(table([[c.id, c.title, c.population_name or c.population_id or "", str(c.message_count),
                  c.updated_at.strftime("%Y-%m-%d %H:%M") if c.updated_at else ""] for c in page.data],
                ["ID", "TITLE", "POPULATION", "MESSAGES", "UPDATED"]))
    return OK


def cmd_chats_get(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        chat = sp.chats.get(args.chat_id)
    if args.json:
        emit_json(chat.raw)
        return OK
    print("%s · %s · %s" % (chat.title, chat.population_name or chat.population_id or "a population",
                                    model_label({**chat.model, "level": chat.model.get("level")})))
    if chat.segments:
        print("Segments: %s (ask only some: --only <id>)" % ", ".join(
            "%s (%s)" % (s.get("id"), s.get("name")) for s in chat.segments))
    for msg in chat.messages:
        print()
        print("> " + msg.text)
        print()
        print_message(msg)
    print()
    print("Reply in this chat: supposing ask --chat %s \"...\"" % chat.id)
    return OK


def cmd_chats_delete(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        sp.chats.delete(args.chat_id)
    if args.json:
        emit_json({"deleted": args.chat_id})
    else:
        info("Deleted chat %s." % args.chat_id)
    return OK


# --- populations ----------------------------------------------------------------------------------------------------
def cmd_populations_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        rows = [] if args.library else [
            {"id": p.id, "name": p.name, "description": p.description, "segments": p.n_segments, "validated": None,
             "source": (p.source or {}).get("kind")} for p in sp.populations.iter()]
        lib = [{"id": p.id, "name": p.name, "description": p.description, "segments": p.n_segments,
                "validated": p.validated, "source": p.source} for p in sp.populations.library()]
    if args.json:
        emit_json({"data": rows + lib})
        return OK
    if rows:
        print(table([[r["id"], str(r["segments"]), source_words({"source": {"kind": r["source"]}}), r["name"]]
                     for r in rows], ["yours", "segments", "source", "name"], right={1}))
        print()
    print(table([[r["id"], str(r["segments"]), r["name"]] for r in lib], ["starter", "segments", "name"], right={1}))
    if lib:
        print()
        print("Ask them: supposing ask \"...\" --population %s" % lib[0]["id"])
    return OK


def _population_for_show(args: argparse.Namespace) -> dict[str, Any]:
    ref = args.population_ref
    if ref.lower().endswith(".json") and not (ref.startswith(LIBRARY_PREFIX) or UUID_RE.match(ref)):
        body = read_json(ref, "population")
        return {"id": None, **body} if isinstance(body, dict) else {"id": None}
    with _client(args) as sp:
        p = sp.populations.get(ref)
    return {"id": p.id, **p.body(), "library": p.library, "validated": p.validated, "track_record": p.track_record}


def cmd_populations_get(args: argparse.Namespace) -> int:
    p = _population_for_show(args)
    if args.json:
        emit_json(p)
        return OK
    src = p.get("source") or {}
    print("%s%s" % (p.get("name") or "(no name)", "  %s" % p["id"] if p.get("id") else ""))
    print(p.get("description") or "")
    print("Source: %s" % source_words(p))
    links = "  ".join("%s: %s" % (k, src[v]) for k, v in (("Dataset", "url"), ("Paper", "paper"), ("Licence", "licence_url"))
                      if src.get(v))
    for line in (src.get("attribution"), links):  # a starter's: where its data came from, as the app shows it
        if line:
            print(line)
    segs = p.get("segments") or []
    if segs:
        total = sum(float(s.get("weight") or 1) for s in segs) or 1.0
        print()
        print(table([[s.get("name") or s.get("id"), pct(float(s.get("weight") or 1) / total),
                      (s.get("description") or "")[:90]] for s in segs], ["segment", "share", "description"],
                    right={1}))
        facts = [(s.get("name") or s.get("id"), s["facts"]) for s in segs if s.get("facts")]
        if facts:
            print()
            print("Known about each segment (shown to the model in every call for it):")
            for name, known in facts:
                print("  %s: %s" % (name, "; ".join(str(f) for f in known)))
    if p.get("personas"):
        print()
        print("%d personas." % len(p["personas"]))
    if p.get("size"):
        print("Stands for %s people." % f"{p['size']:,}")
    return OK


def _built_population(args: argparse.Namespace) -> dict[str, Any]:
    """A population from a .json file or from flags. The API checks it when it is saved or simulated."""
    if args.file:
        body = read_json(args.file, "population")
        if not isinstance(body, dict):
            raise CliError("%s is not a population: a JSON object with a description and segments." % args.file,
                           code="invalid_population", exit_code=USAGE)
        if args.segments:
            raise CliError("--segment builds a population from flags; %s has its own." % args.file, code="usage",
                           exit_code=USAGE)
        if args.name:
            body["name"] = args.name
        if args.description:
            body["description"] = args.description
    else:
        if not args.description:
            raise CliError("Describe who they are: --description \"...\" (or pass a .json file).", code="usage",
                           exit_code=USAGE, hint="For example --description \"US adults who cook at home\" "
                           "--segment \"Young couples=...\" --segment \"Families=...\"")
        body = described(args.description, _segments(args.segments) or None, name=args.name or "")
    if args.size:
        body["size"] = args.size
    if not body.get("name"):
        body["name"] = args.name or str(body.get("description") or "Population")[:80]
    return body


def cmd_populations_create(args: argparse.Namespace) -> int:
    body = _built_population(args)
    if args.out:
        args.out.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.json:
            emit_json({"path": str(args.out), "population": body})
        else:
            print("Wrote %s. Ask them: supposing ask \"...\" --population %s" % (args.out, args.out))
        return OK
    with _client(args) as sp:
        saved = sp.populations.create(body)
    if args.json:
        emit_json(saved.raw)
    else:
        print(saved.id)
        info("Saved \"%s\" (%d segments). Ask them: supposing ask \"...\" --population %s"
             % (saved.name, saved.n_segments, saved.id))
    return OK


def cmd_populations_delete(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        sp.populations.delete(args.population_id)
    if args.json:
        emit_json({"deleted": args.population_id})
    else:
        print("Deleted population %s. Simulations made from it keep their copy." % args.population_id)
    return OK


def cmd_populations_generate(args: argparse.Namespace) -> int:
    spec = _drop_none({"type": "population", "brief": read_text_arg(args.brief, "brief"),
                       "segments": _options(args.segment_names), "max_segments": args.max_segments,
                       "per_segment": args.per_segment, "material": _material(args),
                       "name": args.population_name, "size": args.size})
    return execute(args, spec, default_population=False)


def keep_population(args: argparse.Namespace, result: dict[str, Any] | None) -> str | None:
    """`populations generate --out FILE`: write the population the simulation made, and say how to use it.
    `personas more`: say where the new people went."""
    out = getattr(args, "out", None)
    pop = (result or {}).get("population") if (result or {}).get("type") == "population" else None
    if not pop:
        return None
    done = result or {}
    if done.get("added_to"):
        return "Added %d personas to population %s: supposing personas list %s" % (
            int(done.get("added_count") or 0), done["added_to"], done["added_to"])
    if out is None:
        return "Keep it: the same command with --out pop.json, then supposing populations create pop.json"
    out.write_text(json.dumps(pop, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return "Wrote %s. Edit it, then simulate it (--population %s) or save it: supposing populations create %s" % (
        out, out, out)


def cmd_populations_import(args: argparse.Namespace) -> int:
    rows = _rows(args.file)
    name = args.name or args.file.stem.replace("_", " ").replace("-", " ").strip() or "Customers"
    with _client(args) as sp:
        saved = sp.populations.import_table(rows, args.by, name, personas=not args.no_personas,
                                            named_by=args.named_by, description=args.description, bins=args.bins,
                                            size=args.size)
    if args.json:
        emit_json(saved.raw)
        return OK
    print(saved.id)
    info("Saved \"%s\": %d segments from %s rows%s. Ask them: supposing ask \"...\" --population %s"
         % (saved.name, saved.n_segments, f"{len(rows):,}", ", %d personas, your customers" % saved.n_personas
            if saved.n_personas else "", saved.id))
    return OK


def _rows(path: Path) -> list[dict[str, Any]]:
    from ..cloud.sim import read_rows

    if not path.exists():
        raise CliError("No file %s." % path, code="usage", exit_code=USAGE)
    try:
        rows = read_rows(path)
    except (ValueError, UnicodeDecodeError) as exc:
        raise CliError("Can't read %s: %s" % (path, exc), code="usage", exit_code=USAGE,
                       hint="A .csv with a header row, or a .json list of objects.") from None
    if not rows:
        raise CliError("%s has no rows." % path, code="usage", exit_code=USAGE)
    return rows


def _attrs(raw: list[str] | None) -> dict[str, str] | None:
    if not raw:
        return None
    out = {}
    for item in raw:
        k, sep, v = item.partition("=")
        if not sep or not k.strip():
            raise CliError("--attr is KEY=VALUE, e.g. --attr plan=Pro; got %r." % item, code="usage", exit_code=USAGE)
        out[k.strip()] = v.strip()
    return out


def _persona_line(p: dict[str, Any]) -> str:
    known = "; ".join("%s: %s" % kv for kv in (p.get("attributes") or {}).items()) if p.get("origin") == "own" else ""
    text = " ".join(str(p.get("description") or "").split()) or known
    return text[:90]


def cmd_personas_list(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        p = sp.populations.get(args.population_ref)
    body = p.body()
    personas = body.get("personas") or []
    if args.json:
        emit_json({"population": p.id, "personas": personas})
        return OK
    if not personas:
        print("No personas yet. Add your customers: supposing personas add %s customers.csv --segment-column plan"
              % p.id)
        return OK
    names = {s.get("id"): s.get("name") for s in body.get("segments") or []}
    print(table([[x.get("id") or "", x.get("name") or "", names.get(x.get("segment"), ""), x.get("origin") or "",
                  _persona_line(x)] for x in personas], ["id", "name", "segment", "origin", "about"]))
    return OK


def cmd_personas_add(args: argparse.Namespace) -> int:
    if args.file is None and not (args.description or args.attrs):
        raise CliError("Add a file of rows, or one person: --name, --segment and --description or --attr.",
                       code="usage", exit_code=USAGE,
                       hint="supposing personas add <population> customers.csv --segment-column plan")
    with _client(args) as sp:
        if args.file is not None:
            saved = sp.populations.add_personas(args.population_id, rows=_rows(args.file),
                                                segment_column=args.segment_column, named_by=args.named_by)
        else:
            one = _drop_none({"name": args.persona_name, "segment": args.segment, "description": args.description,
                              "attitude": args.attitude, "attributes": _attrs(args.attrs)})
            saved = sp.populations.add_personas(args.population_id, [one])
    if args.json:
        emit_json(saved.raw)
    else:
        info("%s now has %d personas. See them: supposing personas list %s" % (saved.name, saved.n_personas, saved.id))
    return OK


def cmd_personas_edit(args: argparse.Namespace) -> int:
    fields = _drop_none({"name": args.persona_name, "segment": args.segment, "description": args.description,
                         "attitude": args.attitude, "attributes": _attrs(args.attrs)})
    if not fields:
        raise CliError("Say what to change: --name, --segment, --description, --attitude or --attr.", code="usage",
                       exit_code=USAGE)
    with _client(args) as sp:
        saved = sp.populations.update_persona(args.population_id, args.persona_id, **fields)
    if args.json:
        emit_json(saved.raw)
    else:
        info("Changed %s." % args.persona_id)
    return OK


def cmd_personas_remove(args: argparse.Namespace) -> int:
    with _client(args) as sp:
        for pid in args.persona_ids:
            sp.populations.remove_persona(args.population_id, pid)
    if args.json:
        emit_json({"removed": args.persona_ids})
    else:
        info("Removed %s." % ", ".join(args.persona_ids))
    return OK


def cmd_personas_more(args: argparse.Namespace) -> int:
    fill: Any = args.count
    if args.only:
        fill = {seg: args.count for seg in args.only}
    args.population, args.segments = args.population_id, None
    return execute(args, {"type": "population", "fill": fill}, default_population=False)


# --- the parser -----------------------------------------------------------------------------------------------------
Adder = Callable[..., argparse.ArgumentParser]


class _ExamplesFormatter(argparse.HelpFormatter):
    """Wraps the description as usual and keeps the examples' lines as written."""

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        if text.startswith("examples:"):
            return "".join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)


def examples(p: argparse.ArgumentParser, *lines: str) -> None:
    p.formatter_class = _ExamplesFormatter
    p.epilog = "examples:\n" + "\n".join("  " + line for line in lines)


def add_commands(add: Adder) -> None:
    """Register the simulation commands on the `supposing` parser (cli.build_parser)."""
    r = add("ask", cmd_ask, "chat with a population: a few people of each segment answer in their own words; on "
            "a yes/no question, each segment's lean beside everyone's")
    r.add_argument("message", help="what you ask or show them, in quotes")
    r.add_argument("--chat", "-c", metavar="ID", help="reply in a chat: its earlier messages are their context "
                   "(default: start a new chat)")
    r.add_argument("--only", action="append", metavar="SEGMENT_ID", help="ask only this segment, by id (see "
                   "`supposing chats get <id>` or `supposing populations get <id>`); repeat for each. Default: "
                   "every segment")
    g = r.add_argument_group("who you talk to (a new chat)")
    g.add_argument("--population", "-p", metavar="REF", help="library:<id> (see `supposing populations list`), a "
                   "saved population's id, a .json file, or a one-line description such as \"US adults who cook at "
                   "home\" (default: %s)" % DEFAULT_POPULATION)
    g.add_argument("--segment", dest="segments", action="append", metavar="NAME=DESCRIPTION",
                   help="a segment of a described population, e.g. \"Under 35=Adults aged 18 to 34\"; repeat for each")
    g.add_argument("--model", "-m", help="a level: %s, one model each (default quick)" % LEVELS_TEXT)
    g = r.add_argument_group("spend")
    g.add_argument("--estimate", "--dry-run", dest="estimate", action="store_true",
                   help="show the calls and the cost, then stop: nothing is spent")
    g.add_argument("-y", "--yes", action="store_true", help="send without asking, even if it costs money")
    examples(r, "supposing ask 'Would you pay $5 a month for free next-day delivery?' -p library:online-shoppers",
             "supposing ask --chat <id> 'What would make it worth it?'    # the same people, with the chat so far",
             "supposing chats get <id>                                     # the whole chat",
             "For shares you can quote, run a survey: supposing survey -q 'Would you pay $5?' -o Yes No")

    r = add("survey", cmd_survey, "ask a population one question or a questionnaire: the share choosing each option, "
            "by segment, beside the population asked as one group; themes with quotes for open questions")
    r.add_argument("questionnaire", type=Path, nargs="?", help="a .json file (a list of questions, or {questions, "
                   "material, context, anchors}), or a .txt file with one question per line: \"Text\" (open), "
                   "\"Text | A | B\" (choice), \"Text | scale 1-5\"")
    g = r.add_argument_group("one question, without a file")
    g.add_argument("--question", "-q", metavar="TEXT", help="the question, in quotes")
    g.add_argument("--options", "-o", nargs="+", metavar="OPTION", help="the answers to choose from: --options Yes,No "
                   "or --options Yes No \"Not sure\" (none: an open question, answered in words)")
    g.add_argument("--type", choices=["choice", "yes_no", "scale", "open"], help="the question type (default: from "
                   "the options)")
    g.add_argument("--min", type=int, help="a scale's lowest point (default 1)")
    g.add_argument("--max", type=int, help="a scale's highest point (default 5)")
    g.add_argument("--anchor", metavar="SHARE", help="a real number you already know, to pin the level: the first "
                   "option's share (--anchor 38), every option's (38,62), or Yes=38")
    r.add_argument("--voices", type=_whole, help="personas per segment who answer in their own words (default 2, "
                   "0 for none)")
    r.add_argument("--context", metavar="TEXT|FILE", help="the situation people are in, in words or a .md/.txt file")
    r.add_argument("--material", metavar="TEXT|FILE|URL", help="something people are shown first: text, a file, an "
                   "image, or a web page")
    run_flags(r)
    examples(r, "supposing survey -q 'Would you pay $9 a month for this?' -o Yes No -p library:online-shoppers",
             "supposing survey -q '...' -o Yes No --anchor 38 --estimate    # pin the level; see the cost first",
             "supposing survey questions.txt -p library:online-shoppers",
             "  questions.txt:  Would you try it? | Yes | No",
             "                  How likely are you to recommend it? | scale 0-10",
             "                  What would stop you?")

    r = add("variants", cmd_variants, "test 2 to 50 variants (headlines, ads, messages): their order with rank ranges, "
            "who could be first, and preferences by segment")
    r.add_argument("variants", nargs="*", metavar="VARIANT", help="the variants: text in quotes, an image file (PNG, "
                   "JPEG, WebP or GIF), or an image with its words: \"ad.png | Flat tyre? Fixed by tonight\"")
    r.add_argument("--file", type=Path, help="a text file with one variant per line, written the same way")
    r.add_argument("--decision", required=True, help="what people decide, e.g. \"Which would you click?\"")
    r.add_argument("--context", metavar="TEXT|FILE", help="where they see them")
    r.add_argument("--no-segments", action="store_true", help="skip the preferences by segment")
    run_flags(r)
    examples(r, 'supposing variants "Flat tyre? Fixed by tonight" "Bike repair, done right" '
             '--decision "Which ad would you click?"',
             'supposing variants ad-a.png ad-b.png "ad-c.png | Your bike, serviced while you work" '
             '--decision "Which ad would you click?"')

    r = add("react", cmd_react, "show a population material (text, an image, a page) and read what each persona "
            "understood, trusted, objected to and would do")
    r.add_argument("materials", nargs="+", metavar="MATERIAL", help="1 to 6 materials: text in quotes, a .md/.txt/"
                   ".html file (a .md file's first line \"# Title\" names it), an image file (PNG, JPEG, WebP or GIF), "
                   "or a web address (fetched from this machine)")
    r.add_argument("--task", help="what people are doing when they see it, e.g. \"scrolling a news feed\"")
    r.add_argument("--question", action="append", metavar="QUESTION", help="your own questions instead of the "
                   "default six: \"Text\", \"Text | A | B\" or \"Text | scale 1-5\"; repeat for each")
    r.add_argument("--per-segment", type=_positive_int, help="personas per segment (default 3)")
    r.add_argument("--samples", type=_positive_int, help="readings per persona and material (default 1)")
    run_flags(r)
    examples(r, 'supposing react landing.md "Save 50% on your first box." --task "scrolling a news feed"',
             "supposing react https://example.com/pricing ad.png -p library:online-shoppers --per-segment 2")

    r = add("experiment", cmd_experiment, "compare one offer in 2 to 12 scenarios (prices, offers): the share saying "
            "yes in each, by segment, against the reference, and which could be best")
    r.add_argument("--offer", required=True, help="the offer with {placeholders}, e.g. \"A meal kit at {price} a "
                   "week\"")
    r.add_argument("--scenario", action="append", metavar="VALUES", help="one scenario: price=$49,value=49, or just "
                   "$49 when the offer has one placeholder; value is the money per success (for a revenue objective "
                   "it defaults to the number in the value); repeat for each")
    r.add_argument("--scenarios", type=Path, metavar="FILE.json", help="the scenarios as a JSON list instead")
    r.add_argument("--decision", required=True, help="the question each person answers, e.g. \"Would you subscribe?\"")
    r.add_argument("--options", nargs="+", metavar="OPTION", help="its answers (default Yes, No)")
    r.add_argument("--success", help="the answer that counts (default: the first option)")
    r.add_argument("--objective", choices=["share", "revenue"], help="what to maximise (default share)")
    r.add_argument("--reference", metavar="SCENARIO", help="the scenario the others are compared with (default: the "
                   "first)")
    r.add_argument("--anchor", metavar="SCENARIO=SHARE", help="a share you know for one scenario, e.g. 49=4")
    r.add_argument("--elicitation", choices=["joint", "separate"], help="joint (default): one call judges every "
                   "scenario, so the curve is consistent; separate: one survey per scenario")
    r.add_argument("--context", metavar="TEXT|FILE", help="the situation people are in")
    run_flags(r)
    examples(r, 'supposing experiment --offer "A meal kit at {price} a week" --scenario \'$49\' --scenario \'$59\' '
             '--scenario \'$69\' --decision "Would you subscribe?" --objective revenue',
             "supposing experiment --offer '{plan} for {price} a month' --scenario 'plan=Basic,price=$9,value=9' "
             "--scenario 'plan=Pro,price=$19,value=19' --decision 'Would you buy it?'")

    r = add("market", cmd_market, "simulate a market over time: customers and revenue per offer, by segment, "
            "with bands, in each scenario")
    r.add_argument("spec", type=Path, metavar="SPEC.json", help="the market: category, offers, start, scenarios, "
                   "objective (see %s/simulations/market)" % SIM_DOCS_URL)
    r.add_argument("--periods", type=_positive_int, help="how many periods to simulate (default 12)")
    r.add_argument("--draws", type=_positive_int, help="Monte Carlo draws (default 200)")
    r.add_argument("--seed", type=int, help="seed for the draws; the same seed and replies give the same bands "
                   "(default 0)")
    run_flags(r)

    pops = add("populations", lambda a: _missing_sub(a, "populations"), "who is simulated: the starter library and "
               "your own populations").add_subparsers(dest="sub", required=True, metavar="command")
    r = add("list", cmd_populations_list, "the starter library and your workspace's populations", pops)
    r.add_argument("--library", action="store_true", help="only the starter library")
    r = add("get", cmd_populations_get, "one population: its segments, their shares, and where it came from", pops)
    r.add_argument("population_ref", metavar="REF", help="library:<id>, a saved population's id, or a .json file")
    r = add("create", cmd_populations_create, "save a population in your workspace, from a .json file or flags "
            "(--out writes the file instead)", pops)
    r.add_argument("file", type=Path, nargs="?", metavar="FILE", help="a population as JSON (name, description, "
                   "segments, personas)")
    r.add_argument("--name", help="its name")
    r.add_argument("--description", help="who they are, in one line")
    r.add_argument("--segment", dest="segments", action="append", metavar="NAME=DESCRIPTION", help="a segment; repeat "
                   "for each (they count equally; set weights in a .json file)")
    r.add_argument("--size", type=_positive_int, help="how many real people it stands for (for counts and revenue)")
    r.add_argument("--out", type=Path, metavar="FILE.json", help="write it to a file instead of saving it")
    r = add("delete", cmd_populations_delete, "delete one of your populations (simulations keep their copy)", pops)
    r.add_argument("population_id")
    r = add("generate", cmd_populations_generate, "a population from a brief: the model proposes segments and "
            "personas for you to edit", pops)
    r.add_argument("brief", help="who you want to simulate, in a sentence or a paragraph, or a .md/.txt file")
    r.add_argument("--segments", dest="segment_names", nargs="+", metavar="NAME", help="the segments to fill "
                   "(default: the model proposes them)")
    r.add_argument("--per-segment", type=_positive_int, help="personas per segment (default 3)")
    r.add_argument("--material", metavar="TEXT|FILE|URL", help="a page or document the brief is about")
    r.add_argument("--max-segments", type=_positive_int, help="the most segments the model may propose (default 6)")
    r.add_argument("--population-name", metavar="NAME", help="the population's name (default: from the brief)")
    r.add_argument("--size", type=_positive_int, help="how many real people it stands for")
    r.add_argument("--out", type=Path, metavar="FILE.json", help="write the population to a file, to edit and use")
    run_flags(r, population=False, repeats=False)
    examples(r, 'supposing populations generate "US adults with a first dog, deciding whether to pay for training" '
             '--out dogs.json', "supposing ask \"Would you book a trainer?\" --population dogs.json")

    r = add("import", cmd_populations_import, "a population from a table of real people (customers, respondents): "
            "segments by a column, weights from row counts, and each row a persona you own", pops)
    r.add_argument("file", type=Path, metavar="FILE", help="a .csv (a header row, one row per person) or a .json list")
    r.add_argument("--by", nargs="+", required=True, metavar="COLUMN", help="the one or two columns that make the "
                   "segments (numbers are cut into bins)")
    r.add_argument("--name", help="its name (default: the file's)")
    r.add_argument("--description", help="who they are, in one line")
    r.add_argument("--no-personas", action="store_true", help="segments only: don't keep each row as a persona")
    r.add_argument("--named-by", metavar="COLUMN", help="the column that names each person (default: one called "
                   "name, first name, customer...)")
    r.add_argument("--bins", type=_positive_int, help="groups a column of numbers is cut into (default 3)")
    r.add_argument("--size", type=_positive_int, help="how many real people it stands for")
    examples(r, "supposing populations import customers.csv --by plan",
             "supposing ask 'Would you pay $5 more for same-day repairs?' --population <id>")

    ps = add("personas", lambda a: _missing_sub(a, "personas"), "the people of a population: your own customers and "
             "generated ones; they are the voices, the segments give the numbers").add_subparsers(
        dest="sub", required=True, metavar="command")
    r = add("list", cmd_personas_list, "a population's personas: id, name, segment, origin (own or generated)", ps)
    r.add_argument("population_ref", metavar="POPULATION", help="a saved population's id, or library:<id>")
    r = add("add", cmd_personas_add, "add your own: rows of a .csv or .json file (one persona per row), or one person "
            "from flags", ps)
    r.add_argument("population_id", metavar="POPULATION")
    r.add_argument("file", type=Path, nargs="?", metavar="FILE", help="rows: customers, interviewees, respondents")
    r.add_argument("--segment-column", metavar="COLUMN", help="with a file: the column naming each row's segment")
    r.add_argument("--named-by", metavar="COLUMN", help="with a file: the column that names each person")
    _persona_flags(r)
    examples(r, "supposing personas add <population> customers.csv --segment-column plan",
             "supposing personas add <population> --name \"Dana, 41, baker\" --segment Pro --description "
             "\"Orders weekly; hates hidden fees\"")
    r = add("edit", cmd_personas_edit, "change one persona: only the flags given", ps)
    r.add_argument("population_id", metavar="POPULATION")
    r.add_argument("persona_id", metavar="PERSONA")
    _persona_flags(r)
    r = add("remove", cmd_personas_remove, "remove personas by id", ps)
    r.add_argument("population_id", metavar="POPULATION")
    r.add_argument("persona_ids", nargs="+", metavar="PERSONA")
    r = add("more", cmd_personas_more, "write more people like a population's own (generated; costs model calls) "
            "and add them to it", ps)
    r.add_argument("population_id", metavar="POPULATION")
    r.add_argument("--count", type=_positive_int, default=3, help="how many more per segment, 1 to 8 (default 3)")
    r.add_argument("--only", nargs="+", metavar="SEGMENT", help="only these segments (ids or names)")
    run_flags(r, population=False, repeats=False)
    examples(r, "supposing personas more <population> --count 2 --estimate")

    s = add("sim", lambda a: _missing_sub(a, "sim"), "any simulation from its JSON spec, and the simulations in your "
            "workspace").add_subparsers(dest="sub", required=True, metavar="command")
    r = add("run", cmd_sim_run, "start a simulation from its JSON spec (an object with a \"type\") and wait for "
            "its result", s)
    r.add_argument("spec", type=Path, metavar="SPEC.json")
    run_flags(r)
    r = add("estimate", cmd_sim_estimate, "a spec's calls and cost, without running it", s)
    r.add_argument("spec", type=Path, metavar="SPEC.json")
    run_flags(r)
    r = add("get", cmd_sim_get, "one simulation: its sentence, cautions and numbers (partial while it runs)", s)
    r.add_argument("simulation_id")
    r.add_argument("--wait", action="store_true", help="follow it until it finishes")
    r.add_argument("--with-calls", action="store_true", help="also show every call and its reply")
    r = add("list", cmd_sim_list, "your workspace's simulations, newest first", s)
    r.add_argument("--type", help="only this type (survey, variants, ..., or chat for a chat's messages)")
    r.add_argument("--status", choices=["queued", "running", "done", "failed", "canceled"])
    r.add_argument("--limit", type=int, default=20)
    r = add("calls", cmd_sim_calls, "a simulation's replies: who answered and what they said", s)
    r.add_argument("simulation_id")
    r.add_argument("--kind", help="only calls of this kind (shares, voice, themes, ...)")
    r.add_argument("--key", metavar="PREFIX", help="only calls whose key starts with this, e.g. shares/q1")
    r.add_argument("--limit", type=int, default=50)
    r = add("cancel", cmd_sim_cancel, "stop a simulation; the calls made so far, and the result they give, are kept", s)
    r.add_argument("simulation_id")
    add("types", cmd_sim_types, "the simulation types the API runs", s)

    c = add("chats", lambda a: _missing_sub(a, "chats"), "your chats with populations (send a message with "
            "supposing ask)").add_subparsers(dest="sub", required=True, metavar="command")
    r = add("list", cmd_chats_list, "your workspace's chats, the latest message first", c)
    r.add_argument("--limit", type=int, default=20)
    r = add("get", cmd_chats_get, "a chat in full: every message and every reply", c)
    r.add_argument("chat_id")
    r = add("delete", cmd_chats_delete, "delete a chat and its messages", c)
    r.add_argument("chat_id")


def _persona_flags(r: argparse.ArgumentParser) -> None:
    r.add_argument("--name", dest="persona_name", help="who they are in a few words, e.g. \"Dana, 41, baker\"")
    r.add_argument("--segment", help="the segment's id or name")
    r.add_argument("--description", help="what you know about them, in words")
    r.add_argument("--attitude", help="enthusiast, pragmatist, sceptic, indifferent, or your own words")
    r.add_argument("--attr", dest="attrs", action="append", metavar="KEY=VALUE", help="a fact as a field, e.g. "
                   "plan=Pro; repeat for each (replaces the persona's fields on edit)")


def _missing_sub(args: argparse.Namespace, name: str) -> int:
    raise CliError("Which %s command?" % name, code="usage", exit_code=USAGE, hint="See `supposing %s --help`." % name)

