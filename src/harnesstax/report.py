"""The HarnessTax report of a session (analysis.py) as text at most formatting.WIDTH columns wide: plain, in a
terminal's colors, or as HTML for the dashboard. Also its summary in one line, for a status line."""

from __future__ import annotations

import html
import re

from .formatting import (PALETTES, dollars, html_styles, listing, paint, paint_spans, parts_table, percent, plural,
                         printable, short_number, shorten, terminal_styles, wrap)
from .session import LABELS

TITLES = ("Where the cost goes", "First request", "Tools", "Context growth", "Subagents", "Calls by role", "Notes")
NO_CALLS = "HarnessTax: this session has no model calls yet."

# The groups in the order "Where the cost goes" lists them, and the title of a group whose parts are listed under
# it (None: each part on its own). The table is the overview's (formatting.parts_table), with its bars.
TABLE_GROUPS = (("prefix", "Prefix"), ("user", None), ("context", "Accumulated context"), ("other", None),
                ("output", None))
LABEL, COST, SHARE = 42, 13, 8  # the columns of "First request": a label, an amount, its percentage of the whole
# The tools table: the tool and its calls, then the cost of its definition, of its calls, of its outputs, and the
# total. A tool whose name does not fit beside its calls has the name on a line of its own, above its numbers: a
# name cut short could read as another tool's. At most TOOL_ROWS + 1 tools get a row; with more, TOOL_ROWS do, and
# a row sums the rest. (An amount takes at most 7 characters: cents below $100, whole dollars from there.)
TOOL_NAME = 27
TOOL_COLUMNS = (("definition", 10), ("calls", 8), ("outputs", 9), ("total", 8))
TOOL_ROWS = 5
# Under the tools never called: at most this many names on a line, then how many more; and at most this many MCP
# servers on lines of their own, then the rest on one line.
NEVER_CALLED_NAMES, NEVER_CALLED_SERVERS = 5, 3
COST_KEYS = ("definition_cost", "calls_cost", "outputs_cost", "cost")  # a tool's costs, in the columns' order
# The most characters of a tool call's description: in the most expensive output, and in a repeated call.
OUTPUT_LABEL, REPEAT_LABEL = 30, 60
ROLES = {"auxiliary": "compaction"}  # a role as "Calls by role" names it: each auxiliary request is a compaction's
UUID7 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[0-9a-f]{4}-[0-9a-f]{12}")
MCA_ID = re.compile(r"ses_[0-9a-f]{12}[0-9A-Za-z]{14}")


def render(r: dict, theme: str | None = None, body: bool = False) -> str:
    """The report as text; with a `theme` ("dark", "light", or "unknown" for a background nobody knows), in that
    palette's colors. The rest of the text keeps the terminal's own color, unless `body`: Claude Code shows a hook's
    message in its warning color, which only an explicit color replaces. With the theme "html", as HTML: each
    colored piece is a span whose class names its role (title, waste, hot, muted), for a page to color.
    "Where the cost goes" draws a bar on each row that stands for a group of parts, as the overview does: in the
    group's color with a theme, in plain blocks without one, and none in HTML. In color, a bar of the whole cost,
    split into the groups, stands above it."""
    if not calls(r):
        return NO_CALLS  # a harness writes its log before the first call
    money = dollars if r["unit"] == "$" else _tokens
    colored = theme not in (None, "html")  # in a terminal's colors
    table = parts_table(_parts(r), r["total"], money, bars=theme != "html", split=colored)
    if not colored:  # its rows as text, as the report's other lines
        table = ["".join(text for text, _ in row) for row in table]
    lines = [f"HarnessTax · {r['harness']} session {short_id(r['session'])} · "
             f"{', '.join(r['models']) or 'unknown model'}"]
    lines.append(_headline(r, money))
    lines += ["", *table]
    lines += _first_request(r)
    lines += _tools(r, money)
    lines += _growth(r)
    lines += _subagents(r, money)
    if r["notes"]:
        lines += ["", "Notes"] + [f"  - {n}" for n in r["notes"]]
    # What comes from the log, before any color of the report's own. (The table's rows hold only the report's words.)
    lines = [printable(line) if isinstance(line, str) else line for line in lines]
    if theme is None:
        return "\n".join(wrap(line) for line in lines)
    styles = html_styles() if theme == "html" else terminal_styles(PALETTES[theme], body)
    escape = html.escape if theme == "html" else str
    out, section = [], ""
    for i, line in enumerate(lines):
        if not isinstance(line, str):  # a row of the table in color: each piece in its role
            out.append(paint_spans([(text, styles[role]) for text, role in line]))
            continue
        section = next((t for t in TITLES if line.startswith(t)), section)  # the last title so far
        title, title_role, role = _line_roles(i, line, section)
        out.append(paint(wrap(line), title, styles[title_role], styles[role], escape))
    return "\n".join(out)


def _line_roles(index: int, line: str, section: str) -> tuple[int, str, str]:
    """What a line shows: the length of its title, the title's role and the role of the rest."""
    if index == 0:  # HarnessTax · the session · its models
        return len("HarnessTax"), "title", "muted"
    if index == 1:  # the total
        return 0, "", "headline"
    title = next((t for t in TITLES if line.startswith(t)), None)
    if title:
        title += ":" if line[len(title):].startswith(":") else ""
        if line.startswith("Context growth: after"):
            return len(title), "title", "hot"
        return len(title), "title", "muted" if title == "Where the cost goes" else "text"  # its column names
    if re.match(r"  [0-9,]+ never called", line):
        return 0, "", "waste"
    if line.startswith("  Most expensive"):
        return 0, "", "hot"
    if section == "Notes" or line.split() == [name for name, _ in TOOL_COLUMNS]:  # the tools table's head
        return 0, "", "muted"
    return 0, "", "text"


def summary(r: dict) -> str:
    """One line, for a status line or a notification."""
    money = dollars if r["unit"] == "$" else _tokens
    group_shares = {p["group"]: 0.0 for p in r["parts"]}
    for p in r["parts"]:
        group_shares[p["group"]] += p["share"]
    shares = " · ".join(f"{g} {percent(group_shares.get(g, 0))}" for g in ("prefix", "context", "output"))
    text = f"{money(r['total'])} · {shares}"
    s = r["subagents"]
    if s["started"]:
        text += f" · {plural(s['started'], 'subagent')} " + ("(no price)" if _unpriced(s) else percent(s["share"]))
    if r["tools"]["count"]:
        text += f" · {len(r['tools']['never_called'])}/{r['tools']['count']} tools unused"
    return text


def short_id(session: str) -> str:
    """The start of a session's id that tells it from the others, as `--session-id` takes it: 8 characters, 18
    of an id that starts with the time (UUIDv7: Codex's and Pi's), or 20 of an MCA id (`ses_` + 12 hex countdown
    digits + 4 random chars). Its first 8 are the same for the sessions of a minute (or weeks for MCA); the next
    characters are random."""
    if MCA_ID.fullmatch(session):
        return session[:20]
    return session[:18] if UUID7.fullmatch(session.lower()) else session[:8]


def calls(r: dict) -> int:
    """How many model calls the session made."""
    return sum(v["calls"] for v in r["roles"].values())


def _headline(r: dict, money) -> str:
    """The second line: the cost, the calls, the subagents and the compactions."""
    subs, c = r["subagents"]["started"], r["compactions"]
    text = f"{money(r['total'])}{' at API prices' if r['unit'] == '$' else ''} · {plural(calls(r), 'model call')}"
    text += f" · {plural(subs, 'subagent')}" if subs else " · no subagents"
    return text + (f" · {plural(c, 'compaction')}" if c else " · no compactions")


def _unpriced(s: dict) -> bool:
    """Whether the subagents' cost is $0 only because some of their models have no price."""
    return bool(s["unpriced"]) and not s["cost"]


def _parts(r: dict) -> list[dict]:
    """The rows of "Where the cost goes" (formatting.parts_table): each part of the cost, under its group's title
    when the group has several and a title; else at the top, where it stands for its group, with a bar of its own.
    The output says how much of it is reasoning, in the overview's words."""
    rows = []
    for key, title in TABLE_GROUPS:
        parts = [p for p in r["parts"] if p["group"] == key]
        under = bool(title) and len(parts) > 1
        if under:
            rows.append({"group": key, "depth": 0, "label": title, "cost": sum(p["cost"] for p in parts)})
        for p in parts:
            label = p["label"]
            if p["part"] == "output" and p.get("reasoning") and p["cost"]:
                label += f" ({p['reasoning'] / p['cost']:.0%} reasoning)"
            rows.append({"group": key, "depth": int(under), "label": label, "cost": p["cost"]})
    return rows


def _first_request(r: dict) -> list[str]:
    """The first request's parts, in tokens; under the instructions (and under tool definitions that come from
    more than one source), where they come from. Its tools are counted out of the session's, which later requests
    can add to (tools loaded on the way, a subagent's own)."""
    first = r["first_request"]
    if not first:
        return []
    title = f"First request: {first['tokens']:,} tokens"
    if first.get("mid_conversation"):
        title += " (this log starts mid-conversation)"
    names = {"tool_defs": "Tool definitions", "instructions": f"Instructions {r['harness']} adds",
             "user": "User prompt"}
    lines = ["", title]
    for part, tokens in sorted(first["by_part"].items(), key=lambda kv: -kv[1]):
        name = names.get(part) or LABELS.get(part, part)
        if part == "tool_defs" and first["tools_declared"]:
            n, count = first["tools_declared"], r["tools"]["count"] or 0
            name += f" ({n} of {count} tools)" if count > n else f" ({plural(n, 'tool')})"
        lines.append(_row(name, f"{tokens:,.0f}", tokens / first["tokens"] if first["tokens"] else 0, 2))
        sources = {"instructions": first["instructions_by_source"],
                   "tool_defs": first["tool_tokens_by_source"]}.get(part, {})
        if part == "instructions" or len(sources) > 1:
            lines += [_row(source, f"{n:,.0f}", None, 4) for source, n in top(sources)]
    return lines


def _tools(r: dict, money) -> list[str]:
    """One row per tool, with its calls and the cost of its definition, its calls and its outputs; then the tools
    never called, and the outputs sent again most."""
    t = r["tools"]
    used, never = t["by_tool"], t["never_called"]
    cost = f"{money(t['cost'])} ({percent(t['share'])})"
    if t["calls"]:
        called = sum(1 for row in used if row["calls"])  # not the outputs whose call the log does not keep
        tools = f"{called} of {t['count']} tools" if never else plural(called, "tool")
        head = f"Tools: {plural(t['calls'], 'call')} to {tools}, {cost}"
    elif never:
        head = f"Tools: none called; their definitions cost {cost}"
    else:
        head = "Tools: none called"
    lines = ["", head]
    known = never is not None  # whether the log keeps the tool definitions
    if used or never:
        lines.append(" " * (2 + TOOL_NAME) + "".join(f"{name:>{w}}" for name, w in TOOL_COLUMNS))
    shown = used if len(used) <= TOOL_ROWS + 1 else used[:TOOL_ROWS]
    for row in shown:
        lines += _tool_row(tool_name(row["name"]), plural(row["calls"], "call"), row, money, known)
    if len(shown) < len(used):
        rest = {k: sum(row[k] for row in used[TOOL_ROWS:]) for k in COST_KEYS}
        lines += _tool_row(f"{len(used) - TOOL_ROWS} more called", "", rest, money, known)
    if never:
        cost = t["never_called_cost"]
        lines += _tool_row(f"{len(never)} never called", "", {"definition_cost": cost, "cost": cost}, money, known)
        lines += [f"    {line}" for line in never_called(never, t["unused_servers"])]
    elif not known:
        lines.append("  Never called: unknown (this log does not keep the tool definitions)")
    if t["outputs"]:
        top = t["costliest_outputs"][0]
        if top["cost"]:
            label = shorten(top["label"], OUTPUT_LABEL)
            what = f"{tool_name(top['tool'])} {label!r}" if label else tool_name(top["tool"])
            lines.append(f"  Most expensive output: {what}, {short_number(top['tokens'])} tokens sent "
                         f"{_times(top['sends'])}, {money(top['cost'])}")
    return lines


def never_called(never: list[dict], unused_servers: dict[str, dict]) -> list[str]:
    """The tools never called, a line for each place they come from, named as "First request" names it: the
    harness's own tools first, then each MCP server's, the most expensive first. A line names the tools, the most
    expensive first, or says "all N tools" for a server none of whose tools was called."""
    by_source: dict[str, list[str]] = {}
    for n in never:  # the most expensive first
        by_source.setdefault(n["source"], []).append(tool_name(n["name"], server=False))
    servers = [s for s in by_source if s != "built-in"]
    lines = [f"Built-in: {listing(by_source['built-in'], NEVER_CALLED_NAMES)}"] if "built-in" in by_source else []
    shown = servers if len(servers) <= NEVER_CALLED_SERVERS + 1 else servers[:NEVER_CALLED_SERVERS]
    for server in shown:
        names = by_source[server]
        if server in unused_servers and len(names) > 1:
            lines.append(f"{server}: all {len(names)} tools")
        else:
            lines.append(f"{server}: {listing(names, NEVER_CALLED_NAMES)}")
    if len(shown) < len(servers):
        rest = servers[len(shown):]
        lines.append(f"{plural(len(rest), 'more MCP server')}: "
                     f"{listing([s.removeprefix('MCP ') for s in rest], NEVER_CALLED_NAMES)}")
    return lines


def _tool_row(name: str, calls: str, row: dict, money, definition: bool) -> list[str]:
    """A row of the tools table: the tool and its calls, then its costs; blank where a cost is 0, "-" where the log
    does not keep it. A name that does not fit beside its calls goes whole on a line of its own, above the row."""
    cost = [_cell(money, row[k]) if row.get(k) else "" for k in COST_KEYS]
    if not definition:
        cost[0] = "-"
    numbers = "".join(f"{c:>{w}}" for c, (_, w) in zip(cost, TOOL_COLUMNS))
    if len(name) + 1 + len(calls) <= TOOL_NAME:
        return [f"  {name:<{TOOL_NAME - len(calls)}}{calls}{numbers}"]
    return [f"  {name}", f"  {calls:>{TOOL_NAME}}{numbers}"]


def _cell(money, x: float) -> str:
    """An amount in a narrow column: whole dollars from $100 up; tokens without their unit, which the headline
    gives."""
    if money is _tokens:
        return short_number(x)
    return f"${x:,.0f}" if x >= 100 else money(x)


def top(values: dict[str, float], n: int = 4) -> list[tuple[str, float]]:
    """The `n` largest values (already sorted), and the rest summed as "k more"; all of them if only one is left."""
    items = list(values.items())
    if len(items) <= n + 1:
        return items
    return items[:n] + [(f"{len(items) - n} more", sum(v for _, v in items[n:]))]


def _growth(r: dict) -> list[str]:
    """When the accumulated context overtook the prefix, and how much the input grew."""
    g = r["growth"]
    if not g:
        return []
    if g["crossover_call"]:
        head = (f"Context growth: after {g['crossover_call']:,} of {plural(g['calls'], 'call')}, the accumulated "
                "context had already cost more than the prefix.")
    else:
        head = f"Context growth: over {plural(g['calls'], 'call')}, the prefix cost more than the accumulated context."
    ratio = g["last_input"] / g["first_input"] if g["first_input"] else 0
    largest = f"; the largest call sent {g['max_input']:,}" if g["max_input"] > g["last_input"] else ""
    return ["", head, f"  The last call sent {g['last_input']:,} input tokens, {ratio:.1f}x the first{largest}."]


def _subagents(r: dict, money) -> list[str]:
    """The subagents by type and the tool calls they repeated; then the calls by role."""
    s = r["subagents"]
    roles = sorted(r["roles"].items(), key=lambda kv: kv[0] != "main")
    calls = " · ".join(f"{v['calls']:,} {ROLES.get(k, k)}" for k, v in roles)
    if not s["started"]:
        return ["", "Subagents: none", f"Calls by role: {calls}"]
    if _unpriced(s):
        cost = f"no price ({listing(s['unpriced_models'])})" if s["unpriced_models"] else "no price"
    else:
        cost = f"{money(s['cost'])} ({percent(s['share'])})"
    lines = ["", f"Subagents: {s['started']:,} started, {plural(s['calls'], 'call')}, {cost}"]
    for name, t in list(s["by_type"].items())[:5]:
        calls_text = plural(t["calls"], "call")
        spent = "no price" if t["calls"] and t["unpriced"] == t["calls"] else money(t["cost"])
        lines.append(f"  {shorten(name, 22):<22}{t['started']:>5} started{calls_text:>14}{spent:>11}")
    if s["repeated_tool_calls"]:
        lines.append(f"  {plural(s['repeated_tool_calls'], 'subagent tool call')} repeated a call another agent had "
                     f"made (outputs cost {money(s['repeated_output_cost'])}), e.g. "
                     f"{shorten(s['repeat_examples'][0], REPEAT_LABEL)}")
    lines.append(f"Calls by role: {calls}")
    return lines


def tool_name(name: str, server: bool = True) -> str:
    """A tool's name as a person reads it: an MCP tool (mcp__server__tool) as 'tool (server)', or only 'tool'."""
    if name.startswith("mcp__") and name.count("__") >= 2:
        _, where, tool = name.split("__", 2)
        return f"{tool} ({where})" if server else tool
    return name


def _times(n: float) -> str:
    """How many times, rounded: 'once', '3 times'."""
    n = round(n)
    return "once" if n == 1 else f"{n:,} times"


def _row(label: str, value: str, share: float | None, indent: int) -> str:
    """A row of a table: a label, a value (dollars or tokens) and its share, if any ("<1%" for a share that rounds
    to 0 but is not nothing)."""
    share_text = f"{percent(share):>{SHARE}}" if share is not None else ""
    return f"{' ' * indent}{label:<{LABEL - indent}}{value:>{COST}}" + share_text


def _tokens(x: float) -> str:
    """Tokens, for a session whose models have no price."""
    return f"{short_number(x)} tok"
