"""The dashboard: one HTML page over every session on this host.

The page stands alone (no network, no libraries): the charts are drawn here, and a few lines of JavaScript show what a
mark stands for on hover and keyboard focus, switch a section between harnesses, and sort and page the sessions. Each
session opens to its own report, drawn as figures and tables.

Every colour has one meaning. The parts of the cost wear the colours of the HarnessTax paper's figures: the prefix
blue, the user prompts a lighter blue, the accumulated context gold and the output teal; "Other" is a grey hatch,
so that it takes no fifth colour. Red is money spent on nothing. Ink, a softer ink for explanations and a grey for
column heads and axes carry the rest; bars that are not parts of the cost (what each agent spent) are neutral grey,
the one that matters most in ink. One tint shows what the pointer is over, a darker one what is selected or open, a
light grey outline what you can change (the menus, the sort buttons), a fading edge a table that scrolls sideways,
and an ink outline where the keyboard is. Type has one role per style too: the total large and bold, section heads
bold, the names that lead a row bold, values and text regular, and explanations small.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from . import prices
from .analysis import local_day
from .formatting import dollars, percent, plural, shorten
from .overview import PARTS_SHOWN, date_range
from .report import COST_KEYS, calls, never_called, short_id, tool_name, top
from .session import GROUP_LABELS, LABELS, group

e = html.escape  # every text that comes from a log (folders, models, tool names) goes through e() into the page
PAGE = 10  # sessions per page
TOOLS_SHOWN = 12  # a harness's tools table shows this many; a button shows the rest
SESSION_TOOLS = 8  # a session's tools table shows this many; a button shows the rest
WEEKLY_AFTER = 60  # days: over a longer range, the cost chart has a column per week instead of per day
PROJECT_WIDTH = 30  # characters of a session's folder; a longer one keeps its end, which names the project
OUTPUT_WIDTH = 64  # characters of what a tool output came from (a command); the whole is in its tooltip
SEGMENT_MIN = 3.0  # SVG units: a part of a column shorter than this is not drawn; the column's tooltip and table list it
THIN_MIN = 0.015  # a session's split bar leaves out parts under this share, which would be slivers
ROLES = {"main": "main", "subagent": "subagent", "auxiliary": "compaction"}  # a role as "Calls by role" names it
DEFINITIONS = [("Prefix", "sent again with every call."),  # what each holds is in the table under the bars
               ("Accumulated context", "grows with every call."),
               ("Other", "compaction requests, input not in the log.")]


def write(summary: dict, reports: list[dict], path: Path, notes: list[str], where: str = "on this host") -> Path:
    """Write the dashboard to `path`, and return it. The page is written beside it first and then takes its place
    in one step, so that a browser reloading the link never gets half a page; only you can read it."""
    if path.parent == prices.home():  # where the link shows it
        prices.private_home()
    else:  # a file of your choosing (--out), in a folder of yours
        path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    # (errors="replace": a "?" for what is no character, such as a byte of a file name that is not UTF-8)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8",
                   errors="replace") as f:
        f.write(page(summary, reports, notes, where))
    os.replace(part, path)
    return path


def page(summary: dict, reports: list[dict], notes: list[str], where: str = "on this host") -> str:
    """The dashboard of the sessions found `where` ("on this host", or in the folders given): the total, then a
    section each for where the cost goes, the cost by week, the sessions, the tools and the subagents. A menu at the
    head of a section shows it for all harnesses or one; tools and subagents belong to a harness, so their menus list
    only the harnesses."""
    by_path = {r["path"]: r for r in reports}
    a = summary["all"]
    each = [(_id(h), h, s) for h, s in summary["harnesses"].items()]
    every = [("all", "All harnesses", a)] + (each if len(each) > 1 else [])
    body = [_hero(f"Sessions {where}", a, notes), _cost(every), _time(every, a["days"]),
            _sessions(a["sessions_list"], by_path, every), _tools(each), _subagents(each, by_path)]
    now = datetime.now()
    values = {"body": "\n".join(b for b in body if b), "made": e(f"{now:%b} {now.day}, {now.year} at {now:%H:%M}")}
    # One pass over the template, so that text from the logs is never taken for a placeholder.
    return re.sub(r"\{(body|made)\}", lambda m: values[m.group(1)], TEMPLATE)


def _id(harness: str) -> str:
    """A harness's id in the page, safe in any attribute: 'Claude Code' -> 'claude-code'."""
    return re.sub(r"[^a-z0-9]+", "-", harness.lower()).strip("-")


def _section(key: str, title: str, choices: list[tuple], body: str, head: str = "") -> str:
    """A section: its head, with the menu of `choices` (key, name, sums) when there is more than one, then `body`.
    `head` adds attributes to the title."""
    return (f'<section id="{key}" aria-labelledby="{key}-title"><div class="head">'
            f'<h2 id="{key}-title"{head}>{e(title)}</h2>{_menu(key, title, choices)}</div>\n{body}\n</section>')


def _menu(key: str, title: str, choices: list[tuple]) -> str:
    """The menu that shows a section for all harnesses or one, with its label for screen readers; none for a single
    choice."""
    if len(choices) < 2:
        return ""
    options = "".join(f'<option value="{k}">{e(name)}</option>' for k, name, _ in choices)
    return (f'<label class="vh" for="{key}-pick">{e(title)}: harness</label>'
            f'<span class="pick"><select id="{key}-pick" data-pick="{key}">{options}</select></span>')


def _panels(choices: list[tuple], render) -> str:
    """What a section shows for each choice of its menu, the first shown and the others hidden until chosen."""
    return "".join(f'<div class="panel" data-for="{k}"{" hidden" if i else ""}>{render(k, name, s)}</div>'
                   for i, (k, name, s) in enumerate(choices))


def _hero(kicker: str, s: dict, notes: list[str] = ()) -> str:
    """The page's head: where and when, the total cost, how many sessions and calls it covers, and what the total
    leaves out. The notes stand next to the total they qualify, in the ink people read, not in grey small print."""
    out = (f'<p class="kicker">{e(kicker)} · {e(date_range(s["first"], s["last"]))}</p>'
           f'<p class="hero">{e(dollars(s["total"]))}</p>'
           f'<p class="sub">at API prices, across {e(plural(s["sessions"], "session"))} and '
           f'{e(plural(s["calls"], "model call"))}</p>')
    if notes:
        out += '<div class="notes">' + "".join(f"<p>{e(n)}</p>" for n in notes) + "</div>"
    return out


def _cost(every: list[tuple]) -> str:
    """Where the cost goes, in one column: a bar for all harnesses and one for each; under them, the menu, and the
    parts of the cost of the harness it picks. The menu stands right above what it changes: the bars stay. The
    head of the page and the bars already give each total, so nothing here says them again."""
    bars = "".join(_bar_row("All" if k == "all" else name, s["groups"], s["total"]) for k, name, s in every)
    menu = _menu("cost", "Where the cost goes", every)
    detail = _panels(every, lambda k, name, s: _parts_table(s["parts"], s["reasoning"], s["total"]))
    return _section("cost", "Where the cost goes", [], _legend() + _definitions() + f'<div class="bars">{bars}</div>'
                    + (f'<div class="picker">{menu}</div>' if menu else "") + detail)


def _dl(items: list[tuple[str, str, str]], cls: str) -> str:
    """Numbers at a glance: each a name over its value, with a line of detail under some, whose items separated by
    " · " stay whole when the line wraps."""
    def detail(text: str) -> str:
        return " · ".join(f'<span class="nw">{e(item)}</span>' for item in text.split(" · "))

    rows = []
    for name, value, more in items:
        small = f"<small>{detail(more)}</small>" if more else ""
        rows.append(f"<div><dt>{e(name)}</dt><dd>{e(value)}{small}</dd></div>")
    return f'<dl class="{cls}">' + "".join(rows) + "</dl>"


def _legend() -> str:
    """The colour of each group of parts, in the order the bars and columns stack them."""
    return '<p class="legend">' + "".join(f'<span><i class="sw {g}" aria-hidden="true"></i>{e(name)}</span>'
                                          for g, name in GROUP_LABELS.items()) + "</p>"


def _definitions() -> str:
    """What the groups whose names don't explain themselves are, said once, in one line under the legend, in small
    type."""
    return '<p class="defs">' + " ".join(f"<b>{e(term)}:</b> {e(text)}" for term, text in DEFINITIONS) + "</p>"


def _tip(title: str, rows: list[tuple[str, str, str]]) -> str:
    """What a mark's tooltip shows: a title, then a row per item (the class of its key, a name and a value), as JSON
    that the page's script turns into text; nothing in it is ever read as HTML."""
    return e(json.dumps({"title": title, "rows": rows}))


def _bar_row(label: str, groups: dict, total: float, name: str = "", with_total: bool = True) -> str:
    """A tall bar split into the parts of the cost, drawn to scale. Each part prints its share where the share fits
    (the page hides the ones that don't) and shows its amount on hover and keyboard focus; arrow keys move between
    the parts, so that the bar is one stop for the Tab key. Its total stands at its end, unless not `with_total`."""
    blocks = []
    for g, group_name in GROUP_LABELS.items():
        cost = groups.get(g, 0.0)
        if not cost or not total:
            continue
        share, value = cost / total, f"{dollars(cost)} · {percent(cost / total)}"
        text = f"<span>{e(percent(share))}</span>" if g != "other" else ""  # a share on a hatch would be unreadable
        blocks.append(f'<div class="block {g}" style="flex:{share:.6f} 1 0px" role="img" '
                      f'aria-label="{e(group_name)}: {e(value)}" data-tip="{_tip(label or name, [(g, group_name, value)])}">'
                      f"{text}</div>")
    head = f'<span class="bar-label">{e(label)}</span>' if label else ""
    end = f'<span class="bar-value">{e(dollars(total))}</span>' if with_total else ""
    if label:
        cls = ""
    elif with_total:
        cls = " no-label"
    else:  # the bar alone
        cls = " only"
    return (f'<div class="bar-row{cls}">{head}'
            f'<div class="tall" role="group" aria-label="{e(label or name)}: {e(dollars(total))}" data-roving>'
            f'{"".join(blocks)}</div>{end}</div>')


def _thin(groups: dict, total: float) -> str:
    """A thin bar split into the parts of a session's cost, rounded only at its two ends. Its numbers are in the
    session's report, so a screen reader skips it."""
    shown = [g for g in GROUP_LABELS if total and groups.get(g, 0) / total >= THIN_MIN]
    whole = sum(groups[g] for g in shown)  # the parts shown fill the bar, so that both of its ends are round
    blocks = "".join(f'<i class="{g}" style="flex:{groups[g] / whole:.6f} 1 0px"></i>' for g in shown)
    return f'<span class="thin" aria-hidden="true">{blocks}</span>'


def _parts_table(parts: dict, reasoning: float, total: float) -> str:
    """Each group of parts in bold with its colour, its cost and share; under it, each of its parts, unless the
    group is a single part of the same name. The costliest group prints its share on its colour, as its bar does."""
    costs = {g: sum(parts.get(p, 0.0) for p in PARTS_SHOWN if group(p) == g) for g in GROUP_LABELS}
    top = max(costs, key=costs.get) if total else ""
    rows = []
    for g, name in GROUP_LABELS.items():
        shown = [p for p in PARTS_SHOWN if group(p) == g and parts.get(p)]
        if not shown:
            continue
        detail = ""
        if g == "output" and reasoning and parts.get("output"):
            detail = f"({reasoning / parts['output']:.0%} of it reasoning)"
        share = e(_share(costs[g], total))
        if g == top and g != "other":  # (a share on a hatch would be unreadable)
            share = f'<span class="pill {g}">{share}</span>'
        rows.append(f"<tr class=\"group\">{_lead(g, name, detail)}<td>{e(dollars(costs[g]))}</td><td>{share}</td></tr>")
        for p in shown:
            if LABELS.get(p, "Output") not in (name, "Output"):
                rows.append(_tr([LABELS[p], dollars(parts[p]), _share(parts[p], total)], "sub"))
    return f'<div class="hang">{_table(["Part", "Cost", "% cost"], rows, "parts")}</div>'


def _lead(g: str, name: str, detail: str = "") -> str:
    """The cell that leads a group's row: its colour, its name in bold, and a detail in regular type; a name that
    wraps hangs under its first line, not under the colour."""
    more = f' <span class="detail">{e(detail)}</span>' if detail else ""
    return f'<td class="lead"><i class="sw {g}" aria-hidden="true"></i>{e(name)}{more}</td>'


def _time(every: list[tuple], days: dict) -> str:
    """The cost by day, or by week over long ranges: a chart for all harnesses and one for each, all over the same
    dates, so that the menu changes the columns and not the axis under them."""
    if not days:
        return ""
    first, last = (date.fromisoformat(d) for d in (min(days), max(days)))
    weekly = (last - first).days > WEEKLY_AFTER

    def panel(key: str, name: str, s: dict) -> str:
        if not s["days"]:
            return '<p class="note">The logs give no dates.</p>'
        return _chart(s["days"], first, last, weekly)

    return _section("time", f"Cost by {'week' if weekly else 'day'}", every, _panels(every, panel))


def _chart(days: dict, first: date, last: date, weekly: bool) -> str:
    """A chart of cost by day or week, stacked by part in the legend's order from the axis up, so that the first
    part sits on the axis and 2-unit gaps separate the parts above it. Each column tells its parts, top first as
    stacked, on hover and keyboard focus; a table under the chart holds the same numbers."""
    bins = _bins(days, first, last, weekly)
    width, height, left, right, bottom, top = 880, 224, 64, 0, 30, 10  # the chart and its margins, in SVG units
    plot_w, plot_h = width - left - right, height - bottom - top
    peak = max(sum(b.values()) for b in bins.values()) or 1.0
    tick = _nice(peak / 4)  # about four grid lines
    ceiling = tick * math.ceil(peak / tick)
    band = plot_w / len(bins)
    bar = min(24.0, band * 0.72)  # a column, narrower than its band so that columns stand apart
    unit = "week" if weekly else "day"
    first_bin, last_bin = min(bins), max(bins)
    span = f"{first_bin:%b} {first_bin.day} to {last_bin:%b} {last_bin.day}"
    out = [f'<svg class="columns" viewBox="0 0 {width} {height}" role="group" data-roving '
           f'aria-label="Cost by {unit}, {span}; the table below lists it">']
    for k in range(int(round(ceiling / tick)) + 1):
        y = top + plot_h - plot_h * k * tick / ceiling
        out.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" aria-hidden="true">'
                   f"{e(_axis(k * tick))}</text>")
    labels = _label_positions(len(bins))
    table = []
    for i, (d, groups) in enumerate(bins.items()):
        x = left + i * band + (band - bar) / 2
        total = sum(groups.values())
        when = f"Week of {d:%b} {d.day}" if weekly else f"{d:%b} {d.day}"
        parts = [(g, GROUP_LABELS[g], dollars(groups[g])) for g in reversed(list(GROUP_LABELS)) if groups.get(g)]
        aria = f"{when}: {dollars(total)}" + "".join(f"; {name} {value}" for _, name, value in parts)
        out.append(f'<g class="col" role="img" aria-label="{e(aria)}" '
                   f'data-tip="{_tip(f"{when} · {dollars(total)}", parts)}">'
                   f'<rect class="hit" x="{left + i * band:.1f}" y="{top}" width="{band:.1f}" height="{plot_h}"/>')
        y = top + plot_h
        drawn = [g for g in GROUP_LABELS if groups.get(g, 0) / ceiling * plot_h >= SEGMENT_MIN]
        for j, g in enumerate(drawn):
            h = groups[g] / ceiling * plot_h
            gap = 2 if j else 0  # the gap sits under each part but the first, which stands on the axis
            out.append(_segment(g, x, y - h, bar, h - gap, rounded=j == len(drawn) - 1))
            y -= h
        out.append("</g>")
        if i in labels:  # the first and last dates start and end with their columns, so that neither is cut off
            if i == 0:
                anchor, at = "start", x
            elif i == len(bins) - 1:
                anchor, at = "end", x + bar
            else:
                anchor, at = "middle", x + bar / 2
            out.append(f'<text class="tick x" x="{at:.1f}" y="{top + plot_h + 18}" text-anchor="{anchor}" '
                       f'aria-hidden="true">{d:%b} {d.day}</text>')
        table.append(_tr([when] + [dollars(groups[g]) if groups.get(g) else "–" for g in GROUP_LABELS]
                         + [dollars(total) if total else "–"]))
    out.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{top + plot_h}" y2="{top + plot_h}"/></svg>')
    view = _scroll(_table(["Week of" if weekly else "Day", *GROUP_LABELS.values(), "Total"], table, "by-time"))
    return "".join(out) + f'<details class="fold"><summary>Show as a table</summary>{view}</details>'


def _bins(days: dict, first: date, last: date, weekly: bool) -> dict[date, dict]:
    """Each day's cost by group, summed by week (from Monday) if `weekly`; every day or week from `first` to `last`
    has a bin, empty or not."""
    bins: dict[date, dict] = {}
    step = timedelta(days=7 if weekly else 1)
    d = first - timedelta(days=first.weekday()) if weekly else first
    while d <= last:
        bins[d] = {}
        d += step
    for day, groups in days.items():
        x = date.fromisoformat(day)
        key = x - timedelta(days=x.weekday()) if weekly else x
        for g, cost in groups.items():
            bins[key][g] = bins[key].get(g, 0.0) + cost
    return bins


def _segment(g: str, x: float, y: float, w: float, h: float, rounded: bool) -> str:
    """A stacked segment; the top one has 4px rounded corners at its top."""
    if not rounded or h < 4:
        return f'<rect class="{g}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/>'
    r = min(4.0, w / 2)
    return (f'<path class="{g}" d="M{x:.1f},{y + h:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}'
            f'H{x + w - r:.1f}Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y + h:.1f}Z"/>')


def _label_positions(n: int, most: int = 7) -> set[int]:
    """Which of `n` columns get a date under them: all of them, or every k-th one counted back from the last, so
    that the newest always has its date and the gaps between dates are equal; at most `most` of them."""
    if n <= most:
        return set(range(n))
    step = math.ceil((n - 1) / (most - 1))
    return set(range(n - 1, -1, -step))


def _nice(x: float) -> float:
    """A round step at least x: 1, 2 or 5 times a power of ten."""
    power = 10 ** math.floor(math.log10(x)) if x > 0 else 1
    return next(m * power for m in (1, 2, 5, 10) if m * power >= x)


def _axis(x: float) -> str:
    """An amount on the chart's axis: $0, $0.05, $20, $1.5K."""
    if x >= 1000:
        return f"${x / 1000:g}K"
    return f"${x:g}" if x >= 1 or x == 0 else f"${x:.2g}"


def _sessions(rows: list[dict], by_path: dict, every: list[tuple]) -> str:
    """Every session, the most expensive first, PAGE to a page; the menu keeps one harness's, and the column of
    harnesses shows only when all are listed. Each row has a chevron, and the line above the rows says they open:
    a plain list did not look like something to click. A session's report is in the page once, under its row, in a
    template that the page's script draws the first time the row opens: drawn up front, the reports of every session
    made the page several times heavier."""
    head = [("harness", "Harness"), ("date", "Date"), ("project", "Project"), ("model", "Model"), ("calls", "Calls"),
            ("cost", "Cost"), ("split", "Split")]
    hint = '<span><span class="click">Click</span><span class="tap">Tap</span> a session to open its report.</span>'
    sort = ('<span class="sort">Sort by <button data-sort="cost" aria-pressed="true">cost</button>'
            '<button data-sort="date" aria-pressed="false">date</button></span>')
    out = [f'<p class="list-head">{hint}{sort}</p>',
           f'<div class="sessions with-harness" data-page="{PAGE}"><div class="srow shead">'
           + "".join(f'<span class="{k}">{e(h)}</span>' for k, h in head) + "</div>"]
    for i, row in enumerate(rows):
        r = by_path.get(row["path"])
        full, short = _project(row["cwd"])
        cells = [_cell("harness", row["harness"]), _date_cell(row["started"]), _cell("project", short, full),
                 _cell("model", ", ".join(row["models"]) or "–"), _cell("calls", f"{row['calls']:,}"),
                 _cell("cost", dollars(row["total"]))]
        hidden = " hidden" if i >= PAGE else ""  # past the first page
        template = f"<template>{_report(r, i)}</template>" if r else ""  # its report, drawn when it first opens
        out.append(f'<details class="session" data-harness="{_id(row["harness"])}" data-cost="{row["total"]:.6f}" '
                   f'data-date="{e(row["started"])}"{hidden}>'
                   f'<summary class="srow">{"".join(cells)}{_thin(row["groups"], row["total"])}</summary>'
                   f"{template}</details>")
    out.append('</div><nav class="pager" aria-label="Pages of sessions"></nav>')
    title = ' data-cost="Most expensive sessions" data-date="Newest sessions"'
    return _section("sessions", "Most expensive sessions", every, "\n".join(out), title)


def _date_cell(time: str) -> str:
    """A session's date; a phone leaves out its year, so that the row keeps room for the project."""
    day, _, year = _date(time).partition(", ")
    return f'<span class="date">{e(day)}{f"<span class=year>, {e(year)}</span>" if year else ""}</span>'


def _cell(column: str, text: str, whole: str = "") -> str:
    """A cell of a session's row; a shortened text carries its whole in a tooltip."""
    title = f' title="{e(whole)}"' if whole and whole != text else ""
    return f'<span class="{column}"{title}>{e(text)}</span>'


def _report(r: dict, n: int) -> str:
    """A session's report as a dashboard: its parts of the cost as a bar, its numbers at a glance, then tables of
    its parts, its first request, its tools and the outputs that cost the most, and a chart of what each agent
    spent; its notes last, in small type. `n` tells its tables from the other sessions'."""
    if not calls(r):
        return '<div class="report"><p class="note">This session has no model calls yet.</p></div>'
    groups: dict[str, float] = {}
    for p in r["parts"]:
        groups[p["group"]] = groups.get(p["group"], 0.0) + p["cost"]
    parts = {p["part"]: p["cost"] for p in r["parts"]}
    reasoning = next((p.get("reasoning") or 0.0 for p in r["parts"] if p["part"] == "output"), 0.0)
    meta = [f"{r['harness']} session {short_id(r['session'])}", ", ".join(r["models"]) or "unknown model",
            _project(r["cwd"])[0]]
    out = [f'<p class="meta">{e(" · ".join(meta))}</p>',
           f'<div class="bars">{_bar_row("", groups, r["total"], "This session", with_total=False)}</div>',
           _stats(r), _parts_table(parts, reasoning, r["total"]), _first_request(r), _session_tools(r, n)]
    if r["subagents"]["started"]:
        out.append(_agents("This session", r["roles"], r["subagents"], r["total"]))
    if r["notes"]:
        out.append('<div class="small">' + "".join(f"<p>{e(note)}</p>" for note in r["notes"]) + "</div>")
    return '<div class="report">' + "\n".join(o for o in out if o) + "</div>"


def _stats(r: dict) -> str:
    """A session's numbers at a glance: each a name over its value, with a line of detail under some."""
    roles = sorted(r["roles"].items(), key=lambda kv: kv[0] != "main")
    items = [("Model calls", f"{calls(r):,}",
              " · ".join(f"{v['calls']:,} {ROLES.get(k, k)}" for k, v in roles) if len(roles) > 1 else "")]
    s = r["subagents"]
    if s["started"]:
        spent = "no price" if s["unpriced"] and not s["cost"] else f"{dollars(s['cost'])} · {percent(s['share'])}"
        items.append(("Subagents", f"{s['started']:,}", spent))
    else:
        items.append(("Subagents", "none", ""))
    items.append(("Compactions", f"{r['compactions']:,}" if r["compactions"] else "none", ""))
    t = r["tools"]
    called = sum(1 for row in t["by_tool"] if row["calls"])
    if t["calls"] or t["count"]:
        of = f"{called} of {t['count']}" if t["count"] else f"{called}"
        items.append(("Tools called", of, f"{plural(t['calls'], 'call')} · {dollars(t['cost'])} · "
                                         f"{percent(t['share'])}"))
    g = r["growth"]
    if g:  # (how many calls the main agent made is under "Model calls")
        items.append(("Context overtook prefix", f"at call {g['crossover_call']:,}" if g["crossover_call"] else "never",
                      ""))
        ratio = g["last_input"] / g["first_input"] if g["first_input"] else 0
        largest = f" · the largest {g['max_input']:,}" if g["max_input"] > g["last_input"] else ""
        items.append(("Last call sent", f"{g['last_input']:,} tokens", f"{ratio:.1f}x the first{largest}"))
    return _dl(items, "stats")


def _first_request(r: dict) -> str:
    """The first request's tokens, grouped as the parts of the cost are, in the same order and colours: each group,
    then its parts, the largest first; under the instructions (and under tool definitions that come from more than
    one source), where they come from."""
    first = r["first_request"]
    if not first:
        return ""
    names = {"tool_defs": "Tool definitions", "instructions": f"Instructions {r['harness']} adds",
             "user": "User prompt"}  # the one prompt that the first request carries
    by_group: dict[str, list] = {}
    for part, tokens in sorted(first["by_part"].items(), key=lambda kv: -kv[1]):
        by_group.setdefault(group(part), []).append((part, tokens))
    rows = []
    for g, title in GROUP_LABELS.items():
        parts = by_group.get(g, [])
        if not parts:
            continue
        alone = len(parts) == 1 and LABELS.get(parts[0][0]) == title  # a group of one part of its own name
        tokens = sum(n for _, n in parts)
        name = names.get(parts[0][0], title) if alone else title
        rows.append(f'<tr class="group">{_lead(g, name)}<td>{tokens:,.0f}</td>'
                    f'<td>{e(_share(tokens, first["tokens"]))}</td></tr>')
        if alone:  # its row says it all
            continue
        for part, n in parts:
            label = names.get(part) or LABELS.get(part, part)
            if part == "tool_defs" and first["tools_declared"]:
                declared, count = first["tools_declared"], r["tools"]["count"] or 0
                label += f" ({declared} of {count} tools)" if count > declared else f" ({plural(declared, 'tool')})"
            rows.append(_tr([label, f"{n:,.0f}", _share(n, first["tokens"])], "sub"))
            sources = {"instructions": first["instructions_by_source"],
                       "tool_defs": first["tool_tokens_by_source"]}.get(part, {})
            if part == "instructions" or len(sources) > 1:
                rows += [_tr([source, f"{x:,.0f}", ""], "source") for source, x in top(sources)]
    total = f"{first['tokens']:,} tokens"
    mid = ' <span class="nw">(mid-conversation)</span>' if first.get("mid_conversation") else ""
    head = (f'<thead><tr><th>First request: <span class="nw">{e(total)}</span>{mid}</th><th>Tokens</th>'
            "<th>% tokens</th></tr></thead>")
    return f'<div class="hang"><table class="first">{head}<tbody>{"".join(rows)}</tbody></table></div>'


def _tools_head(first: str, count: str) -> str:
    """The head of a tools table: the tool and how often it was called, then what it cost."""
    return (f'<thead><tr><th rowspan="2">{e(first)}</th>{count}<th colspan="4" class="span">What it cost</th></tr>'
            '<tr class="second"><th>Definition</th><th>Calls</th><th>Outputs</th><th>Total</th></tr></thead>')


def _more(table: str, n: int, noun: str) -> str:
    """The button that shows the `n` rows of `table` past those it shows at first."""
    more = f"Show {plural(n, 'more ' + noun)}"
    return (f'<button class="more-button" aria-expanded="false" aria-controls="{table}" data-more="{e(more)}" '
            f'data-less="Show fewer {noun}s"><span>{e(more)}</span></button>')


def _session_tools(r: dict, n: int) -> str:
    """A session's tools: each with its calls and what its definition, its calls and its outputs cost; then, in
    red, the tools it never called and what sending their definitions cost; then the outputs that cost the most."""
    t = r["tools"]
    used, never = t["by_tool"], t["never_called"]
    out = []
    if used or never:
        known = never is not None  # whether the log keeps the tool definitions
        rows = []
        for i, row in enumerate(used):
            cost = [dollars(row[k]) if row[k] else "–" for k in COST_KEYS]
            if not known:  # the log keeps no tool definitions: what one cost is not known
                cost[0] = "–"
            rows.append(_tr([tool_name(row["name"]), f"{row['calls']:,}", *cost], "more" if i >= SESSION_TOOLS else ""))
        if len(used) > SESSION_TOOLS:  # the button sits above the tools never called, under the rows it shows
            more = _more(f"tools-s{n}", len(used) - SESSION_TOOLS, "tool")
            rows.append(f'<tr class="more-row"><td colspan="6">{more}</td></tr>')
        if never:
            cost = e(dollars(t["never_called_cost"]))
            rows.append(f'<tr class="waste"><td class="lead"><i class="dot waste" aria-hidden="true"></i>'
                        f'{e(plural(len(never), "tool"))} never called</td><td>0</td><td>{cost}</td><td>–</td>'
                        f"<td>–</td><td>{cost}</td></tr>")
        table, head = f"tools-s{n}", _tools_head("Tool", '<th rowspan="2">Times called</th>')
        out.append(_scroll(f'<table class="tools" id="{table}">{head}<tbody>{"".join(rows)}</tbody></table>'))
        if never:  # under the table, where a phone wraps it, rather than in a row that scrolls sideways with it
            out.append(f'<p class="small">{e(" · ".join(never_called(never, t["unused_servers"])))}</p>')
        if not known:  # (why is in the session's notes)
            out.append('<p class="small">Tools never called: not known for this session.</p>')
    outputs = [o for o in t["costliest_outputs"] if o["cost"]]
    if outputs:
        rows = [f'<tr><td title="{e(o["label"])}">{e(tool_name(o["tool"]))} '
                f'<span class="what">{e(shorten(o["label"], OUTPUT_WIDTH))}</span></td><td>{o["tokens"]:,.0f}</td>'
                f'<td>{o["sends"]:,.0f}</td><td>{e(dollars(o["cost"]))}</td></tr>' for o in outputs]
        out.append(_scroll(_table(["Most expensive tool output", "Tokens", "Times sent", "Cost"], rows, "outputs")))
    return "\n".join(out)


def _tools(each: list[tuple]) -> str:
    """Each harness's tools across its sessions."""
    if not each:
        return ""
    return _section("tools", "Tools", each, _panels(each, lambda k, name, s: _tools_table(s, k)))


def _tools_table(s: dict, key: str) -> str:
    """The tools the sessions called, with what each cost; then, in red, the tools no session called and what
    sending their definitions cost. Long lists stay one table, with the rest of the rows behind a button, so that
    their columns line up."""
    tools = s["tools"]
    if not tools:
        return '<p class="note">The logs hold no tool calls.</p>'
    used = [t for t in tools if t["called"]]
    never = [t for t in tools if t["declared"] and not t["called"]]
    count = '<th rowspan="2">Sessions that called it</th><th rowspan="2">Times called</th>'
    rows = [_tr([tool_name(t["name"]), f"{t['called']:,}", f"{t['calls']:,}",
                 *(dollars(t[k]) if t[k] else "–" for k in COST_KEYS)], "more" if i >= TOOLS_SHOWN else "")
            for i, t in enumerate(used)]
    out = [_scroll(f'<table class="tools" id="tools-{key}">{_tools_head("Tool", count)}<tbody>{"".join(rows)}'
                   "</tbody></table>")]
    if len(used) > TOOLS_SHOWN:
        out.append(_more(f"tools-{key}", len(used) - TOOLS_SHOWN, "tool"))
    if never:
        n, cost = len(never), sum(t["cost"] for t in never)
        out.append(f'<p class="waste-line"><i class="dot waste" aria-hidden="true"></i>{e(plural(n, "tool"))} '
                   f'never called: {"its definition" if n == 1 else "their definitions"} cost {e(dollars(cost))}.</p>')
        rows = [f"<tr><td>{e(tool_name(t['name']))}</td><td>{t['declared']:,}</td>"
                f'<td class="waste">{e(dollars(t["cost"]))}</td></tr>' for t in never]
        out.append(f'<details class="fold"><summary>Show {"it" if n == 1 else "them"}</summary>'
                   f"{_scroll(_table(['Tool', 'Sessions that declared it', 'Definition'], rows, 'never'))}</details>")
    if s["tools_unknown"]:
        n = s["tools_unknown"]
        out.append(f'<p class="small">{e(plural(n, "session"))} logged no tool definitions, so '
                   f'{"its" if n == 1 else "their"} unused tools are not counted.</p>')
    return "\n".join(out)


def _subagents(each: list[tuple], by_path: dict) -> str:
    """What each harness's main agent and subagents spent; no section when no session started a subagent."""
    if not any(s["subagents"]["started"] for _, _, s in each):
        return ""

    def panel(key: str, name: str, s: dict) -> str:
        if not s["subagents"]["started"]:
            return f'<p class="note">{e(name)} started no subagents.</p>'
        return _agents(name, _roles([by_path.get(row["path"]) for row in s["sessions_list"]]), s["subagents"],
                       s["total"])

    return _section("subagents", "Subagents", each, _panels(each, panel))


def _roles(reports: list[dict | None]) -> dict:
    """The calls and cost of each role (main, subagent, auxiliary) over some sessions' reports."""
    roles: dict[str, dict] = {}
    for r in reports:
        for k, v in (r or {}).get("roles", {}).items():
            row = roles.setdefault(k, {"calls": 0, "cost": 0.0})
            row["calls"] += v["calls"]
            row["cost"] += v["cost"]
    return roles


def _agents(name: str, roles: dict, sub: dict, total: float) -> str:
    """What the main agent and the subagents spent, as shares of the whole cost, each subagent type under them, then
    the compaction requests. Neutral bars, drawn to one scale: these are not parts of the cost, whose colours they
    leave alone; the costliest type in ink, its name in bold. A type none of whose calls has a price says so rather
    than cost nothing. Hover and keyboard focus tell each bar's numbers, and a table holds them all."""
    types = list(sub["by_type"].items())
    no_price = {k for k, t in types if t["calls"] and t.get("unpriced") == t["calls"]}
    priced = [(k, t["cost"]) for k, t in types if k not in no_price and t["cost"]]
    top = max(priced, key=lambda kv: kv[1])[0] if priced else None
    main, aux = roles.get("main", {"calls": 0, "cost": 0.0}), roles.get("auxiliary")
    rows = [("", "Main agent", None, main["calls"], main["cost"], False),
            ("", "Subagents", sub["started"], sum(t["calls"] for _, t in types), sub["cost"],
             bool(no_price) and not sub["cost"])]
    rows += [("sub", k, t["started"], t["calls"], t["cost"], k in no_price) for k, t in types]
    if aux and aux["calls"]:
        rows.append(("", "Compaction requests", None, aux["calls"], aux["cost"], False))
    bars, table = [], []
    for kind, label, started, n, cost, unpriced in rows:
        strong = kind == "sub" and label == top
        tone = "nb strong" if strong else "nb"
        share = "–" if unpriced else _share(cost, total)
        value = "no price" if unpriced else dollars(cost)
        counts = f"{int(n):,} model calls" + (f", {int(started):,} started" if started is not None else "")
        aria = f"{label}: {value}" + ("" if unpriced else f", {share} of the cost") + f"; {counts}"
        tip_rows = [(tone, "", value) if unpriced else (tone, "of the cost", f"{value} · {share}"),
                    ("", "model calls", f"{int(n):,}")]
        if started is not None:
            tip_rows.append(("", "started", f"{int(started):,}"))
        tip = _tip(label, tip_rows)
        width = f'<i class="{tone}" style="width:{cost / total * 100:.3f}%"></i>' if cost and total else ""
        bars.append(f'<div class="arow{" sub" if kind else ""}{" strong" if strong else ""}" role="img" '
                    f'aria-label="{e(aria)}" data-tip="{tip}"><span class="aname">{e(label)}</span>'
                    f'<span class="track">{width}</span><span class="aval">{e(value)}</span>'
                    f'<span class="ashare">{e(share)}</span></div>')
        table.append(_tr([label, f"{int(started):,}" if started is not None else "–", f"{int(n):,}", value, share],
                         "sub" if kind else "group"))
    view = _scroll(_table(["Agent", "Started", "Model calls", "Cost", "% cost"], table, "agents-table"))
    head = ('<div class="arow ahead" aria-hidden="true"><span>Agent</span><span></span><span class="aval">Cost</span>'
            '<span class="ashare">% cost</span></div>')
    return (f'<div class="agents" role="group" aria-label="{e(name)}: cost by agent" data-roving>{head}'
            f'{"".join(bars)}</div><details class="fold"><summary>Show as a table</summary>{view}</details>')


def _date(time: str) -> str:
    """The local date of an ISO time, as 'Dec 2, 2026'."""
    day = local_day(time)
    if not day:
        return "–"
    d = date.fromisoformat(day)
    return f"{d:%b} {d.day}, {d.year}"


def _project(cwd: str) -> tuple[str, str]:
    """A session's folder, with the home folder shown as ~: whole, and shortened to PROJECT_WIDTH characters by
    keeping its end, which names the project ("…/harnesstax/src"), rather than its start, which is the same in many
    rows."""
    home = str(Path.home())
    if cwd == home or cwd.startswith(home + "/"):
        full = "~" + cwd[len(home):]
    else:
        full = cwd or "–"  # (a log that names no folder)
    if len(full) <= PROJECT_WIDTH:
        return full, full
    names = full.rstrip("/").split("/")
    short = names[-1]
    for name in reversed(names[1:-1]):
        if len(short) + len(name) + 3 > PROJECT_WIDTH:
            break
        short = f"{name}/{short}"
    return full, f"…/{short}"


def _share(x: float, total: float) -> str:
    """`x` as a share of `total`: "<1%" for a part that costs something, or a dash when the total is 0."""
    return percent(x / total) if total else "–"


def _tr(cells: list[str], cls: str = "") -> str:
    """A table row of escaped cells."""
    tds = "".join(f"<td>{e(c)}</td>" for c in cells)
    return f'<tr class="{cls}">{tds}</tr>' if cls else f"<tr>{tds}</tr>"


def _table(head: list[str], rows: list[str], cls: str) -> str:
    """A table: its head, and rows made by _tr."""
    return (f'<table class="{cls}"><thead><tr>{"".join(f"<th>{e(h)}</th>" for h in head)}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def _scroll(table: str) -> str:
    """A table that scrolls sideways inside its own box on a narrow screen, so that the page never does. (The parts
    and the first request don't: they fit any screen, and a share on its colour may then hang past the edge, so that
    its number ends where every other number of its column does.)"""
    return f'<div class="scroll">{table}</div>'


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HarnessTax</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #6e6c66;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.12);
  --hover: rgba(11,11,11,0.04); --selected: rgba(11,11,11,0.09); --edge: rgba(11,11,11,0.12); --neutral: #b4b2aa;
  --prefix: #2a70dd; --user: #82b1f6; --context: #de9f47; --output: #049383;
  --on-prefix: #ffffff; --on-fill: #1b1b1b; --hatch: #8d8a82; --hatch-bg: #ebeae5;
  --waste: #d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #9a988f;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.14);
    --hover: rgba(255,255,255,0.05); --selected: rgba(255,255,255,0.11); --edge: rgba(255,255,255,0.16);
    --neutral: #5f5d58;
    --prefix: #2c60b5; --user: #5a92e4; --context: #c48100; --output: #239c8d;
    --on-prefix: #ffffff; --on-fill: #141414; --hatch: #8f8c84; --hatch-bg: #262624;
    --waste: #ef6461;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
b, h1, h2, .hero, tr.group td:first-child, .block, .pill, .arow.strong .aname { font-weight: 700; }
header { border-bottom: 1px solid var(--border); }
.top { max-width: 960px; margin: 0 auto; padding: 14px 24px; }
h1 { font-size: 14px; margin: 0; }
.vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
main { max-width: 960px; margin: 0 auto; padding: 8px 24px 48px; }
.kicker { color: var(--ink2); margin: 28px 0 0; }
.hero { font-size: 52px; line-height: 1.1; margin: 4px 0 2px; letter-spacing: -0.01em; }
.sub, .notes { color: var(--ink2); margin: 0; }
.notes { margin-top: 8px; }
.notes p { margin: 2px 0; }
.head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px;
  margin: 48px 0 14px; }
h2 { font-size: 17px; margin: 0; }
.pick { position: relative; display: inline-flex; }
.pick select { -webkit-appearance: none; appearance: none; font: inherit; font-size: 12px; line-height: 16px;
  color: var(--ink2); background: none; border: 1px solid var(--border); border-radius: 6px; margin: 0;
  padding: 4px 28px 4px 10px; cursor: pointer; }
.pick select:hover { background: var(--hover); color: var(--ink); }
.picker { margin: 22px 0 10px; }
.pick::after { content: ""; position: absolute; right: 11px; top: 50%; width: 5px; height: 5px; margin-top: -5px;
  border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; color: var(--ink2);
  transform: rotate(45deg); pointer-events: none; }
.legend { display: flex; gap: 6px 18px; flex-wrap: wrap; color: var(--ink2); margin: 0 0 8px; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.defs, .small, .meta, footer { font-size: 12px; color: var(--ink2); }
.defs { margin: 0 0 16px; }
.nw { white-space: nowrap; }
.small p { margin: 2px 0; }
p.small { margin: 12px 0 0; }
.report p.small { margin: -12px 0 0; }
.prefix { background: var(--prefix); fill: var(--prefix); }
.user { background: var(--user); fill: var(--user); }
.context { background: var(--context); fill: var(--context); }
.output { background: var(--output); fill: var(--output); }
.other { background: repeating-linear-gradient(135deg, var(--hatch) 0 1.5px, var(--hatch-bg) 1.5px 5px);
  fill: url(#hatch); }
.hatch-line { fill: var(--hatch); }
.hatch-bg { fill: var(--hatch-bg); }
.bars { display: grid; gap: 4px; }
.bar-row { display: grid; grid-template-columns: 110px 1fr 100px; gap: 14px; align-items: center;
  padding: 3px 8px; margin: 0 -8px; border-radius: 6px; }
.bar-row.no-label { grid-template-columns: 1fr 100px; }
.bar-row.only { grid-template-columns: 1fr; }
.bar-label { color: var(--ink2); }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; }
.tall { display: flex; gap: 2px; height: 28px; min-width: 0; }
.block { min-width: 0; overflow: hidden; border-radius: 4px; color: var(--on-fill); font-size: 12px; line-height: 28px;
  white-space: nowrap; cursor: default; }
.block.prefix, .pill.prefix { color: var(--on-prefix); }
.block span { padding-left: 8px; }
.block span.unfit { visibility: hidden; }
.block:hover { filter: brightness(1.06); }
.pill { display: inline-block; min-width: 36px; padding: 0 6px; margin-right: -6px; border-radius: 4px;
  color: var(--on-fill); font-size: 12px; line-height: 20px; text-align: right; }
.thin { display: flex; gap: 2px; height: 8px; width: 100%; align-self: center; border-radius: 4px; overflow: hidden; }
.thin i { display: block; min-width: 0; }
.scroll { overflow-x: auto; background:
  linear-gradient(to right, var(--page) 40%, transparent) left / 28px 100% no-repeat local,
  linear-gradient(to left, var(--page) 40%, transparent) right / 28px 100% no-repeat local,
  linear-gradient(to right, var(--edge), transparent) left / 12px 100% no-repeat scroll,
  linear-gradient(to left, var(--edge), transparent) right / 12px 100% no-repeat scroll; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th { text-align: right; font-weight: 400; color: var(--muted); font-size: 12px; padding: 6px 8px;
  border-bottom: 1px solid var(--grid); vertical-align: bottom; }
th:not(:first-child) { white-space: nowrap; }
td { text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--grid); }
tr > :first-child { text-align: left; padding-left: 0; }
tr > :last-child { padding-right: 0; }
tr.second > :first-child { text-align: right; padding-left: 8px; }
td.lead { padding-left: 16px; text-indent: -16px; }
.detail { font-weight: 400; }
.hang tr > :nth-child(2) { width: 120px; }
.hang tr > :nth-child(3) { width: 72px; }
.hang td:first-child { overflow-wrap: anywhere; }
th.span { text-align: center; }
table.parts { margin-top: 8px; }
.report table.parts { margin-top: 0; }
tr.group td { color: var(--ink); }
tr.sub td, tr.source td { color: var(--ink2); }
tr.sub td:first-child { padding-left: 16px; }
tr.source td:first-child { padding-left: 32px; }
table.tools tr.more { display: none; }
table.tools.all tr.more { display: table-row; }
tr.waste td, td.waste, .waste-line { color: var(--waste); }
.what { color: var(--ink2); }
table.outputs td:first-child { max-width: 0; width: 60%; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.waste-line { margin: 16px 0 0; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }
.dot.waste { background: var(--waste); }
.note { color: var(--ink2); }
summary { cursor: pointer; list-style: none; }
summary::-webkit-details-marker { display: none; }
summary::before, .more-button::before { content: ""; display: inline-block; width: 6px; height: 6px;
  border-right: 1.5px solid var(--ink2); border-bottom: 1.5px solid var(--ink2); transform: rotate(-45deg);
  transition: transform 0.15s; }
details[open] > summary::before, .more-button[aria-expanded="true"]::before { transform: rotate(45deg); }
summary:hover::before, .more-button:hover::before { border-color: var(--ink); }
details.fold > summary, .more-button { display: inline-flex; align-items: center; gap: 10px; margin: 10px 0 0;
  color: var(--ink2); }
details.fold[open] > summary { margin-bottom: 8px; }
.more-button { font: inherit; background: none; border: 0; padding: 0; cursor: pointer; }
:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
.list-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 4px 16px;
  color: var(--ink2); margin: -4px 0 10px; }
.tap { display: none; }
@media (pointer: coarse) { .click { display: none; } .tap { display: inline; } }
.sort button { font: inherit; color: var(--ink2); background: none; border: 1px solid var(--border);
  border-radius: 6px; padding: 1px 8px; margin-left: 6px; cursor: pointer; }
.sort button:hover { background: var(--hover); }
.sort button[aria-pressed="true"] { color: var(--ink); background: var(--selected); }
.sessions { border-top: 1px solid var(--grid); }
.srow { display: grid; grid-template-columns: 12px 100px 1fr 1fr 64px 84px 100px; gap: 12px; align-items: center;
  padding: 7px 8px; margin: 0 -8px; font-variant-numeric: tabular-nums; }
.with-harness .srow { grid-template-columns: 12px 90px 100px 1fr 1fr 64px 84px 100px; }
.sessions:not(.with-harness) .harness { display: none; }
.srow > span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.srow .calls, .srow .cost { text-align: right; }
.shead { color: var(--muted); font-size: 12px; border-bottom: 1px solid var(--grid); margin: 0; padding: 7px 0; }
.shead::before { content: ""; }
details.session { border-bottom: 1px solid var(--grid); }
details.session > summary { color: var(--ink); }
details.session > summary::before { justify-self: center; }
details.session > summary:hover { background: var(--hover); }
details.session[open] > summary { background: var(--selected); }
.report { display: grid; gap: 20px; padding: 16px 0 32px 24px; min-width: 0; }
.report > * { min-width: 0; }
.meta { margin: 0; overflow-wrap: anywhere; }
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px 24px; margin: 0; }
dt { font-size: 12px; color: var(--muted); }
dd { margin: 0; font-variant-numeric: tabular-nums; }
dd small { display: block; font-size: 12px; color: var(--ink2); }
.report .more-button, .report details.fold > summary { margin: 4px 0 0; }
tr.more-row td { padding: 2px 0; }
.agents { display: grid; gap: 2px; }
.arow { display: grid; grid-template-columns: minmax(96px, 200px) minmax(0, 1fr) 96px 64px; gap: 12px;
  align-items: center; padding: 4px 8px; margin: 0 -8px; border-radius: 6px; cursor: default;
  font-variant-numeric: tabular-nums; }
.arow:hover { background: var(--hover); }
.arow.ahead { color: var(--muted); font-size: 12px; border-bottom: 1px solid var(--grid); border-radius: 0;
  margin: 0 0 4px; padding: 0 0 6px; }
.arow.ahead:hover { background: none; }
.aname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.arow.sub .aname { padding-left: 16px; color: var(--ink2); }
.arow.strong .aname { color: var(--ink); }
.track { display: flex; height: 14px; min-width: 0; }
.track i { display: block; min-width: 2px; height: 100%; border-radius: 0 4px 4px 0; }
.nb { background: var(--neutral); }
.nb.strong { background: var(--ink); }
.aval, .ashare { text-align: right; white-space: nowrap; }
.ashare { color: var(--ink2); }
.pager { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px;
  margin: 12px 0 0; color: var(--ink2); font-variant-numeric: tabular-nums; }
.pager:empty { display: none; }
.pages { display: flex; flex-wrap: wrap; gap: 4px; }
.pages button, .pages .gap { font: inherit; min-width: 32px; height: 32px; padding: 0 8px; border: 0;
  border-radius: 6px; background: none; color: var(--ink2); font-variant-numeric: tabular-nums; }
.pages .gap { display: inline-flex; align-items: center; justify-content: center; }
.pages button { cursor: pointer; }
.pages button:hover:not(:disabled) { background: var(--hover); color: var(--ink); }
.pages button[aria-current="page"] { background: var(--selected); color: var(--ink); }
.pages button:disabled { cursor: default; opacity: 0.45; }
.pages .step::before, .pages .step::after { content: ""; display: inline-block; width: 6px; height: 6px;
  border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; vertical-align: 1px; }
.pages .prev::before { transform: rotate(135deg); margin-right: 8px; }
.pages .next::after { transform: rotate(-45deg); margin-left: 8px; }
.pages .prev::after, .pages .next::before { display: none; }
svg.columns { width: 100%; height: auto; display: block; overflow: visible; }
svg .grid { stroke: var(--grid); stroke-width: 1; }
svg .axis { stroke: var(--axis); stroke-width: 1; }
svg .tick { fill: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
svg .hit { fill: transparent; }
svg .col:hover .hit { fill: var(--hover); }
svg .col:focus { outline: none; }
svg .col:focus-visible .hit { fill: var(--hover); stroke: var(--ink); stroke-width: 2; }
#tip { position: fixed; z-index: 3; pointer-events: none; background: var(--surface); color: var(--ink);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; max-width: 320px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.12); }
.tip-head { color: var(--ink2); margin-bottom: 4px; overflow-wrap: anywhere; }
.tip-row { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.tip-row b { font-variant-numeric: tabular-nums; }
.tip-row span { color: var(--ink2); }
.key { display: inline-block; width: 12px; height: 3px; border-radius: 2px; flex: none; }
footer { max-width: 960px; margin: 0 auto; padding: 0 24px 40px; }
footer .line { border-top: 1px solid var(--grid); padding-top: 14px; }
footer p { margin: 4px 0; }
.rights { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 20px; }
.rights a { color: inherit; text-underline-offset: 3px; display: inline-block; padding: 4px 0; }
.rights a:hover { color: var(--ink); }
@media (prefers-reduced-motion: reduce) { summary::before, .more-button::before { transition: none; } }
@media (max-width: 640px) {
  .top, main, footer { padding-left: 16px; padding-right: 16px; }
  .hero { font-size: 40px; }
  .bar-row, .bar-row.no-label { grid-template-columns: 1fr auto; row-gap: 4px; }
  .bar-row .bar-value { grid-column: 2; grid-row: 1; }
  .bar-row .tall { grid-column: 1 / -1; grid-row: 2; }
  .bar-row.only { grid-template-columns: 1fr; }
  .bar-row.only .tall { grid-row: 1; }
  svg .tick { font-size: 26px; }
  svg .tick.x { transform: translateY(12px); }
  .srow, .with-harness .srow { grid-template-columns: 12px 52px 1fr 76px; gap: 0 8px; }
  .srow .model, .srow .calls, .srow .thin, .srow .split, .srow .year { display: none; }
  /* With the harness, a session takes two lines: the harness, then its date and folder; the cost beside both. */
  .with-harness .shead { display: none; }
  .with-harness summary.srow::before { grid-column: 1; grid-row: 1 / 3; }
  .with-harness .srow .harness { grid-column: 2 / 4; grid-row: 1; }
  .with-harness .srow .date { grid-column: 2; grid-row: 2; color: var(--ink2); }
  .with-harness .srow .project { grid-column: 3; grid-row: 2; color: var(--ink2); }
  .with-harness .srow .cost { grid-column: 4; grid-row: 1 / 3; }
  .report { padding: 12px 0 24px; }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 16px; }
  .arow { grid-template-columns: minmax(0, 1fr) auto 64px; row-gap: 4px; }
  .arow .track { grid-column: 1 / -1; grid-row: 2; }
  .arow.ahead span:nth-child(2) { display: none; }
  table.outputs td:first-child { white-space: normal; overflow-wrap: anywhere; }
  .pages .word { display: none; }
  .pages .prev::before, .pages .next::after { margin: 0; }
}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>
<pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
<rect class="hatch-bg" width="5" height="5"/><rect class="hatch-line" width="1.5" height="5"/></pattern>
</defs></svg>
<header><div class="top"><h1>HarnessTax</h1></div></header>
<main>
{body}
</main>
<footer><div class="line">
<p>The split follows the HarnessTax paper. Updated <span class="nw">{made}</span>.</p>
<p class="rights"><span>© 2026 HarnessTax authors</span>
<a href="https://arxiv.org/abs/2612.05657" rel="noreferrer">Paper</a>
<a href="https://github.com/HarnessTax/harnesstax" rel="noreferrer">GitHub</a></p>
</div></footer>
<div id="tip" role="tooltip" hidden></div>
<script>
function fit(root) {  // a share printed inside a part shows only where it fits, with room to spare on its right
  (root || document).querySelectorAll(".block span").forEach(s =>
    s.classList.toggle("unfit", s.offsetWidth + 4 > s.parentElement.clientWidth));
}
addEventListener("resize", () => fit());

const tip = document.getElementById("tip");
function fill(el) {  // the tooltip's text comes from the page's own JSON and is set as text, never as HTML
  const data = JSON.parse(el.dataset.tip);
  tip.replaceChildren();
  if (data.title) {
    const head = document.createElement("div");
    head.className = "tip-head";
    head.textContent = data.title;
    tip.append(head);
  }
  for (const [g, label, value] of data.rows) {
    const row = document.createElement("div"), key = document.createElement("i");
    const v = document.createElement("b"), name = document.createElement("span");
    row.className = "tip-row";
    key.className = "key " + g;
    v.textContent = value;
    name.textContent = label;
    row.append(key, v, name);
    tip.append(row);
  }
}
function place(el, x, y) {  // above the pointer, so that the tooltip never covers the next row's numbers
  fill(el);
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + "px";
  tip.style.top = (y - h - 12 >= 8 ? y - h - 12 : y + 16) + "px";
}
function wire(root) {  // tooltips, arrow keys and buttons, for the page and for each report as it is drawn
  root.querySelectorAll("[data-tip]").forEach(el => {
    el.addEventListener("pointermove", ev => place(el, ev.clientX, ev.clientY));
    el.addEventListener("pointerleave", () => tip.hidden = true);
    el.addEventListener("focus", () => {
      const r = el.getBoundingClientRect();
      place(el, r.left + r.width / 2, r.top);
    });
    el.addEventListener("blur", () => tip.hidden = true);
  });
  root.querySelectorAll("[data-roving]").forEach(group => {  // one Tab stop per bar or chart; arrows move inside
    const items = [...group.querySelectorAll("[data-tip]")];
    items.forEach((el, i) => {
      el.tabIndex = i === 0 ? 0 : -1;
      el.addEventListener("keydown", ev => {
        const k = {ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0,
                   End: items.length - 1}[ev.key];
        if (k === undefined || k < 0 || k >= items.length) return;
        ev.preventDefault();
        el.tabIndex = -1;
        items[k].tabIndex = 0;
        items[k].focus();
      });
    });
  });
  root.querySelectorAll(".more-button").forEach(b => b.addEventListener("click", () => {
    const open = b.getAttribute("aria-expanded") !== "true";
    document.getElementById(b.getAttribute("aria-controls")).classList.toggle("all", open);
    b.setAttribute("aria-expanded", open);
    b.querySelector("span").textContent = open ? b.dataset.less : b.dataset.more;
  }));
}
wire(document);
function draw(d) {  // a session's report, drawn from its template the first time its row opens
  const t = d.querySelector(":scope > template");
  if (!t) return;
  const report = t.content.firstElementChild;
  t.replaceWith(t.content);
  wire(report);
}
document.addEventListener("click", ev => {  // before the row opens, so that it opens drawn
  const s = ev.target.closest && ev.target.closest("details.session > summary");
  if (s) draw(s.parentElement);
});
document.addEventListener("toggle", ev => {  // (and when a script opens it)
  if (ev.target.matches("details.session")) draw(ev.target);
  fit(ev.target);
}, true);

const list = document.querySelector("#sessions .sessions"), pager = document.querySelector("#sessions .pager");
const size = list ? Number(list.dataset.page) : 10;
let harness = "all", pageNo = 0;
function sessions(focus) {  // the rows of the harness picked, a page of them at a time
  const rows = [...list.querySelectorAll("details.session")];
  const kept = rows.filter(d => harness === "all" || d.dataset.harness === harness);
  const pages = Math.max(1, Math.ceil(kept.length / size));
  pageNo = Math.min(pageNo, pages - 1);
  const shown = new Set(kept.slice(pageNo * size, (pageNo + 1) * size));
  rows.forEach(d => d.hidden = !shown.has(d));
  list.classList.toggle("with-harness", harness === "all");
  pager.replaceChildren();
  if (pages < 2) return;
  const range = document.createElement("span"), buttons = document.createElement("span");
  range.textContent = `${(pageNo * size + 1).toLocaleString("en-US")}–` +
    `${Math.min(kept.length, (pageNo + 1) * size).toLocaleString("en-US")} of ${kept.length.toLocaleString("en-US")}`;
  buttons.className = "pages";
  const button = (text, to, cls, label) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls || "";
    if (cls) {
      const word = document.createElement("span");
      word.className = "word";
      word.textContent = text;
      b.append(word);
      b.setAttribute("aria-label", label);
      b.disabled = to < 0 || to >= pages;
    } else {
      b.textContent = (to + 1).toLocaleString("en-US");
      b.setAttribute("aria-label", "Page " + (to + 1));
      if (to === pageNo) b.setAttribute("aria-current", "page");
    }
    b.dataset.to = to;
    b.addEventListener("click", () => {
      pageNo = to;
      sessions(cls || "current");
      if (list.getBoundingClientRect().top < 0) list.scrollIntoView();
    });
    buttons.append(b);
  };
  button("Previous", pageNo - 1, "step prev", "Previous page");
  for (const p of pageList(pageNo, pages)) {
    if (p === null) {
      const gap = document.createElement("span");
      gap.className = "gap";
      gap.setAttribute("aria-hidden", "true");
      gap.textContent = "…";
      buttons.append(gap);
    } else button("", p);
  }
  button("Next", pageNo + 1, "step next", "Next page");
  pager.append(range, buttons);
  if (focus) {  // the keyboard stays where it was: on the same arrow, or on the page now shown
    const same = focus === "current" ? null : pager.querySelector("." + focus.split(" ").pop());
    (same && !same.disabled ? same : pager.querySelector('[aria-current="page"]')).focus();
  }
}
function pageList(at, pages) {  // seven places at most: the first page, the last, and the pages around this one
  if (pages <= 7) return [...Array(pages).keys()];
  if (at < 4) return [0, 1, 2, 3, 4, null, pages - 1];
  if (at > pages - 5) return [0, null, pages - 5, pages - 4, pages - 3, pages - 2, pages - 1];
  return [0, null, at - 1, at, at + 1, null, pages - 1];
}
document.querySelectorAll("#sessions .sort button").forEach(b => b.addEventListener("click", () => {
  const key = b.dataset.sort, title = document.getElementById("sessions-title");
  const rows = [...list.querySelectorAll("details.session")];
  rows.sort((x, y) => key === "cost" ? y.dataset.cost - x.dataset.cost : y.dataset.date.localeCompare(x.dataset.date));
  rows.forEach(r => list.appendChild(r));
  document.querySelectorAll("#sessions .sort button").forEach(o => o.setAttribute("aria-pressed", o === b));
  title.textContent = title.dataset[key];
  pageNo = 0;
  sessions();
}));
document.querySelectorAll("select[data-pick]").forEach(menu => {  // a menu shows its section for one harness
  const section = document.getElementById(menu.dataset.pick);
  const pick = () => {
    const v = menu.value;
    section.querySelectorAll(".panel[data-for]").forEach(p => p.hidden = p.dataset.for !== v);
    if (section.id === "sessions") { harness = v; pageNo = 0; sessions(); }
    fit(section);
  };
  menu.addEventListener("change", pick);
  if (menu.value !== menu.options[0].value) pick();  // a reloaded page can keep the last choice
});
if (list) sessions();
fit();
</script>
</body>
</html>
"""
