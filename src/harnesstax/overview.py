"""Every session on this host: each harness's sessions read, summed and summarized.

`harnesstax all` prints this overview and writes the dashboard (dashboard.py). Reading a session is the slow part,
so each session's report is kept in ~/.harnesstax/cache and made again only when its log changes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from pathlib import Path

from . import __version__, logs, prices
from .adapters import can_read_zst
from .formatting import (FULL, HATCH, PALETTES, WIDTH, bar, dollars, listing, paint, paint_spans, percent, plural,
                         printable, terminal_styles, wrap)
from .report import calls
from .session import GROUP_LABELS, LABELS, PARTS, group

CACHE_VERSION = 7  # raise it when the report's data changes, so that cached reports are made again (7: "User prompts")
HARNESS_ORDER = ("Claude Code", "Codex", "Pi")
WORKERS = 8  # at most this many processes read logs at once
# The table of harnesses: the width of the harness's name (with its indent), then each column's name and width. The
# shares are of the harness's cost and add up to 100%: "rest" is the user prompts and the other parts.
TABLE_NAME = 13  # "  Claude Code"
TABLE = (("sessions", 9), ("cost", 11), ("prefix", 8), ("context", 9), ("output", 8), ("rest", 6))  # 64 columns, as
# the table of parts: two spaces at least between the heads, so that they read as columns and not as a phrase
SHARES = ("prefix", "context", "output")  # the groups with a column of their own
# The table of parts, "Where the cost goes", as the session report (/ht) has it: each group of parts, then the parts
# under it, each with its cost and its percentage of the total cost. A group's row also draws it as a bar, BAR
# columns for the whole cost (a column is 5% of it), from BAR_START columns in, or further when a group's name is
# longer; the bar gives up a column when the table would otherwise be wider than the overview.
BAR, BAR_START = 20, 24
COST, SHARE = 11, 8
PARTS_SHOWN = PARTS + ("output",)


def collect(found: list[tuple[str, Path]], progress=None) -> tuple[list[dict], list[Path]]:
    """The report of each session log that holds model calls, and the logs that could not be read. A report comes
    from the cache when its log has not changed since. `progress(n, total)` is told how many of the logs to read
    have been read."""
    folder = prices.home() / "cache"
    # A cached report is made again when anything it depends on changes. New prices: new reports. Another time zone:
    # each call falls on another local day.
    prices_hash = hashlib.sha1(json.dumps(prices.table(), sort_keys=True).encode()).hexdigest()
    zone = [time.timezone, time.altzone, *time.tzname]
    reports, todo, failed = [], [], []
    for harness, path in found:
        try:  # the log, and the files read with it (subagents' logs, what the Pi extension recorded)
            files = [path, *logs.read_with(harness, path)]
            key = [CACHE_VERSION, __version__, zone, prices_hash] + [[str(f), f.stat().st_size, f.stat().st_mtime_ns]
                                                                     for f in files]
        except OSError:  # gone since it was found, or a broken link
            failed.append(path)
            continue
        # (os.fsencode: a file name need not be UTF-8)
        cache_file = folder / (hashlib.sha1(os.fsencode(path)).hexdigest()[:20] + ".json")
        cached = _read(cache_file)
        if cached.get("key") == key:
            reports.append(cached["report"])
        else:
            todo.append((harness, path, key, cache_file))
    if todo:
        prices.private_home()
        folder.mkdir(exist_ok=True)
        made = _reports([(harness, path) for harness, path, _, _ in todo])  # in the order of `todo`
        for n, ((_, path, key, cache_file), report) in enumerate(zip(todo, made), 1):
            if progress:
                progress(n, len(todo))
            if report is None:
                failed.append(path)
                continue
            cache_file.write_text(json.dumps({"key": key, "report": report}, default=str))
            reports.append(report)
    return _one_per_session(reports), failed


def _one_per_session(reports: list[dict]) -> list[dict]:
    """The reports that hold model calls, one per session: the same session found twice (a copy of a config folder,
    say) counts once, as the copy with the most calls."""
    unique: dict[tuple[str, str], dict] = {}
    for r in reports:
        key = (r["harness"], r["session"])
        if calls(r) and (key not in unique or calls(r) > calls(unique[key])):
            unique[key] = r
    return list(unique.values())


def _reports(jobs: list[tuple[str, Path]]):
    """The report of each (harness, log) pair, in order, read by several processes at once. If they cannot start,
    or one dies (out of memory, say), the rest are read in this process."""
    jobs = [(harness, Path(log).absolute()) for harness, log in jobs]  # the processes start in another folder
    done = 0
    try:
        with _elsewhere():  # every process starts here: the pool's helper, then the readers the logs are handed to
            pool = ProcessPoolExecutor(max_workers=min(WORKERS, os.cpu_count() or 1), initializer=_same_environment,
                                       initargs=(dict(os.environ),))
            try:
                results = pool.map(_report, jobs)  # hands out every log at once
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        with pool:
            for r in results:
                done += 1
                yield r
    except (BrokenProcessPool, OSError, NotImplementedError):  # NotImplementedError: a Python without sem_open
        pass
    for job in jobs[done:]:
        yield _report(job)


@contextlib.contextmanager
def _elsewhere():
    """Work in HarnessTax's own folder for a moment. A process started as a new Python (on macOS, and on Linux from
    Python 3.14) puts its working folder first on its module path: started in the user's project, it would import a
    file there named like one of Python's own modules, such as threading.py."""
    try:
        here = os.getcwd()
    except OSError:  # the working folder is gone
        here = None
    os.chdir(prices.private_home())
    try:
        yield
    finally:
        if here:
            os.chdir(here)


def _same_environment(environ: dict[str, str]) -> None:
    """Start a process that reads logs in this process's environment, which says where prices.json is and the time
    zone. One started from a fork server (Linux, from Python 3.14) would otherwise have the server's, as it was when
    the server started."""
    os.environ.clear()
    os.environ.update(environ)
    if hasattr(time, "tzset"):  # (Windows has none)
        time.tzset()


def _report(job: tuple[str, Path]) -> dict | None:
    """The report of a (harness, log) pair, or None if the log cannot be read; runs in a worker process."""
    try:
        return logs.report(job[1], job[0])
    except Exception:  # a log this version cannot read: the overview counts it and goes on
        return None


def _read(file: Path) -> dict:
    """A cached report, or {} if there is none."""
    try:
        return json.loads(file.read_text())
    except (OSError, ValueError):
        return {}


def summarize(reports: list[dict]) -> dict:
    """Sums over all sessions ("All") and over each harness's, in dollars. Sessions whose models have no price
    are only counted."""
    priced = sorted((r for r in reports if r["unit"] == "$"), key=lambda r: -r["total"])
    harnesses = [h for h in HARNESS_ORDER if any(r["harness"] == h for r in priced)]
    return {
        "all": _sum(priced),
        "harnesses": {h: _sum([r for r in priced if r["harness"] == h]) for h in harnesses},
        "unpriced": len(reports) - len(priced),
        "unpriced_models": sorted({m for r in reports if r["unit"] != "$" for m in r["models"]}),
    }


def _sum(rs: list[dict]) -> dict:
    """The sums over some sessions' reports: cost by part, group and day, tools, subagents, and a row per session
    for the dashboard."""
    total = sum(r["total"] for r in rs)
    parts, groups, days = defaultdict(float), defaultdict(float), defaultdict(lambda: defaultdict(float))
    reasoning = 0.0
    for r in rs:
        for p in r["parts"]:
            parts[p["part"]] += p["cost"]
            groups[p["group"]] += p["cost"]
            reasoning += p.get("reasoning", 0.0)
        for day, costs in r["days"].items():
            for g, cost in costs.items():
                days[day][g] += cost
    prefix = defaultdict(list)  # tokens of the prefix in each session's first request, by harness
    for r in rs:
        first = (r["first_request"] or {}).get("by_part", {})
        if first and not r["first_request"].get("mid_conversation"):
            prefix[r["harness"]].append(sum(n for part, n in first.items() if group(part) == "prefix"))
    return {
        "sessions": len(rs),
        "calls": sum(calls(r) for r in rs),
        "total": total,
        "first": min(days, default=""),
        "last": max(days, default=""),
        "parts": dict(parts),
        "groups": dict(groups),
        "reasoning": reasoning,
        "days": {d: dict(g) for d, g in sorted(days.items())},
        "prefix_tokens": {h: statistics.median(prefix[h]) for h in HARNESS_ORDER if prefix[h]},
        "context_led": sum(1 for r in rs if _group(r, "context") > _group(r, "prefix")),
        "tools": _tools(rs),
        "never_called_cost": sum(r["tools"]["never_called_cost"] for r in rs),
        "tools_unknown": sum(1 for r in rs if r["tools"]["never_called"] is None),
        "partly_priced": sum(1 for r in rs if r["unpriced"]),
        "no_price": sorted({m for r in rs for m in r["unpriced"]}),
        "subagents": _sum_subagents([r["subagents"] for r in rs]),
        "sessions_list": [_row(r) for r in rs],
    }


def _sum_subagents(subs: list[dict]) -> dict:
    """The sums of some sessions' subagents. "sessions" counts the sessions with subagents whose calls have a
    price; "unpriced" the subagents none of whose calls has one."""
    return {"sessions": sum(1 for sub in subs if sub["started"] > sub["unpriced"]),
            "started": sum(sub["started"] for sub in subs), "cost": sum(sub["cost"] for sub in subs),
            "unpriced": sum(sub["unpriced"] for sub in subs),
            "unpriced_models": sorted({m for sub in subs for m in sub["unpriced_models"]}),
            "by_type": _merge([sub["by_type"] for sub in subs])}


def _tools(rs: list[dict]) -> list[dict]:
    """Each tool across sessions: in how many it was declared and called, its calls, and what it cost."""
    tools: dict[str, dict] = {}
    for r in rs:
        t = r["tools"]
        # (the tool, whether it was declared): a tool used is declared if its definition cost something; a tool
        # with outputs but no call in the log ("unknown") is neither declared nor called
        rows = [(row, bool(row["definition_cost"])) for row in t["by_tool"]]
        rows += [({"name": n["name"], "calls": 0, "definition_cost": n["cost"], "calls_cost": 0.0,
                   "outputs_cost": 0.0, "cost": n["cost"]}, True) for n in t["never_called"] or []]
        for row, declared in rows:  # one row per tool, whatever the case of its name in each session
            tool = tools.setdefault(row["name"].lower(), {"name": row["name"], "declared": 0, "called": 0,
                                                          "calls": 0, "definition_cost": 0.0, "calls_cost": 0.0,
                                                          "outputs_cost": 0.0, "cost": 0.0})
            tool["declared"] += declared  # sessions that declared it
            tool["called"] += bool(row["calls"])  # sessions that called it
            for k in ("calls", "definition_cost", "calls_cost", "outputs_cost", "cost"):
                tool[k] += row[k]
    return sorted(tools.values(), key=lambda tool: -tool["cost"])


def _merge(tables: list[dict]) -> dict:
    """Tables of rows by name, summed row by row and column by column; the costliest row first."""
    out = defaultdict(lambda: defaultdict(float))
    for table in tables:
        for name, row in table.items():
            for k, v in row.items():
                out[name][k] += v
    return {k: dict(v) for k, v in sorted(out.items(), key=lambda kv: -kv[1]["cost"])}


def _row(r: dict) -> dict:
    """What the dashboard lists about a session."""
    return {"harness": r["harness"], "session": r["session"], "path": r["path"], "cwd": r["cwd"],
            "started": r["started"], "models": r["models"], "total": r["total"],
            "calls": calls(r),
            "groups": {g: _group(r, g) for g in GROUP_LABELS}}


def _group(r: dict, name: str) -> float:
    """The cost of a group of parts in a report."""
    return sum(p["cost"] for p in r["parts"] if p["group"] == name)


def parts(s: dict) -> list[dict]:
    """Where the cost goes, as the session report lays it out: each group of parts in the dashboard's order, with
    the parts under it, unless the group is a single part of the same name; and under the tool definitions, what
    the definitions of tools never called cost. Each row: its group, depth (0 for a group, 1 for a part, 2 for the
    tools never called), label and cost. The parts under a group add up to it, and the groups to the total."""
    rows = []
    for g, name in GROUP_LABELS.items():
        shown = [p for p in PARTS_SHOWN if group(p) == g and s["parts"].get(p)]
        if not shown:
            continue
        label = name
        if g == "output" and s["reasoning"] and s["parts"]["output"]:
            label += f" ({s['reasoning'] / s['parts']['output']:.0%} reasoning)"
        rows.append({"group": g, "depth": 0, "label": label, "cost": sum(s["parts"][p] for p in shown)})
        for p in shown:
            if LABELS.get(p, name) != name:
                rows.append({"group": g, "depth": 1, "label": LABELS[p], "cost": s["parts"][p]})
            if p == "tool_defs" and s["never_called_cost"]:
                rows.append({"group": g, "depth": 2, "label": "never called", "cost": s["never_called_cost"]})
    return rows


def _parts_table(s: dict, colored: bool) -> list[list[tuple[str, str]]]:
    """The table of parts, a row of pieces (text, role) per line. A group is bold, with a bar of its share in its
    color (a hatch for "other"); a part under 1% of the cost is gray, the tools never called red. In color, a bar of
    the whole cost, split into the groups, stands above the table, as wide as it is."""
    total = s["total"]
    if not total:
        return []
    rows = parts(s)
    # The bars start at BAR_START, or a space after the longest group name (indented by 2) if that is further in.
    start = max([BAR_START] + [2 + len(r["label"]) + 1 for r in rows if not r["depth"]])
    width = min(BAR, WIDTH - start - COST - SHARE)  # (an "Output (100% reasoning)" leaves the bar a column less)
    title = "Where the cost goes"
    head = f"{title:<{start + width}}{'cost':>{COST}}{'% cost':>{SHARE}}"
    out = [_split_bar([r for r in rows if not r["depth"]], total, len(head))] if colored else []
    out.append([(title, "title"), (head[len(title):], "muted")])
    for r in rows:
        share = percent(r["cost"] / total)
        numbers = f"{dollars(r['cost']):>{COST}}{share:>{SHARE}}"
        if not r["depth"]:  # a group: its name, its bar, its numbers
            drawn = bar(r["cost"] / total, width, hatch=r["group"] == "other")
            out.append([("  ", ""), (r["label"], "headline"), (" " * (start - 2 - len(r["label"])), ""),
                        (drawn, r["group"]), (" " * (width - len(drawn)), ""), (numbers, "text")])
        else:  # a part, or under the tool definitions, those of the tools never called
            indent = 2 + 2 * r["depth"]
            if r["depth"] == 2:
                role = "waste"
            elif share == "<1%":
                role = "muted"
            else:
                role = "text"
            out.append([(" " * indent, ""), (f"{r['label']:<{start + width - indent}}{numbers}", role)])
    return out


def _split_bar(groups: list[dict], total: float, width: int) -> list[tuple[str, str]]:
    """The whole cost as one bar `width` cells wide, split into the groups of parts in their colors and in the
    table's order, as the dashboard's bar of all sessions. Each group gets its share of the cells, the cells rounding
    leaves going to the largest remainders; a group whose share reads 1% or more gets one cell at least, taken from
    the group with the most. Only in color: a bar of one character could not show where a group ends."""
    cells = _cells([g["cost"] for g in groups], width, total)
    for i, g in enumerate(groups):
        if not cells[i] and percent(g["cost"] / total) != "<1%":
            cells[cells.index(max(cells))] -= 1
            cells[i] += 1
    return [((HATCH if g["group"] == "other" else FULL) * n, g["group"]) for g, n in zip(groups, cells) if n]


def _subagents(s: dict) -> list[list[tuple[str, str]]]:
    """What subagents spent, said as a share of the same total, which the parts above already add up to; and apart,
    the subagents whose model has no price, whose $0 is not what they cost. One line, as the session report's title
    of its subagents; a long one breaks between its items."""
    sub = s["subagents"]
    priced = sub["started"] - sub["unpriced"]
    items = []
    if priced and sub["cost"] and s["total"]:
        items.append(f"{priced:,} in {sub['sessions']:,} of {plural(s['sessions'], 'session')}, "
                     f"{dollars(sub['cost'])} ({percent(sub['cost'] / s['total'])})")
    if sub["unpriced"]:
        models = f" ({listing(sub['unpriced_models'], 4)})" if sub["unpriced_models"] else ""
        items.append(f"{sub['unpriced']:,}{' more' if items else ''}{models}: no price")
    return [[], [("Subagents:", "title"), (" " + " · ".join(items), "text")]] if items else []


def notes(summary: dict, failed: list[Path]) -> list[str]:
    """What the sums leave out, in as few lines as possible: one line for the models with no price (the sessions left
    out, and those whose calls to them count as $0), one for logs that could not be read. The README says how to add
    prices; the dashboard holds the rest."""
    out = []
    left, partly = summary["unpriced"], summary["all"]["partly_priced"]
    if left or partly:
        models = set()  # the models with no price, of the sessions this line counts
        counts = []
        if left:
            models |= set(summary["unpriced_models"])
            counts.append(plural(left, "session") + " left out")
        if partly:
            models |= set(summary["all"]["no_price"])
            counts.append(f"{partly:,} counted in part" if left else plural(partly, "session") + " counted in part")
        head = f"No price for {listing(sorted(models), 4)}: " if models else "No price: "
        out.append(head + ", ".join(counts) + ".")
    packed = [] if can_read_zst() else [f for f in failed if f.name.endswith(".zst")]  # compressed logs
    if packed:
        out.append(f"{plural(len(packed), 'compressed Codex log')} could not be read: that needs Python 3.14, the "
                   "zstandard package or the zstd command.")
    if len(failed) > len(packed):
        out.append(f"{plural(len(failed) - len(packed), 'log')} could not be read.")
    return out


# What the dashboard holds that the overview does not, so that its link is worth a click.
MORE = "More detail: every session, cost by week, tools, subagents."


def render(summary: dict, notes: list[str], dashboard: list[str] | None = None, theme: str | None = None,
           body: bool = False) -> str:
    """The overview as text: the total, each harness's sessions and cost, where the cost goes (the session report's
    table, with a bar for each group of parts), what subagents spent and what the sums leave out; then the lines that
    say where to open the `dashboard` (serve.describe). In a theme's colors, as the session report (report.render);
    with no theme, plain text whose bars are the same characters. A line of the dashboard's is never wrapped: a link
    or a path cut in two could not be clicked or copied."""
    a = summary["all"]
    notes = [printable(note) for note in notes]  # they name models from the logs
    if not a["sessions"]:
        found = "no session with a price for its model" if summary["unpriced"] else "no session with model calls"
        return "\n".join([f"HarnessTax: {found} found.", *notes])
    # Each row is a line, as pieces of text and the role that colors them.
    rows = [[("HarnessTax", "title"), (f" · {plural(a['sessions'], 'session')} · {date_range(a['first'], a['last'])}",
                                        "muted")],
            [(f"{dollars(a['total'])} at API prices · {plural(a['calls'], 'model call')}", "headline")], []]
    rows += _harness_table(summary["harnesses"])
    rows += [[]] + _parts_table(a, colored=bool(theme)) + _subagents(a)
    if notes:
        rows += [[]] + [[(note, "muted")] for note in notes]
    rows = [[(printable(text), role) for text, role in row] for row in rows]  # models' names from the logs too
    # The dashboard's own lines start two rows down, under a blank line and its title: they are never wrapped.
    first_unwrapped = len(rows) + 2
    if dashboard:
        rows += [[], [("Dashboard", "title")], [("  ", ""), (MORE, "text")]] + _where(dashboard)
    styles = terminal_styles(PALETTES[theme], body) if theme else None
    return "\n".join(_line(row, i < first_unwrapped, styles) for i, row in enumerate(rows))


def _harness_table(harnesses: dict[str, dict]) -> list[list[tuple[str, str]]]:
    """The table of harnesses: a row each, with its sessions, its cost, and the shares of its cost (TABLE)."""
    rows = [[(" " * TABLE_NAME + "".join(f"{name:>{w}}" for name, w in TABLE), "muted")]]
    for h, s in harnesses.items():
        groups = [s["groups"].get(g, 0.0) for g in SHARES]
        rest = sum(v for g, v in s["groups"].items() if g not in SHARES)
        cells = [f"{s['sessions']:,}", dollars(s["total"]), *_whole_percents(groups + [rest], s["total"])]
        rows.append([(f"  {h:<{TABLE_NAME - 2}}" + "".join(f"{c:>{w}}" for c, (_, w) in zip(cells, TABLE)), "text")])
    return rows


def _line(row: list[tuple[str, str]], wrapped: bool, styles: dict | None) -> str:
    """A row of pieces (text, role) as text: wrapped unless it is the dashboard's, and colored when there are
    `styles`. A row that wrapping breaks is a sentence: its first piece keeps its role (a title), the rest takes the
    last piece's."""
    text = "".join(piece for piece, _ in row)
    lines = wrap(text) if wrapped else text
    if styles is None or not row:
        return lines
    if lines != text:
        title = len(row[0][0]) if len(row) > 1 else 0  # how many characters the first piece's role colors
        return paint(lines, title, styles[row[0][1]], styles[row[-1][1]])
    return paint_spans([(piece, styles[role]) for piece, role in row])


def _where(lines: list[str]) -> list[list[tuple[str, str]]]:
    """The dashboard's lines (serve.describe), indented. The link stands out, in bold; what you open or copy (the
    file, a command) keeps the text's color; what only explains (when the link stops, a note on the address) is gray.
    With no link, the file stands out instead, and what says why there is none keeps the text's color."""
    link = any("://" in line for line in lines)
    out = []
    for line in lines:
        name, colon, value = line.partition(": ")
        if "://" in value and colon:  # Link: http://...
            out.append([("  ", ""), (name + colon, "muted"), (value, "title")])
        elif "://" in line:
            out.append([("  ", ""), (line, "title")])
        elif line.startswith("File: "):
            out.append([("  ", ""), (name + colon, "muted"), (value, "text" if link else "title")])
        elif line.startswith(" "):  # a command to run
            out.append([("  ", ""), (line, "text")])
        else:
            out.append([("  ", ""), (line, "muted" if link else "text")])
    return out


def _whole_percents(values: list[float], total: float) -> list[str]:
    """Shares of `total` in whole percents that add up to 100; "<1%" for a share that rounds to 0 but is not
    nothing."""
    if not total:
        return ["0%"] * len(values)
    return ["<1%" if w == 0 and v > 0 else f"{w}%" for w, v in zip(_cells(values, 100, total), values)]


def _cells(values: list[float], width: int, total: float) -> list[int]:
    """`width` units shared out among `values` in proportion to their share of `total`, in whole units that add up
    to `width`: each its whole part, then the units rounding leaves to the largest remainders."""
    exact = [width * v / total for v in values]
    whole = [int(x) for x in exact]
    left_over = width - sum(whole)
    largest_remainder_first = sorted(range(len(exact)), key=lambda i: whole[i] - exact[i])
    for i in largest_remainder_first[:left_over]:
        whole[i] += 1
    return whole


def date_range(first: str, last: str) -> str:
    """Two dates ("2026-09-04") as a range: 'Sep 4 – Dec 2, 2026'."""
    if not first:
        return "no dates"
    a, b = (date.fromisoformat(d) for d in (first, last))
    end = f"{b:%b} {b.day}, {b.year}"
    if a == b:
        return end
    start = f"{a:%b} {a.day}" + (f", {a.year}" if a.year != b.year else "")  # its year only when the end's differs
    return f"{start} – {end}"
