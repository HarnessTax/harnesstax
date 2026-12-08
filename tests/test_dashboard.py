"""The dashboard as a page: one meaning per colour, marks drawn to scale, every number reachable without a pointer,
and one page whose sections each pick a harness."""

import copy
import html
import json
import os
import re
import sys
from datetime import date

import pytest
from test_overview import sessions

from harnesstax import dashboard, logs, overview


def _built(tmp_path, notes=()):
    sessions(tmp_path)
    reports, _ = overview.collect(logs.everywhere([tmp_path]))
    summary = overview.summarize(reports)
    return summary, reports, dashboard.page(summary, reports, list(notes))


def _rules(using: str) -> list[str]:
    """The selectors of the page's CSS rules that use `using`."""
    return [sel.strip() for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", dashboard.TEMPLATE) if using in body]


def _section(page: str, key: str) -> str:
    """A section of the page, from its head to its end."""
    return re.search(rf'<section id="{key}".*?</section>', page, re.S).group(0)


def _text(page: str) -> str:
    """What a piece of the page reads, without its tags."""
    return html.unescape(re.sub(r"<[^>]+>", "", page))


def _report(**changes) -> dict:
    """A session's report, as analysis.py makes it: a Claude Code session with subagents, tools never called and a
    folder named like HTML."""
    r = {
        "harness": "Claude Code", "session": "c942a755-0000-4000-8000-000000000000", "path": "/logs/s.jsonl",
        "cwd": "/w/<i>app</i>", "started": "2026-11-11T10:00:00Z", "ended": "2026-11-11T12:00:00Z", "unit": "$",
        "models": ["claude-opus-5-5"], "total": 10.0,
        "parts": [{"part": "tool_defs", "label": "Tool definitions", "group": "prefix", "cost": 1.0, "share": 0.1},
                  {"part": "user", "label": "User prompts", "group": "user", "cost": 0.5, "share": 0.05},
                  {"part": "tool_output", "label": "Tool outputs", "group": "context", "cost": 6.0, "share": 0.6},
                  {"part": "output", "label": "Output", "group": "output", "cost": 2.5, "share": 0.25,
                   "reasoning": 1.0}],
        "roles": {"main": {"calls": 30, "cost": 4.0}, "subagent": {"calls": 12, "cost": 6.0}},
        "first_request": {"tokens": 20000, "by_part": {"tool_defs": 15000.0, "user": 5000.0}, "tools_declared": 3,
                          "tool_tokens_by_source": {"built-in": 15000.0}, "instructions_by_source": {},
                          "mid_conversation": False},
        "tools": {"declared": 3, "count": 3, "calls": 20, "cost": 7.0, "share": 0.7,
                  "by_tool": [{"name": "Bash", "source": "built-in", "calls": 20, "definition_cost": 0.4,
                               "calls_cost": 0.6, "outputs_cost": 5.0, "cost": 6.0}],
                  "never_called": [{"name": "mcp__<x>__Gone", "source": "MCP <x>", "cost": 0.6, "tokens": 900.0},
                                   {"name": "Spare", "source": "built-in", "cost": 0.4, "tokens": 600.0}],
                  "never_called_cost": 1.0, "never_called_share": 0.1,
                  "unused_servers": {"MCP <x>": {"tools": 1, "cost": 0.6, "called": False}},
                  "outputs": 20, "mean_sends": 3.0,
                  "costliest_outputs": [{"tool": "Bash", "label": "cat <secret>.txt", "tokens": 4000.0, "sends": 9,
                                         "cost": 2.0}]},
        "growth": {"calls": 30, "crossover_call": 4, "prefix_cost": 1.0, "context_cost": 6.0, "first_input": 20000,
                   "last_input": 90000, "max_input": 95000},
        "subagents": {"started": 3, "calls": 12, "cost": 6.0, "share": 0.6,
                      "by_type": {"Explore": {"started": 2, "calls": 8, "cost": 5.0, "unpriced": 0},
                                  "<b>odd</b>": {"started": 1, "calls": 4, "cost": 1.0, "unpriced": 0}},
                      "repeated_tool_calls": 0, "repeated_output_cost": 0.0, "repeat_examples": [], "unpriced": 0,
                      "unpriced_models": []},
        "compactions": 2, "days": {"2026-11-11": {"prefix": 1.0, "user": 0.5, "context": 6.0, "output": 2.5}},
        "unpriced": [], "notes": ["A note about <this> log."],
    }
    r.update(changes)
    return r


def test_each_part_colour_is_used_for_its_part_and_nothing_else():
    for g in ("prefix", "user", "context", "output"):
        assert _rules(f"var(--{g})") == [f".{g}"], g  # never for text, titles, links or focus
    assert _rules("var(--hatch)") == [".other", ".hatch-line"]


def test_red_neutral_bars_menus_and_edges_each_keep_one_meaning():
    assert _rules("var(--waste)") and all("waste" in s for s in _rules("var(--waste)"))  # money spent on nothing
    assert _rules("var(--neutral)") == [".nb"]  # bars that are not parts of the cost
    assert _rules("var(--edge)") == [".scroll"]  # a table that scrolls sideways
    menu = re.search(r"\.pick select \{([^}]*)\}", dashboard.TEMPLATE).group(1)
    assert "background: none" in menu and "border: 1px solid var(--border)" in menu  # outlined, as the sort buttons;
    # a fill would read as the pointer's tint or as what is selected


def test_pointer_selection_and_keyboard_each_have_their_own_mark():
    assert all(":hover" in s or ":focus" in s for s in _rules("var(--hover)"))
    assert all(any(k in s for k in ("aria-selected", "aria-pressed", "aria-current", "[open]"))
               for s in _rules("var(--selected)"))
    assert _rules("outline: 2px solid var(--ink)") == [":focus-visible"]


def test_explanations_are_small_and_span_the_figure():
    assert any(".defs" in s for s in _rules("font-size: 12px; color: var(--ink2)"))
    assert not any(".defs" in s for s in _rules("max-width"))  # no longer wrapping in the middle of the page


def test_bars_are_drawn_to_scale_and_tell_their_amounts_without_a_pointer(tmp_path, monkeypatch):
    _, _, page = _built(tmp_path)
    assert "flex-grow" not in page and re.search(r'class="block prefix" style="flex:[\d.]+ 1 0px"', page)
    for label in re.findall(r'class="block [a-z]+"[^>]* aria-label="([^"]+)"', page):
        assert re.match(r"[A-Z][a-z ]+: <?\$", html.unescape(label)), label  # "<$0.01" for a sliver
    for tip in re.findall(r'data-tip="([^"]+)"', page):
        data = json.loads(html.unescape(tip))  # text, never HTML: the script sets it with textContent
        assert set(data) == {"title", "rows"} and all(len(row) == 3 for row in data["rows"])


def test_columns_stand_on_the_axis_and_list_their_parts_top_first():
    days = {"2026-01-01": {"prefix": 4.0, "user": 1.0, "context": 6.0, "other": 0.001, "output": 2.0},
            "2026-01-02": {"prefix": 1.0}}
    chart = dashboard._chart(days, date(2026, 1, 1), date(2026, 1, 2), weekly=False)
    first = chart.split('<g class="col"')[1]
    marks = re.findall(r'<(?:rect|path) class="(prefix|user|context|other|output)"([^>]*)>', first)
    assert [g for g, _ in marks] == ["prefix", "user", "context", "output"]  # $0.001 is too thin to draw
    rect = dict(re.findall(r'(\w+)="([\d.]+)"', marks[0][1]))
    assert float(rect["y"]) + float(rect["height"]) == pytest.approx(224 - 30)  # on the axis, no gap under it
    band = (880 - 64) / 2  # the plot's width, over two days
    dates = re.findall(r'<text class="tick x" x="([\d.]+)"[^>]* text-anchor="(start|end)"', chart)
    assert [(anchor, float(x)) for x, anchor in dates] == [  # the first and last dates over their columns
        ("start", float(rect["x"])), ("end", pytest.approx(float(rect["x"]) + band + float(rect["width"])))]
    tip = json.loads(html.unescape(re.search(r'data-tip="([^"]+)"', first).group(1)))
    assert [row[0] for row in tip["rows"]] == ["output", "other", "context", "user", "prefix"]  # as stacked, top first
    view = chart.split("Show as a table")[1]
    assert view.count("<tr>") == 1 + 2  # its head, then a row per day


def test_each_harness_chart_spans_the_same_dates_as_all_of_them(tmp_path, monkeypatch):
    _, _, page = _built(tmp_path)
    time = _section(page, "time")
    columns = [panel.count('<g class="col"') for panel in time.split('<div class="panel"')[1:]]
    assert len(columns) == 4 and len(set(columns)) == 1  # all, then each harness: the axis stays as the menu changes


def test_dates_under_the_chart_are_evenly_spaced_and_end_on_the_newest():
    for n in (8, 16, 59):
        shown = sorted(dashboard._label_positions(n))
        assert shown[-1] == n - 1 and len(set(b - a for a, b in zip(shown, shown[1:]))) == 1 and len(shown) <= 7


def test_a_long_folder_keeps_its_end():
    whole, short = dashboard._project("/srv/builds/team/very-long-folder-name/harnesstax/src")
    assert whole.endswith("harnesstax/src") and short.startswith("…/") and short.endswith("harnesstax/src")
    assert len(short) <= dashboard.PROJECT_WIDTH + 2
    assert dashboard._project("/w") == ("/w", "/w")


def test_one_page_with_a_menu_per_section_and_notes_by_the_total(tmp_path, monkeypatch):
    _, _, page = _built(tmp_path, ["6 sessions with no price for their models are left out."])
    assert 'role="tab' not in page and "<nav role" not in page and page.count("<h1>") == 1
    assert re.findall(r'<section id="([a-z]+)"', page) == ["cost", "time", "sessions", "tools", "subagents"]
    menus = dict(re.findall(r'<select id="[a-z]+-pick" data-pick="([a-z]+)">(.*?)</select>', page))
    every = ["all", "claude-code", "codex", "pi"]
    for key in ("cost", "time", "sessions"):
        assert re.findall(r'<option value="([a-z-]+)"', menus[key]) == every, key
        assert ">All harnesses<" in menus[key]
    for key in ("tools", "subagents"):  # a tool or a subagent belongs to one harness
        assert re.findall(r'<option value="([a-z-]+)"', menus[key]) == every[1:], key
    for key in menus:  # each menu has its label, and its first choice is what the section shows
        assert f'<label class="vh" for="{key}-pick">' in page
        panels = re.findall(r'<div class="panel" data-for="([a-z-]+)"( hidden)?>', _section(page, key))
        assert key == "sessions" or [hidden for _, hidden in panels] == [""] + [" hidden"] * (len(panels) - 1)
    assert re.search(r'<p class="hero">[^<]+</p><p class="sub">[^<]+</p><div class="notes"><p>6 sessions', page)


def test_the_menu_of_where_the_cost_goes_stands_above_the_parts_it_changes(tmp_path, monkeypatch):
    summary, _, page = _built(tmp_path)
    cost = _section(page, "cost")
    head, bars, rest = re.split(r'<div class="bars">|<div class="picker">', cost)
    assert "<select" not in head and "<select" not in bars and '<select id="cost-pick"' in rest  # the bars stay
    assert cost.count('<table class="parts">') == 4  # all, then each
    codex = re.search(r'<div class="panel" data-for="codex" hidden>(.*?)</div>', cost, re.S).group(1)
    assert codex.startswith('<div class="hang"><table class="parts">')  # the table alone: one column


def test_the_page_keeps_to_one_column_and_says_each_number_once(tmp_path, monkeypatch):
    summary, reports, page = _built(tmp_path)
    assert 'class="pair"' not in page and "<dl" not in _section(page, "cost")  # no numbers beside the parts table
    assert "Prices are API list prices" not in page and page.count("at API prices") == 1
    assert '<p class="defs"><b>Prefix:</b> sent again with every call. <b>Accumulated context:</b> grows with every ' \
        'call. <b>Other:</b> compaction requests, input not in the log.</p>' in page


def test_one_page_lists_each_session_once_and_escapes_what_logs_hold(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    sessions(tmp_path)
    reports, failed = overview.collect(logs.everywhere([tmp_path]))
    page = dashboard.page(overview.summarize(reports), reports, ["a note"])
    assert "&lt;b&gt;project&lt;/b&gt;" in page and "<b>project</b>" not in page
    assert page.count('<details class="session"') == 3  # each session once, with its report under its row
    assert page.count('<div class="report">') == 3 and "<pre" not in page
    assert page.count("a session to open its report.") == 1  # the list says that its rows open
    assert 'class="glance"' not in page and 'class="harnesses"' not in page  # no "In short" panel, no harness table
    assert "a note" in page


def test_sessions_come_a_page_at_a_time_and_the_harness_column_only_under_all(tmp_path, monkeypatch):
    summary, reports, _ = _built(tmp_path)
    row = summary["all"]["sessions_list"][0]
    rows = [dict(row, path=f"/logs/{i}.jsonl", total=100.0 - i) for i in range(25)]
    page = dashboard._sessions(rows, {}, [("all", "All harnesses", None)])
    hidden = re.findall(r'<details class="session"[^>]*?( hidden)?>', page)
    assert len(hidden) == 25 and hidden.count(" hidden") == 25 - dashboard.PAGE  # the script pages the rest
    assert f'data-page="{dashboard.PAGE}"' in page and '<nav class="pager" aria-label="Pages of sessions">' in page
    assert 'class="sessions with-harness"' in page and ".sessions:not(.with-harness) .harness { display: none; }" \
        in dashboard.TEMPLATE
    assert 'data-cost="Most expensive sessions" data-date="Newest sessions"' in page  # the title follows the sort


def test_a_session_opens_to_figures_and_tables(monkeypatch):
    report = dashboard._report(_report(), 7)
    assert report.count('class="block ') == 4 and "data-roving" in report  # its parts as a bar, keyboard and all
    assert "bar-value" not in report  # its total is in its row, right above
    assert re.findall(r"<dt>([^<]+)</dt>", report) == [
        "Model calls", "Subagents", "Compactions", "Tools called", "Context overtook prefix", "Last call sent"]
    text = _text(report)
    assert "30 main · 12 subagent" in text and "$6.00 · 60%" in text and "<dd>at call 4</dd>" in report
    assert "main-agent call" not in text  # how many calls the main agent made is said once, under "Model calls"
    assert '<span class="nw">30 main</span> · <span class="nw">12 subagent</span>' in report  # whole when it wraps
    assert re.search(r'<td class="lead"><i class="sw context" aria-hidden="true"></i>Accumulated context</td>'
                     r'<td>\$6.00</td><td><span class="pill context">60%</span></td>', report)  # the costliest part
    assert report.count('class="pill ') == 1
    first = report.split('<table class="first">')[1].split("</table>")[0]  # the first request, grouped as the parts
    assert re.findall(r"<tr class=\"(group|sub)\">(?:<td[^>]*>(?:<i[^>]*></i>)?)([^<]+)<", first) == [
        ("group", "Prefix"), ("sub", "Tool definitions (3 tools)"), ("group", "User prompt")]
    assert re.search(r'<tr class="waste"><td class="lead"><i class="dot waste" aria-hidden="true"></i>2 tools never '
                     r"called</td><td>0</td><td>\$1.00</td>", report)  # in red
    assert "Built-in: Spare · MCP &lt;x&gt;: Gone" in report and 'id="tools-s7"' in report
    assert "cat &lt;secret&gt;.txt" in report and "<secret>" not in report
    assert "&lt;b&gt;odd&lt;/b&gt;" in report and "<b>odd</b>" not in report
    assert '<div class="small"><p>A note about &lt;this&gt; log.</p></div>' in report  # notes, in small type
    assert "c942a755" in report and "&lt;i&gt;app&lt;/i&gt;" in report


def test_a_session_whose_log_keeps_no_tool_definitions_says_so(monkeypatch):
    tools = dict(_report()["tools"], never_called=None, never_called_cost=0, count=None, declared=None)
    report = dashboard._report(_report(tools=tools), 0)
    assert "never called</td>" not in report and "Tools never called: not known for this session." in report
    assert "<td>Bash</td><td>20</td><td>–</td>" in report  # its definition's cost is not known, not $0


def test_subagents_are_neutral_bars_the_costliest_type_in_ink_and_bold():
    chart = dashboard._agents("Codex", {"main": {"calls": 50, "cost": 6.0}, "auxiliary": {"calls": 2, "cost": 0.5}},
                              {"started": 5, "cost": 1.5, "by_type": {
                                  "general-purpose": {"started": 2, "calls": 9, "cost": 1.5, "unpriced": 0},
                                  "auto-review": {"started": 3, "calls": 20, "cost": 0.0, "unpriced": 20}}}, 8.0)
    bars = re.findall(r'<div class="arow( sub)?( strong)?" role="img" aria-label="([^"]+)"', chart)
    assert [html.unescape(label).split(":")[0] for _, _, label in bars] == [
        "Main agent", "Subagents", "general-purpose", "auto-review", "Compaction requests"]
    assert [strong for _, strong, _ in bars] == ["", "", " strong", "", ""]  # the costliest type, alone
    marks = re.findall(r'<i class="([a-z ]+)" style="width:([\d.]+)%"', chart)
    assert {cls for cls, _ in marks} == {"nb", "nb strong"}  # never a part's colour, never red
    assert [float(w) for _, w in marks] == pytest.approx([75.0, 18.75, 18.75, 6.25])  # shares of one whole
    assert "no price" in chart and "$0.00" not in chart  # rather than a $0.00 that reads as free
    assert "Show as a table" in chart and chart.count("<tr") == 1 + 5 and "data-roving" in chart


def test_the_footer_says_where_the_numbers_come_from_and_links_the_paper():
    assert "nothing left it" not in dashboard.TEMPLATE
    assert '<p>The split follows the HarnessTax paper. Updated <span class="nw">{made}</span>.</p>' in \
        dashboard.TEMPLATE
    assert re.search(r'© 2026 HarnessTax authors</span>\s*<a href="https://arxiv.org/abs/2612.05657" '
                     r'rel="noreferrer">Paper</a>\s*<a href="https://github.com/HarnessTax/harnesstax" '
                     r'rel="noreferrer">GitHub</a>', dashboard.TEMPLATE)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_page_is_written_in_one_step_for_your_eyes_only(tmp_path, monkeypatch):
    summary, reports, _ = _built(tmp_path)
    path = tmp_path / "out" / "dashboard.html"
    path.parent.mkdir()
    path.write_text("old")
    dashboard.write(summary, reports, path, [])
    assert path.read_text().startswith("<!doctype html>") and os.stat(path).st_mode & 0o777 == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["dashboard.html"]  # nothing half-written left beside it


def test_a_single_harness_needs_no_menus(tmp_path, monkeypatch):
    summary, reports, _ = _built(tmp_path)
    one = copy.deepcopy(summary)
    one["harnesses"] = {"Pi": one["harnesses"]["Pi"]}
    page = dashboard.page(one, reports, [])
    assert "<select" not in page and 'class="panel" data-for="all"' in page


def test_a_sessions_split_bar_is_filled_by_the_parts_it_shows():
    """A part too thin to show leaves no gap at the bar's end, whose corner stays round."""
    bar = dashboard._thin({"prefix": 0.01, "context": 0.6, "other": 0.01, "output": 0.38}, 1.0)
    flex = [float(x) for x in re.findall(r"flex:([\d.]+) 1 0px", bar)]
    assert re.findall(r'class="(\w+)"', bar)[1:] == ["context", "output"] and sum(flex) == pytest.approx(1.0)
