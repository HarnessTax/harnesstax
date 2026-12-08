"""The report's words: lists in a sentence, the tools never called, named whole; amounts, shares, paths and lines
as a person reads them; one count of the session's tools; what subagents spent, out of the same total, and what
those with no price cost: not $0."""

import re
import textwrap

import pytest

from harnesstax import report
from harnesstax.analysis import analyze
from harnesstax.formatting import (BOLD, EIGHTHS, END, FULL, HATCH, PALETTES, WIDTH, dollars, foreground, listing,
                                   shorten, wrap)
from harnesstax.session import GROUP_LABELS, Agent, Call, Item, Price, Session, ToolCall, Usage
from harnesstax.split import split

PRICE = Price(input=1.0, cache_read=0.1, cache_write=1.25, cache_write_long=2.0, output=10.0)  # $ per million tokens
CLAUDE_ID, CODEX_ID = "4e2a9c1d-8b7f-4f3e-9a6d-1c2b3a4d5e6f", "019b2f4e-1a2b-7c3d-8e4f-5a6b7c8d9e0f"


def analyzed(calls, tool_calls=(), agents=(), harness="Claude Code", session=CLAUDE_ID):
    """The report of a hand-made session. Calls to model "m" cost PRICE; other models have no price."""
    for c in calls:
        c.price = PRICE if c.model == "m" else None
    s = Session(harness, "x", session, list(calls), {"main": Agent("main", "main"), **{a.id: a for a in agents}},
                list(tool_calls), tool_defs_logged=True)
    return analyze(s, split(s))


def uncolored(text: str) -> str:
    """Colored text as it reads without its colors, less the bar of the whole cost above "Where the cost goes",
    which only colors draw."""
    lines = re.sub(r"\x1b\[[0-9;]*m", "", text).split("\n")
    head = next(i for i, line in enumerate(lines) if line.startswith("Where the cost goes"))
    assert set(lines[head - 1]) <= {FULL, HATCH}, lines[head - 1]
    return "\n".join(lines[:head - 1] + lines[head:])


def flat(r: dict) -> str:
    """A report's text on one line: what it says, whatever its rows."""
    text = report.render(r)
    assert all(len(line) <= WIDTH for line in text.splitlines())
    return " ".join(text.split())


def main_and_subagent(model="m", kind="Explore"):
    """A main call of $1.00 and a subagent's call that costs $0.50 when its model has a price."""
    main = Call("main", "m", Usage(fresh=600_000, output=40_000), [], 0, [Item("user", 300)])
    sub = Call("a1", model, Usage(fresh=200_000, output=30_000), [], 0, [Item("agent_message", 300)],
               role="subagent")
    return [main, sub], [Agent("a1", kind, "main")]


@pytest.mark.parametrize("items, most, text", [
    (["a"], None, "a"),
    (["a", "b"], None, "a and b"),
    (["a", "b", "c"], None, "a, b and c"),
    (list("abcdef"), 5, "a, b, c, d, e and f"),  # never "and 1 more": the last name takes no more room
    (list("abcdefg"), 5, "a, b, c, d, e and 2 more"),
])
def test_a_list_reads_as_a_sentence(items, most, text):
    assert listing(items, most) == text


def _never(name: str, source: str = "built-in") -> dict:
    return {"name": name, "source": source, "cost": 1.0, "tokens": 100}


def test_tools_never_called_are_named_whole_by_where_they_come_from():
    builtin = ["Workflow", "SendFeedback", "AskUserQuestion", "Agent", "ScheduleWakeup", "ListAgents", "EnterWorktree"]
    never = [_never(n) for n in builtin]
    never += [_never(f"mcp__claude-artifacts__publish_files_{i}", "MCP claude-artifacts") for i in range(7)]
    never += [_never("mcp__github__create_issue", "MCP github")]
    unused = {"MCP claude-artifacts": {"tools": 7, "cost": 7.0, "called": False}}  # github: another tool was called
    assert report.never_called(never, unused) == [
        "Built-in: Workflow, SendFeedback, AskUserQuestion, Agent, ScheduleWakeup and 2 more",
        "MCP claude-artifacts: all 7 tools",
        "MCP github: create_issue",
    ]


def test_past_three_mcp_servers_the_rest_share_a_line():
    never = [_never(f"mcp__{s}__search", f"MCP {s}") for s in ("gmail", "slack", "drive", "figma", "linear")]
    assert report.never_called(never, {})[3:] == ["2 more MCP servers: figma and linear"]


def test_an_mcp_tool_is_named_with_its_server_where_the_server_is_not_said():
    assert report.tool_name("mcp__claude_ai_Gmail__create_draft") == "create_draft (claude_ai_Gmail)"
    assert report.tool_name("mcp__claude_ai_Gmail__create_draft", server=False) == "create_draft"
    assert report.tool_name("Bash") == "Bash"


@pytest.mark.parametrize("x, text", [(0, "$0.00"), (0.00215, "<$0.01"), (0.0944, "$0.09"), (0.5, "$0.50"),
                                     (1234.5, "$1,234.50")])
def test_amounts_show_cents_and_less_than_a_cent(x, text):
    assert dollars(x) == text


def test_a_line_breaks_between_items_and_never_between_a_number_and_its_word():
    assert wrap("$0.52 at API prices · 5 model calls · no subagents · no compactions").splitlines() == [
        "$0.52 at API prices · 5 model calls · no subagents ·", "  no compactions"]
    assert wrap("HarnessTax · Codex session 019b2f4e-1a2b-7c3d · gpt-5.6-sol, codex-auto-review").splitlines() == [
        "HarnessTax · Codex session 019b2f4e-1a2b-7c3d ·", "  gpt-5.6-sol, codex-auto-review"]
    line = "  - " + "a" * 52 + " sent 45 times on average."  # "45" would end the first row
    assert textwrap.fill(line, WIDTH).splitlines()[0].endswith(" 45")
    assert wrap(line).splitlines()[1] == "    45 times on average."


@pytest.mark.parametrize("text, width, short", [
    ("/home/me/.claude/projects/-home-me/memory/MEMORY.md", 30, "…/-home-me/memory/MEMORY.md"),
    ("Read /work/research-next/scripts/PAPER_NOTES_PROTOCOL.md", 40, "Read …/scripts/PAPER_NOTES_PROTOCOL.md"),
    ("cd /tmp/claude-1000/-home-me/0b6f2c1e-7d1a-4c3b-9e8f-2a5d6c7b8e9f/scratchpad && make", 60,
     "cd …/0b6f2c1e-7d1a-4c3b-9e8f-2a5d6c7b8e9f/scratchpad && make"),  # the folders it must, no more
    ("cd /tmp/claude-1000/-home-me/0b6f2c1e-7d1a-4c3b-9e8f-2a5d6c7b8e9f/scratchpad && make", 40,
     "cd …/scratchpad && make"),
    ("--out=/tmp/a/b/c/d/e/f/g/report.html --verbose", 30, "--out=…/report.html --verbose"),
    ("/" + "y" * 70, 30, "…" + "y" * 29),  # no folder to drop: a path keeps its end
    ("x " * 40, 20, "x " * 9 + "x…"),  # not a path: the start, and "…" where it is cut
])
def test_a_cut_path_keeps_its_end_and_a_cut_says_so(text, width, short):
    assert shorten(text, width) == short


def test_what_subagents_spent_is_a_share_of_the_same_total():
    calls, agents = main_and_subagent()
    r = analyzed(calls, agents=agents)
    assert "Subagents: 1 started, 1 call, $0.50 (33%)" in flat(r)
    assert report.summary(r).endswith("· 1 subagent 33%")


def test_subagents_whose_model_has_no_price_say_so_instead_of_costing_nothing():
    calls, agents = main_and_subagent(model="my-model", kind="auto-review")
    r = analyzed(calls, agents=agents)
    text = flat(r)
    assert "Subagents: 1 started, 1 call, no price (my-model)" in text and "$0.00 (0%)" not in text
    assert re.search(r"\n  auto-review +1 started +1 call +no price\n", report.render(r))
    assert report.summary(r).endswith("· 1 subagent (no price)")
    # A type with a price, and one without: what the first spent, and the second apart.
    more = Call("a2", "m", Usage(fresh=200_000, output=30_000), [], 0, [Item("agent_message", 300)], role="subagent")
    r = analyzed(calls + [more], agents=agents + [Agent("a2", "Explore", "main")])
    text = report.render(r)
    assert "Subagents: 2 started, 2 calls, $0.50 (33%)" in text
    assert re.search(r"\n  Explore +1 started +1 call +\$0\.50\n  auto-review +1 started +1 call +no price\n", text)


def test_one_count_of_the_sessions_tools():
    """A tool that only a later request declares (loaded on the way), and one called with no definition in the log:
    "Tools", "First request" and the summary all count out of the same four tools."""
    bash, read, grep = (Item("tool_defs", 3000, name) for name in ("Bash", "Read", "Grep"))
    ls, listing_ = Item("response", 100, "Bash", "ls"), Item("tool_output", 900, "Bash", "ls")
    skill = Item("response", 100, "Skill", "review")
    calls = [Call("main", "m", Usage(fresh=3000, output=100), [bash, read], 0, [Item("user", 300)], [ls]),
             Call("main", "m", Usage(cache_read=3100, fresh=1500, output=100), [bash, read, grep], 1,
                  [ls, listing_], [skill])]
    r = analyzed(calls, [ToolCall("main", "Bash", "{}", "ls", ls, listing_),
                         ToolCall("main", "Skill", "{}", "review", skill)])
    text = flat(r)
    assert "Tools: 2 calls to 2 of 4 tools," in text
    assert "Tool definitions (2 of 4 tools)" in text
    assert report.summary(r).endswith("· 2/4 tools unused")


def test_a_tool_name_too_long_for_its_column_is_never_cut():
    """Cut, "request_user_input_async" read as "request_user_input", which the line of tools never called names."""
    asked, other = Item("tool_defs", 3000, "request_user_input_async"), Item("tool_defs", 3000, "request_user_input")
    ask = Item("response", 100, "request_user_input_async", "which one?")
    calls = [Call("main", "m", Usage(fresh=3000, output=100), [asked, other], 0, [Item("user", 300)], [ask]),
             Call("main", "m", Usage(cache_read=3000, fresh=200, output=10), [asked, other], 1, [ask])]
    r = analyzed(calls, [ToolCall("main", "request_user_input_async", "{}", "which one?", ask)], harness="Codex")
    lines = report.render(r).splitlines()
    row = lines.index("  request_user_input_async")
    assert re.match(r" +1 call +<?\$", lines[row + 1]) and not any("…" in line for line in lines)
    assert "    Built-in: request_user_input" in lines
    assert all(len(line) <= WIDTH for line in lines)


def test_a_table_says_less_than_one_percent_for_a_part_that_costs_something():
    prefix = [Item("system", 30), Item("tool_defs", 300_000, "Bash")]
    r = analyzed([Call("main", "m", Usage(fresh=100_000, output=100), prefix, 0, [Item("user", 300)])])
    assert re.search(r"\n    System prompt +<\$0\.01 +<1%\n", report.render(r))


def test_context_growth_in_plain_words():
    prefix, answer = [Item("system", 3000)], Item("response", 30, "text")
    output = Item("tool_output", 15_000, "Bash")
    calls = [Call("main", "m", Usage(fresh=1000, output=10), prefix, 0, [Item("user", 30)], [answer]),
             Call("main", "m", Usage(cache_read=1010, fresh=5000, output=10), prefix, 1, [answer, output]),
             Call("main", "m", Usage(cache_read=1010, fresh=300, output=10), prefix, 2, [Item("user", 900)])]
    text = flat(analyzed(calls))
    assert "Context growth: after 2 of 3 calls, the accumulated context had already cost more than the prefix." in text
    assert "The last call sent 1,310 input tokens, 1.3x the first; the largest call sent 6,010." in text


def test_counts_take_their_plural_and_a_cut_example_says_so():
    """A subagent's tool call that repeats the main agent's: one call, named with the end of its path."""
    path = "/home/me/work/a-project-with-a-long-name/docs/notes/PROTOCOL_FOR_REVIEWS.md"
    args = '{"file_path": "%s"}' % path
    asked, read = Item("response", 100, "Read", path), Item("tool_output", 3000, "Read", path)
    again, reread = Item("response", 100, "Read", path), Item("tool_output", 3000, "Read", path)
    calls = [Call("main", "m", Usage(fresh=1000, output=100), [], 0, [Item("user", 300)], [asked]),
             Call("main", "m", Usage(cache_read=1100, fresh=1000, output=10), [], 1, [asked, read]),
             Call("a1", "m", Usage(fresh=1000, output=100), [], 0, [Item("agent_message", 300)], [again],
                  role="subagent"),
             Call("a1", "m", Usage(cache_read=1100, fresh=1000, output=10), [], 1, [again, reread], role="subagent")]
    tool_calls = [ToolCall("main", "Read", args, path, asked, read), ToolCall("a1", "Read", args, path, again, reread)]
    r = analyzed(calls, tool_calls, agents=[Agent("a1", "Explore", "main")])
    text = flat(r)
    assert "1 subagent tool call repeated a call another agent had made" in text
    assert "e.g. Read …/docs/notes/PROTOCOL_FOR_REVIEWS.md" in text
    assert "Calls by role: 2 main · 2 subagent" in text


def test_compaction_requests_and_input_not_in_the_log_are_named_as_such():
    calls = [Call("main", "m", Usage(fresh=10_000, output=100), [], 0, [Item("user", 100)]),  # far more than its text
             Call("main", "m", Usage(fresh=5000, output=100), [], 0, [], role="auxiliary")]
    r = analyzed(calls)
    assert re.search(r"\n  Compaction requests +▒+ +<\$0\.01 +29%\n  Input not in the log +▒+ +<\$0\.01 +59%\n",
                     report.render(r))
    text = flat(r)
    assert "Calls by role: 1 main · 1 compaction" in text
    assert "Part of the input is not in the log: the harness sent text that its log does not keep." in text


def test_on_a_background_nobody_knows_the_text_keeps_the_terminals_color():
    """A light terminal that says nothing of its background showed Mocha's pale text at 1.4:1: the text, and the
    titles in bold, keep the terminal's color; the gray of what matters less stays."""
    calls, agents = main_and_subagent()
    r = analyzed(calls, agents=agents)
    colored = report.render(r, "unknown", body=True)
    assert uncolored(colored) == report.render(r)
    assert f"{BOLD}Where the cost goes{END}" in colored and foreground(PALETTES["unknown"]["muted"]) in colored
    assert not any(foreground(PALETTES[theme]["text"]) in colored for theme in ("dark", "light"))


@pytest.mark.parametrize("theme", ["dark", "light", "unknown"])
def test_titles_and_what_is_hot_are_bold_in_the_texts_color(monkeypatch, theme):
    """Blue means the prefix and gold the accumulated context, wherever HarnessTax colors: the report's titles, and
    the lines it wants seen (when the context overtook the prefix, the most expensive output), are bold instead."""
    monkeypatch.delenv("COLORTERM", raising=False)
    prefix, answer = [Item("system", 3000)], Item("response", 30, "text")
    output = Item("tool_output", 15_000, "Bash", "ls")
    calls = [Call("main", "m", Usage(fresh=1000, output=10), prefix, 0, [Item("user", 30)], [answer]),
             Call("main", "m", Usage(cache_read=1010, fresh=5000, output=10), prefix, 1, [answer, output]),
             Call("main", "m", Usage(cache_read=1010, fresh=300, output=10), prefix, 2, [Item("user", 900)])]
    colored = report.render(analyzed(calls), theme)
    for title in ("HarnessTax", "Where the cost goes", "First request:", "Tools:", "Context growth:"):
        assert f"{BOLD}{title}{END}" in colored, title
    assert f"{BOLD}Context growth:{END} {BOLD}after 2 of 3 calls" in colored
    assert f"  {BOLD}Most expensive output: Bash 'ls'" in colored


def test_the_header_names_a_session_by_enough_of_its_id():
    """Codex's and Pi's ids start with the time: sessions started together share the first 13 characters."""
    calls = [Call("main", "m", Usage(fresh=1000, output=10), [], 0, [Item("user", 30)])]
    assert report.render(analyzed(calls)).startswith("HarnessTax · Claude Code session 4e2a9c1d · m\n")
    first = report.render(analyzed(calls, harness="Codex", session=CODEX_ID)).splitlines()[0]
    assert first == "HarnessTax · Codex session 019b2f4e-1a2b-7c3d · m"


def test_the_prefix_a_log_does_not_split_is_named_apart_from_the_parts_it_holds():
    """Calls whose prefix the log keeps, and one whose prefix it does not: two rows that name the parts, and one
    that names both and says it is not split, rather than a row that reads as their sum."""
    known = [Item("tool_defs", 30_000, "Bash"), Item("system", 9000)]
    calls = [Call("main", "m", Usage(fresh=13_000, output=100), known, 0, [Item("user", 300)]),
             Call("main", "m", Usage(cache_read=13_000, fresh=200, output=100), known, 1, [Item("user", 300)]),
             Call("main", "m", Usage(fresh=12_000, output=100), [Item("harness_prompt", None)], 0, [Item("user", 30)])]
    rows = report._parts(analyzed(calls))
    assert [row["label"] for row in rows if row["depth"]][:3] == [
        "Tool definitions", "System prompt", "System prompt and tools, not split"]


# Where the cost goes: the overview's table, with a bar on each row that stands for a group of parts.

def every_kind_of_row():
    """A session whose table has every kind of row: groups with parts under them (one of them under 1%), the user
    prompts on their own, the two other parts at the top, each on its own, and an output partly reasoning."""
    k = 1000
    prefix = [Item("tool_defs", 9000 * k, "Bash"), Item("system", 3000 * k)]
    answer, output = Item("response", 600 * k, "text"), Item("tool_output", 9000 * k, "Bash", "ls")
    calls = [Call("main", "m", Usage(fresh=4000 * k, output=200 * k, reasoning=50 * k), prefix, 0,
                  [Item("user", 300 * k)], [answer]),
             Call("main", "m", Usage(cache_read=4100 * k, fresh=3500 * k, output=300 * k, reasoning=150 * k), prefix,
                  1, [answer, output]),
             Call("main", "m", Usage(fresh=1500 * k, output=100 * k), [], 0, [Item("user", 30 * k)]),  # input unlogged
             Call("main", "m", Usage(fresh=2000 * k, output=100 * k), [], 0, [], role="auxiliary")]  # a compaction
    return analyzed(calls)


def test_where_the_cost_goes_draws_a_bar_on_each_row_that_stands_for_a_group():
    """As the overview draws it: a bar of the row's share (20 columns for the whole cost, in eighths of a column;
    whole columns of hatch for "other"), all from one column, on a group's row or on a part's that stands alone for
    its group; none on the parts under a group. Without colors, the bars are plain blocks, and there is no bar of the
    whole cost. The output's reasoning is said in the overview's words."""
    text = report.render(every_kind_of_row())
    assert text.split("\n\n")[1].splitlines() == [
        "Where the cost goes                                 cost  % cost",
        "  Prefix                 ████▋                     $4.29     23%",
        "    Tool definitions                               $3.22     17%",
        "    System prompt                                  $1.07      6%",
        "  User prompts           ▏                         $0.12      1%",
        "  Accumulated context    ███▉                      $3.51     19%",
        "    Tool outputs                                   $3.45     19%",
        "    Earlier responses                              $0.06     <1%",
        "  Compaction requests    ▒▒                        $2.00     11%",
        "  Input not in the log   ▒▒                        $1.49      8%",
        "  Output (29% reasoning) ███████▋                  $7.00     38%"]
    assert all(len(line) <= WIDTH for line in text.splitlines())


@pytest.mark.parametrize("theme", ["dark", "light", "unknown"])
def test_in_color_each_bar_wears_its_groups_color_under_a_bar_of_the_whole_cost(monkeypatch, theme):
    """One meaning per color: a group's bars in its color (the dashboard's), and that color nowhere else. Above the
    table, a bar of the whole cost, as wide as the table, split into the groups in its order: the two other parts
    make one hatch. A group's name is bold, a part under 1% gray. Colors add no other text."""
    monkeypatch.delenv("COLORTERM", raising=False)
    r = every_kind_of_row()
    for body in (False, True):
        colored = report.render(r, theme, body)
        assert uncolored(colored) == report.render(r)
    palette, colored = PALETTES[theme], report.render(r, theme)
    lines = colored.splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith(f"{BOLD}Where the cost goes"))
    assert lines[head - 2] == "" and lines[head - 1] == "".join(f"{foreground(palette[g])}{text}{END}" for g, text in [
        ("prefix", FULL * 15), ("user", FULL), ("context", FULL * 12), ("other", HATCH * 12), ("output", FULL * 24)])
    bars = set(FULL + HATCH + EIGHTHS.strip())
    for g in GROUP_LABELS:
        painted = re.findall(re.escape(foreground(palette[g])) + "(.*?)" + re.escape(END), colored)
        assert len(painted) == (3 if g == "other" else 2) and all(set(text) <= bars for text in painted), g
    assert f"  {BOLD}Accumulated context{END}    {foreground(palette['context'])}███▉{END}" in colored
    assert f"    {foreground(palette['muted'])}Earlier responses" in colored


def test_a_long_name_moves_the_bars_and_the_table_keeps_to_64_columns():
    """The bars start a space after the longest name of a row that stands for its group, and give up columns rather
    than make the table wider than the report's 64 columns: "Output (100% reasoning)" leaves them 19, a prefix the
    log does not split, standing alone, 8."""
    calls = [Call("main", "m", Usage(fresh=4000, output=1000, reasoning=1000), [Item("system", 3000)], 0,
                  [Item("user", 30)])]
    assert report.render(analyzed(calls)).split("\n\n")[1].splitlines() == [
        "Where the cost goes                                 cost  % cost",
        "  System prompt           █▍                      <$0.01      7%",
        "  User prompts                                    <$0.01     <1%",
        "  Input not in the log    ▒▒▒▒                    <$0.01     21%",
        "  Output (100% reasoning) █████████████▋           $0.01     71%"]
    unsplit = [Item("harness_prompt", None)]
    calls = [Call("main", "m", Usage(fresh=12_000, output=1000), unsplit, 0, [Item("user", 30)]),
             Call("main", "m", Usage(cache_read=12_000, fresh=3000, output=100), unsplit, 1,
                  [Item("agent_message", 9000)])]
    r = analyzed(calls)
    assert report.render(r).split("\n\n")[1].splitlines() == [
        "Where the cost goes                                 cost  % cost",
        "  System prompt and tools, not split ███▉          $0.01     48%",
        "  User prompts                                    <$0.01     <1%",
        "  Messages between agents            ▉            <$0.01     11%",
        "  Output                             ███▎          $0.01     40%"]
    for theme in (None, "dark", "html"):
        text = re.sub(r"<[^>]+>|\x1b\[[0-9;]*m", "", report.render(r, theme)).replace("&lt;", "<")
        assert max(len(line) for line in text.splitlines()) == WIDTH, theme


def test_the_html_theme_keeps_its_table_without_bars():
    """The report as HTML draws no bar, in its table or above it: only the title and the column names are spans."""
    text = report.render(every_kind_of_row(), "html")
    assert not set(text) & set(FULL + HATCH + EIGHTHS.strip()) and "\x1b" not in text
    assert text.split("\n\n")[1].splitlines()[:5] == [
        '<span class="title">Where the cost goes</span>                                 <span class="muted">cost  '
        '% cost</span>',
        "  Prefix                                           $4.29     23%",
        "    Tool definitions                               $3.22     17%",
        "    System prompt                                  $1.07      6%",
        "  User prompts                                     $0.12      1%"]
