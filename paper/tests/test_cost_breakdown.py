"""Section 6 (RQ3) and Appendices B.2 and C: the paper's printed values, reproduced from the per-call records.

Each expected value is copied from the paper (arXiv:2612.05657v1), with the figure, table or section that prints it.
Table rows are the paper's own rows.
"""

import pytest

from harnesstax_paper import cost_breakdown as ca
from harnesstax_paper import data, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")
archives = pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                              reason="run archives not downloaded (python fetch.py --traces)")

H = ("cc", "codex", "pi")


def printed(value: float, text: str) -> bool:
    """Does `value` print as `text` at the text's precision?"""
    digits = len(text.split(".")[1]) if "." in text else 0
    return f"{value:.{digits}f}" == text


def check(values: dict, expected: dict) -> None:
    wrong = {k: (f"{values[k]:.4f}", v) for k, v in expected.items() if not printed(values[k], v)}
    assert not wrong, wrong


def table_rows(text: str) -> list[list[str]]:
    """The data rows of a LaTeX table body, as lists of cells."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if "&" in line and line.endswith("\\\\") and not line.startswith(("Model &", "Category &", "Harness &")):
            rows.append([c.strip() for c in line.removesuffix("\\\\").split("&")])
    return rows


def same_table(name: str, paper: str) -> None:
    mine = [r for r in table_rows((style.OUT / f"{name}.tex").read_text()) if not _header(r)]
    theirs = [r for r in table_rows(paper) if not _header(r)]
    assert len(mine) == len(theirs), (len(mine), len(theirs))
    wrong = [(a, b) for a, b in zip(mine, theirs) if a != b]
    assert not wrong, wrong


def _header(row: list[str]) -> bool:
    return row == ["", "GPT-5.6 Sol", "GPT-5.6 Luna"] or any(
        k in "".join(row) for k in ("multicolumn{3}{c}", "multicolumn{5}{c}", "multicolumn{8}{c}", "appBhead",
                                    "Runs with", "rotatebox"))


# ------------------------------------------------------------------------------------------------- figures


def test_steps_main():
    """Figure 5 and its caption: Claude Code takes 1.3-2.1x Pi's turns but costs 2.1-6.1x as much."""
    t = ca.figure_steps_main()
    expected = {
        ("tb4", "fable"): (("52", "79", "40"), ("$26.26", "$23.32", "$12.24"), "1.3", "2.1"),
        ("tb4", "sol"): (("162", "108", "77"), ("$27.81", "$7.20", "$4.56"), "2.1", "6.1"),
        ("swe", "luna"): (("42", "22", "27"), ("$0.152", "$0.035", "$0.030"), "1.5", "5.1"),
    }
    for (bench, m), (turns, cost, turn_ratio, cost_ratio) in expected.items():
        rows = t.loc[bench].loc[m]
        for h, x, c in zip(H, turns, cost):
            assert printed(rows.loc[h, "turns"], x) and printed(rows.loc[h, "main"], x)
            assert printed(rows.loc[h, "cost"], c[1:])
        assert printed(rows.loc["cc", "turns"] / rows.loc["pi", "turns"], turn_ratio)
        assert printed(rows.loc["cc", "cost"] / rows.loc["pi", "cost"], cost_ratio)
    assert printed(t.loc["tb4"].loc[("sol", "cc"), "subagent"], "291")
    assert printed(t.loc["swe"].loc[("luna", "cc"), "subagent"], "49")


STEPS_TB4 = {  # Figure 12: turns, subagent calls (where labeled) and cost, per harness
    "fable": (("52", "79", "40"), ("1.6", "6.3", None), ("26.26", "23.32", "12.24")),
    "opus55": (("116", "179", "83"), ("2.5", None, None), ("11.97", "15.53", "12.02")),
    "opus48": (("106", "170", "66"), ("4.8", None, None), ("16.48", "26.36", "12.53")),
    "sonnet": (("67", "111", "79"), ("2.3", "0.4", None), ("7.36", "11.76", "13.98")),
    "haiku": (("64", "67", "69"), ("0.3", None, None), ("0.78", "0.66", "0.84")),
    "sol": (("162", "108", "77"), ("291", None, None), ("27.81", "7.20", "4.56")),
    "luna": (("144", "225", "138"), ("247", None, None), ("1.18", "0.85", "0.55")),
    "kimi": (("100", "127", "124"), ("0.2", None, None), ("6.49", "8.57", "14.70")),
}
STEPS_SWE = {  # Figure 13, left
    "fable": (("14", "14", "15"), (None, None, None), ("1.33", "0.89", "0.67")),
    "opus55": (("9.7", "10", "9.4"), (None, None, None), ("0.26", "0.16", "0.16")),
    "opus48": (("21", "20", "18"), ("0.1", None, None), ("0.98", "0.69", "0.47")),
    "sonnet": (("20", "32", "32"), ("2.9", None, None), ("0.67", "0.66", "0.68")),
    "haiku": (("41", "63", "60"), ("9", None, None), ("0.43", "0.39", "0.37")),
    "sol": (("32", "20", "21"), ("17", None, None), ("1.54", "0.56", "0.44")),
    "luna": (("42", "22", "27"), ("49", None, None), ("0.15", "0.04", "0.03")),
    "kimi": (("30", "28", "29"), (None, None, None), ("0.78", "0.49", "0.46")),
}
STEPS_TB2 = {  # Figure 13, right
    "fable": (("14", "16", "13"), (None, None, None), ("1.75", "1.61", "1.08")),
    "opus55": (("9.4", "12", "10"), (None, None, None), ("0.41", "0.33", "0.31")),
    "opus48": (("17", "24", "17"), (None, None, None), ("1.01", "1.34", "0.76")),
    "sonnet": (("17", "24", "18"), ("0.4", "0.6", None), ("0.73", "0.84", "0.61")),
    "haiku": (("27", "31", "31"), ("0.9", None, None), ("0.29", "0.24", "0.25")),
    "sol": (("27", "22", "15"), ("11", None, None), ("1.21", "0.81", "0.46")),
    "luna": (("30", "32", "24"), ("20", None, None), ("0.09", "0.07", "0.05")),
    "kimi": (("17", "22", "18"), (None, None, None), ("0.53", "0.46", "0.38")),
}


def _check_steps(t, expected):
    for m, (turns, subs, costs) in expected.items():
        for h, x, s, c in zip(H, turns, subs, costs):
            assert printed(t.loc[(m, h), "turns"], x), (m, h)
            assert printed(t.loc[(m, h), "cost"], c), (m, h)
            if s:
                assert printed(t.loc[(m, h), "subagent"], s), (m, h)


def test_steps_full():
    """Figures 12 and 13, with their brackets (Claude Code / Pi with Fable 5)."""
    tb4 = ca.figure_steps_full_tb4()
    _check_steps(tb4, STEPS_TB4)
    both = ca.figure_steps_swe_tb2()
    _check_steps(both.loc["swe"], STEPS_SWE)
    _check_steps(both.loc["tb2"], STEPS_TB2)
    brackets = {("tb4", "turns"): "1.3", ("tb4", "cost"): "2.1", ("swe", "turns"): "0.9", ("swe", "cost"): "2.0",
                ("tb2", "turns"): "1.1", ("tb2", "cost"): "1.6"}
    for (bench, column), x in brackets.items():
        assert printed(ca.ratio_to_pi(ca.steps(bench), column, "fable"), x)
    # Figure 13's caption: each SWE-bench Lite and TB2 pair covers 90 runs.
    assert set(both.runs) == {90}


def test_tb4_runs_with_records():
    """Captions of Figure 12 and Table 27: "Means cover all runs with per-call records, which include every run with a
    recorded cost (61-63 of 63 per pair) except for Codex with Kimi K3 (59 of 62 priced runs; $8.57 per run vs. $9.79
    in Table 7).\""""
    n = ca.text_numbers()
    runs = n["tb4_runs_per_pair"]
    others = [v for k, v in runs.items() if k != ("kimi", "codex")]
    assert (min(others), max(others)) == (61, 63) and runs[("kimi", "codex")] == 59
    assert n["tb4_priced_runs"][("kimi", "codex")] == 62
    assert all(v == n["tb4_priced_runs"][k] for k, v in runs.items() if k != ("kimi", "codex"))
    assert printed(ca.steps("tb4").loc[("kimi", "codex"), "cost"], "8.57")
    assert printed(n["tb4_priced_mean_cost"][("kimi", "codex")], "9.79")


FIRST_CALL_TB4 = {  # Figures 6 and 14 (a): labeled shares (%) of the first call
    ("fable", "cc"): {"tool_defs": "58"}, ("fable", "codex"): {"tool_defs": "40", "instructions": "54"},
    ("opus55", "cc"): {"tool_defs": "82"}, ("opus55", "codex"): {"tool_defs": "41", "instructions": "54"},
    ("opus48", "cc"): {"tool_defs": "53"}, ("opus48", "codex"): {"tool_defs": "40", "instructions": "54"},
    ("sonnet", "cc"): {"tool_defs": "49", "instructions": "20"},
    ("sonnet", "codex"): {"tool_defs": "40", "instructions": "54"},
    ("haiku", "cc"): {"tool_defs": "53", "instructions": "21"},
    ("haiku", "codex"): {"tool_defs": "41", "instructions": "54"},
    ("sol", "cc"): {"tool_defs": "64"}, ("sol", "codex"): {"instructions": "50"},
    ("luna", "cc"): {"tool_defs": "68"},
    ("kimi", "cc"): {"tool_defs": "54"}, ("kimi", "codex"): {"instructions": "55"},
}
COST_SHARES_TB4 = {  # Figure 14 (c): labeled shares (%) of the cost per run, and the mean cost at right
    ("fable", "cc"): ({"responses": "45", "output": "29"}, "26.26"),
    ("fable", "codex"): ({"tool_outputs": "16", "responses": "38", "output": "38"}, "23.32"),
    ("fable", "pi"): ({"tool_outputs": "21", "responses": "45", "output": "33"}, "12.24"),
    ("opus55", "cc"): ({"responses": "19", "output": "54"}, "11.97"),
    ("opus55", "codex"): ({"tool_outputs": "23", "responses": "30", "output": "42"}, "15.53"),
    ("opus55", "pi"): ({"tool_outputs": "22", "responses": "44", "output": "33"}, "12.02"),
    ("opus48", "cc"): ({"responses": "29", "output": "44"}, "16.48"),
    ("opus48", "codex"): ({"tool_outputs": "16", "responses": "39", "output": "38"}, "26.36"),
    ("opus48", "pi"): ({"responses": "53", "output": "32"}, "12.53"),
    ("sonnet", "cc"): ({"responses": "25", "output": "48"}, "7.36"),
    ("sonnet", "codex"): ({"responses": "39", "output": "44"}, "11.76"),
    ("sonnet", "pi"): ({"tool_outputs": "17", "responses": "59", "output": "23"}, "13.98"),
    ("haiku", "cc"): ({"tool_outputs": "18", "responses": "26", "output": "26"}, "0.78"),
    ("haiku", "codex"): ({"tool_outputs": "23", "responses": "31", "output": "34"}, "0.66"),
    ("haiku", "pi"): ({"tool_outputs": "29", "responses": "39", "output": "28"}, "0.84"),
    ("sol", "cc"): ({"tool_outputs": "39", "responses": "17", "output": "28"}, "27.81"),
    ("sol", "codex"): ({"tool_outputs": "48", "responses": "28", "output": "19"}, "7.20"),
    ("sol", "pi"): ({"tool_outputs": "46", "responses": "28", "output": "24"}, "4.56"),
    ("luna", "cc"): ({"tool_outputs": "43", "responses": "18", "output": "27"}, "1.18"),
    ("luna", "codex"): ({"tool_outputs": "47", "responses": "31", "output": "19"}, "0.85"),
    ("luna", "pi"): ({"tool_outputs": "45", "responses": "28", "output": "24"}, "0.55"),
    ("kimi", "cc"): ({"responses": "34", "output": "41"}, "6.49"),
    ("kimi", "codex"): ({"tool_outputs": "18", "responses": "45", "output": "32"}, "8.57"),
    ("kimi", "pi"): ({"tool_outputs": "16", "responses": "64", "output": "19"}, "14.70"),
}


def test_context_full():
    """Figure 14: shares of the first call (a), and of the cost per run with its mean (c)."""
    t = ca.figure_context_full()
    for key, labels in FIRST_CALL_TB4.items():
        for part, x in labels.items():
            assert printed(100 * t.loc[key, f"first_{part}"] / t.loc[key, "first_P"], x), (key, part)
    for key, (labels, total) in COST_SHARES_TB4.items():
        assert printed(t.loc[key, "total"], total), key
        for part, x in labels.items():
            assert printed(100 * t.loc[key, part] / t.loc[key, "total"], x), (key, part)


def test_context_main():
    """Figure 6: the dollar labels of (b); its other labels are those of Figure 14."""
    t = ca.figure_context_main()
    dollars = {("fable", "cc"): {"responses": "11.82", "output": "7.51"},
               ("fable", "codex"): {"tool_outputs": "3.82", "responses": "8.89", "output": "8.87"},
               ("fable", "pi"): {"responses": "5.51", "output": "3.98"},
               ("sol", "cc"): {"tool_outputs": "10.80", "responses": "4.73", "output": "7.85"}}
    for key, labels in dollars.items():
        for part, x in labels.items():
            assert printed(t.loc[key, part], x), (key, part)


SWE_FULL = {  # Figure 15: calls per run, cost per call (cents), mean input tokens per main-agent call (K)
    "fable": (("15", "14", "15"), ("8.7", "6.4", "4.3"), ("43.4", "23.5", "11.0")),
    "opus55": (("10", "10", "9"), ("2.7", "1.6", "1.7"), ("31.3", "21.8", "7.9")),
    "opus48": (("22", "20", "18"), ("4.4", "3.4", "2.6"), ("47.9", "28.9", "18.6")),
    "sonnet": (("24", "32", "32"), ("2.8", "2.0", "2.1"), ("49.6", "31.6", "29.5")),
    "haiku": (("51", "63", "60"), ("0.84", "0.63", "0.62"), ("59.4", "33.7", "30.8")),
    "sol": (("52", "20", "21"), ("2.9", "2.8", "2.1"), ("33.2", "31.1", "22.0")),
    "luna": (("92", "22", "27"), ("0.17", "0.16", "0.11"), ("46.4", "36.3", "24.3")),
    "kimi": (("31", "28", "29"), ("2.5", "1.7", "1.6"), ("44.1", "25.9", "20.1")),
}
SWE_COST_SHARES = {  # Figure 15 (b): labeled shares (%) of the cost per run
    ("fable", "cc"): {"prefix": "50", "output": "27"},
    ("fable", "codex"): {"prefix": "28", "tool_outputs": "17", "responses": "17", "output": "36"},
    ("fable", "pi"): {"tool_outputs": "25", "responses": "22", "output": "44"},
    ("opus55", "cc"): {"prefix": "47", "output": "30"},
    ("opus55", "codex"): {"prefix": "18", "tool_outputs": "21", "output": "46"},
    ("opus55", "pi"): {"tool_outputs": "29", "responses": "17", "output": "44"},
    ("opus48", "cc"): {"prefix": "48", "output": "24"},
    ("opus48", "codex"): {"prefix": "28", "tool_outputs": "22", "responses": "19", "output": "29"},
    ("opus48", "pi"): {"tool_outputs": "27", "responses": "28", "output": "36"},
    ("sonnet", "cc"): {"prefix": "44", "output": "26"},
    ("sonnet", "codex"): {"prefix": "19", "tool_outputs": "22", "responses": "25", "output": "33"},
    ("sonnet", "pi"): {"tool_outputs": "29", "responses": "29", "output": "37"},
    ("haiku", "cc"): {"prefix": "40", "tool_outputs": "27", "output": "19"},
    ("haiku", "codex"): {"prefix": "22", "tool_outputs": "35", "responses": "22", "output": "22"},
    ("haiku", "pi"): {"tool_outputs": "36", "responses": "26", "output": "31"},
    ("sol", "cc"): {"prefix": "30", "tool_outputs": "38", "output": "22"},
    ("sol", "codex"): {"prefix": "20", "tool_outputs": "45", "output": "23"},
    ("sol", "pi"): {"tool_outputs": "54", "output": "29"},
    ("luna", "cc"): {"prefix": "20", "tool_outputs": "53", "output": "17"},
    ("luna", "codex"): {"tool_outputs": "48", "output": "26"},
    ("luna", "pi"): {"tool_outputs": "53", "output": "31"},
    ("kimi", "cc"): {"prefix": "30", "responses": "24", "output": "33"},
    ("kimi", "codex"): {"prefix": "17", "tool_outputs": "18", "responses": "26", "output": "38"},
    ("kimi", "pi"): {"tool_outputs": "21", "responses": "29", "output": "46"},
}
SWE_INPUT_SHARES = {  # Figure 15 (c): labeled shares (%) of the main-agent calls' input
    ("fable", "cc"): {"prefix": "77"},
    ("fable", "codex"): {"prefix": "63", "tool_outputs": "17", "responses": "18"},
    ("fable", "pi"): {"prefix": "19", "tool_outputs": "40", "responses": "36"},
    ("opus55", "cc"): {"prefix": "81"}, ("opus55", "codex"): {"prefix": "66", "tool_outputs": "20"},
    ("opus55", "pi"): {"prefix": "27", "tool_outputs": "42", "responses": "26"},
    ("opus48", "cc"): {"prefix": "67", "tool_outputs": "16", "responses": "16"},
    ("opus48", "codex"): {"prefix": "51", "tool_outputs": "23", "responses": "24"},
    ("opus48", "pi"): {"tool_outputs": "39", "responses": "47"},
    ("sonnet", "cc"): {"prefix": "65", "responses": "20"},
    ("sonnet", "codex"): {"prefix": "35", "tool_outputs": "29", "responses": "36"},
    ("sonnet", "pi"): {"tool_outputs": "45", "responses": "48"},
    ("haiku", "cc"): {"prefix": "56", "tool_outputs": "28", "responses": "16"},
    ("haiku", "codex"): {"prefix": "32", "tool_outputs": "41", "responses": "25"},
    ("haiku", "pi"): {"tool_outputs": "56", "responses": "37"},
    ("sol", "cc"): {"prefix": "58", "tool_outputs": "29"}, ("sol", "codex"): {"prefix": "29", "tool_outputs": "57"},
    ("sol", "pi"): {"tool_outputs": "76", "responses": "18"},
    ("luna", "cc"): {"prefix": "43", "tool_outputs": "45"}, ("luna", "codex"): {"prefix": "21", "tool_outputs": "64"},
    ("luna", "pi"): {"tool_outputs": "77", "responses": "17"},
    ("kimi", "cc"): {"prefix": "46", "tool_outputs": "18", "responses": "36"},
    ("kimi", "codex"): {"prefix": "36", "tool_outputs": "25", "responses": "39"},
    ("kimi", "pi"): {"tool_outputs": "39", "responses": "53"},
}


def test_swe_full():
    """Figure 15: (a) calls and cost per call, (b) cost shares and mean cost, (c) input shares and mean input per
    main-agent call; (d) is Table 30's SWE-bench Lite columns. The caption: 90 runs per pair."""
    t = ca.figure_swe_full()
    for m, (calls, cents, k_tokens) in SWE_FULL.items():
        for h, c, ct, k in zip(H, calls, cents, k_tokens):
            assert printed(t.loc[(m, h), "calls"], c), (m, h)
            assert printed(100 * t.loc[(m, h), "cost_per_call"], ct), (m, h)
            assert printed(t.loc[(m, h), "input_per_main_call"] / 1000, k), (m, h)
    for m, (_, _, costs) in STEPS_SWE.items():
        for h, c in zip(H, costs):
            assert printed(t.loc[(m, h), "cost"], c)
    for kind, expected in (("cost", SWE_COST_SHARES), ("input", SWE_INPUT_SHARES)):
        for key, labels in expected.items():
            for part, x in labels.items():
                assert printed(100 * t.loc[key, f"{kind}_{part}"], x), (kind, key, part)
    assert set(ca.steps("swe").runs) == {90}


# -------------------------------------------------------------------------------------------------- tables


@archives
def test_subagents_table():
    """Table 24 (reads Claude Code's records in the TB4 archives)."""
    ca.table_subagents()
    same_table("table24_claude_code_subagents", r"""
Fable 5 & 63 & 2 & 0.08 & 11 & 1.6 & 3.3 & 52.1 \\
Opus 5.5 & 63 & 2 & 0.10 & 24 & 2.5 & 1.8 & 115.7 \\
Opus 4.8 & 63 & 7 & 0.43 & 11 & 4.8 & 3.6 & 105.6 \\
Sonnet 4.6 & 62 & 7 & 0.19 & 9.5 & 2.3 & 1.2 & 66.7 \\
Haiku 4.5 & 63 & 2 & 0.03 & 10.5 & 0.3 & 0.3 & 63.5 \\
GPT-5.6 Sol & 63 & 63 & 9.49 & 21 & 291.3 & 62.4 & 162.1 \\
GPT-5.6 Luna & 63 & 60 & 4.27 & 38 & 247.3 & 58.3 & 143.7 \\
Kimi K3 & 63 & 1 & 0.05 & 5 & 0.2 & 0.4 & 100.3 \\
""")


@archives
def test_subagent_behavior_table():
    """Table 25 (reads Claude Code's records in the TB4 archives)."""
    ca.table_subagent_behavior()
    same_table("table25_subagent_behavior", r"""
Subagents started per run, by the main agent / by other subagents & 6.1 / 4.6 & 4.0 / 0.3 \\
Model calls per subagent: median / mean / maximum & 21 / 31 / 414 & 38 / 58 / 754 \\
Subagent types (\% of subagents): general-purpose / Explore / Plan & 83 / 14 / 3 & 58 / 36 / 6 \\
Calls made by general-purpose subagents (\% of subagent calls) & 88 & 70 \\
Subagent tool calls that run shell commands or read files (\%) & 91 & 87 \\
Subagents that edit or write a file (\%) & 10 & 6 \\
Subagent file reads of a file another agent has already read (\%) & 73 & 57 \\
Subagent tool calls that repeat another agent's call (\%) & 18 & 10 \\
Subagents whose prompt shares $\geq$60\% of its words with an earlier subagent's (\%) & 19 & 1 \\
Baseline: main-agent tool calls that repeat its own earlier call (\%) & 10 & 5 \\
""")


def test_unused_tools_table():
    """Table 26."""
    ca.table_unused_tools()
    same_table("table26_unused_tools", r"""
Multi-agent workflows & \texttt{Workflow} & 10.2 & 2.5 & 10.8 & 6.4 & 6.3 & 5.2 & 3.2 & 7.2 & 3.0 & 0.7 & 2.8 & 2.3 & 5.3 & 1.3 & 1.4 & 3.0 \\
Design-system sync & \texttt{DesignSync} & 4.2 & 4.2 & 4.5 & 3.4 & 2.6 & 3.0 & 1.7 & 3.0 & 1.2 &  & 1.2 & 1.0 & 2.2 & 0.6 & 0.6 & 1.3 \\
Scheduled jobs & \texttt{CronCreate} & 2.2 & 2.2 & 2.3 & 1.7 & 1.3 & 1.5 & 0.9 & 1.5 & 0.6 & 0.6 & 0.6 & 0.5 & $\cdot$ & 0.3 & 0.3 & 0.6 \\
 & \texttt{CronDelete} & 0.2 & 0.2 & 0.2 & 0.2 & 0.1 & 0.1 & 0.1 & 0.1 & 0.1 & 0.0 & 0.1 & 0.0 & $\cdot$ & 0.0 & 0.0 & 0.1 \\
 & \texttt{CronList} & 0.1 & 0.1 & 0.1 & 0.1 & 0.1 & 0.1 & 0.1 & 0.1 & 0.0 & 0.0 & 0.0 & 0.0 & 0.1 & 0.0 & 0.0 & 0.0 \\
Loop wake-ups & \texttt{ScheduleWakeup} & 1.9 & 2.3 & 2.0 & 1.2 & 1.2 & 1.0 & $\cdot$ & 1.3 & 0.6 & 0.6 & 0.5 & 0.4 & 1.0 & 0.2 & $\cdot$ & 0.6 \\
Git worktrees & \texttt{EnterWorktree} & 1.9 & 1.9 & 2.0 & 1.6 & 1.5 & 1.7 & 1.3 & 1.3 & 0.6 & 0.5 & 0.6 & 0.5 & 1.0 & 0.7 & 0.7 & 0.6 \\
 & \texttt{ExitWorktree} & 1.2 & 1.2 & 1.3 & 1.0 & 0.9 & 1.1 & 0.8 & 0.8 & 0.4 & 0.3 & 0.4 & 0.3 & 0.6 & 0.4 & 0.5 & 0.4 \\
Code-review findings & \texttt{ReportFindings} & 1.0 & 1.0 & 1.0 & 0.8 & 0.6 & 0.7 & 0.4 & 0.7 & 0.3 & 0.2 & 0.3 & 0.2 & 0.5 & 0.1 & 0.1 & 0.3 \\
Notebooks & \texttt{NotebookEdit} & 0.8 & 0.8 & 0.9 & 0.5 & 0.5 & 0.5 & 0.3 & 0.6 & 0.2 & 0.2 & 0.3 & 0.2 & 0.4 & 0.3 & 0.2 & 0.2 \\
Task tracking & \texttt{TaskCreate} & 1.2 &  & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ &  & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
 & \texttt{TaskGet} & 0.5 &  & 0.5 & 0.4 & 0.3 & $\cdot$ & $\cdot$ & 0.3 & 0.1 &  & $\cdot$ & 0.1 & 0.3 & $\cdot$ & $\cdot$ & 0.1 \\
 & \texttt{TaskList} & 0.6 &  & 0.6 & 0.5 & 0.4 & $\cdot$ & $\cdot$ & 0.4 & 0.2 &  & $\cdot$ & 0.1 & 0.3 & $\cdot$ & $\cdot$ & 0.2 \\
 & \texttt{TaskUpdate} & 1.7 &  & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ &  & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
Background tasks & \texttt{TaskOutput} & 0.7 &  & $\cdot$ & 0.4 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ &  & $\cdot$ & 0.2 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
 & \texttt{TaskStop} & $\cdot$ & $\cdot$ & $\cdot$ & 0.3 & 0.3 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
Subagents, messages & \texttt{Agent} & 1.3 & 1.4 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & 0.9 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
 & \texttt{SendMessage} & 0.7 & 2.7 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & 0.5 & 0.2 & $\cdot$ & $\cdot$ & $\cdot$ & 0.4 & $\cdot$ & $\cdot$ & 0.2 \\
 & \texttt{ListAgents} &  & 0.5 &  &  &  &  &  &  &  & 0.1 &  & 0.0 &  &  &  &  \\
Skills & \texttt{Skill} & 0.8 & 0.8 & 0.9 & 0.7 & 0.6 & $\cdot$ & $\cdot$ & 0.6 & $\cdot$ & 0.2 & 0.3 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & 0.2 \\
Notifications & \texttt{PushNotification} &  &  &  &  &  &  &  &  &  &  &  & 0.0 &  &  &  &  \\
File writes & \texttt{Write} & $\cdot$ & 0.3 & $\cdot$ & 0.3 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
File reads & \texttt{Read} & $\cdot$ & 0.8 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ \\
\multicolumn{2}{@{}l}{All never-called tools (\% of cost)} & 31.2 & 22.9 & 27.1 & 19.3 & 16.8 & 14.8 & 8.7 & 19.4 & 7.5 & 3.5 & 7.1 & 6.0 & 12.1 & 4.0 & 3.9 & 7.9 \\
\multicolumn{2}{@{}l}{Tools never called / declared} & 18/23 & 16/19 & 13/23 & 16/23 & 14/23 & 10/23 & 9/23 & 15/23 & 13/23 & 33/40 & 11/23 & 15/26 & 11/23 & 10/23 & 9/23 & 14/23 \\
\multicolumn{2}{@{}l}{Runs} & 90 & 90 & 90 & 90 & 90 & 90 & 90 & 90 & 43 & 62 & 38 & 41 & 45 & 47 & 50 & 39 \\
Subagents & \texttt{spawn\_agent} & 4.4 &  & 4.4 & 3.0 & 3.4 &  &  & 2.6 &  &  &  &  & 1.8 &  &  & 0.9 \\
 & \texttt{send\_input} & 1.1 &  & 1.1 & 0.8 & 0.8 &  &  & 0.6 &  &  &  &  & 0.4 &  &  & 0.2 \\
 & \texttt{wait\_agent} & 0.5 &  & 0.5 & 0.4 & 0.4 &  &  & 0.3 &  &  &  &  & 0.2 &  &  & 0.1 \\
 & \texttt{close\_agent} & 0.4 &  & 0.4 & 0.3 & 0.3 &  &  & 0.2 &  &  &  &  & 0.2 &  &  & 0.1 \\
 & \texttt{resume\_agent} & 0.3 &  & 0.3 & 0.2 & 0.2 &  &  & 0.2 &  &  &  &  & 0.1 &  &  & 0.1 \\
 & \texttt{collaboration} &  &  &  &  &  & 2.4 &  &  &  &  &  &  &  & 0.8 &  &  \\
 & \texttt{multi\_agent\_v1} &  & 4.2 &  &  &  &  &  &  & $\cdot$ & 0.8 & $\cdot$ & $\cdot$ &  &  &  & \\
Goals & \texttt{create\_goal} & 0.5 & 0.3 & 0.5 & 0.3 & 0.4 &  &  & 0.3 & 0.1 & 0.1 & 0.1 & 0.1 & 0.2 &  &  & 0.1 \\
 & \texttt{get\_goal} & 0.2 & 0.1 & 0.2 & 0.1 & 0.1 &  &  & 0.1 & 0.0 & 0.0 & $\cdot$ & 0.0 & $\cdot$ &  &  & 0.0 \\
 & \texttt{update\_goal} & 1.2 & 0.8 & 1.2 & 0.8 & 0.9 &  &  & 0.7 & 0.3 & 0.1 & 0.2 & 0.2 & 0.5 &  &  & 0.2 \\
Questions to the user & \texttt{request\_user\_input} & 1.3 & 0.8 & 1.3 & 0.9 & 1.0 & 0.9 & 0.8 & 0.7 & 0.3 & 0.2 & 0.2 & 0.2 & 0.5 & 0.3 & 0.2 & 0.2 \\
Plans & \texttt{update\_plan} & 0.5 & 0.3 & $\cdot$ & $\cdot$ & $\cdot$ &  &  & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ &  &  & $\cdot$ \\
Image viewing & \texttt{view\_image} & 0.2 & 0.1 & $\cdot$ & 0.2 & $\cdot$ &  &  & 0.1 & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ & $\cdot$ &  &  & $\cdot$ \\
\multicolumn{2}{@{}l}{All never-called tools (\% of cost)} & 10.5 & 6.7 & 9.8 & 7.0 & 7.7 & 3.3 & 0.8 & 5.8 & 0.7 & 1.2 & 0.5 & 0.4 & 3.9 & 1.1 & 0.2 & 1.9 \\
\multicolumn{2}{@{}l}{Tools never called / declared} & 11/13 & 7/9 & 9/13 & 10/13 & 9/13 & 2/4 & 1/3 & 10/13 & 4/9 & 9/13 & 3/9 & 8/13 & 29/38 & 2/4 & 1/3 & 9/13 \\
\multicolumn{2}{@{}l}{Runs} & 90 & 90 & 90 & 90 & 90 & 90 & 90 & 90 & 61 & 63 & 62 & 59 & 63 & 46 & 45 & 5 \\
""")


def test_gap_table():
    """Table 27."""
    ca.table_gap()
    same_table("table27_extra_cost_over_pi", r"""
Fable 5 & Claude Code & 0.66 & 66 & 28 & $-4$ & 0 & 10 \\
 & Codex & 0.22 & 39 & 53 & $-6$ & 2 & 12 \\
Opus 5.5 & Claude Code & 0.10 & 62 & 55 & $-16$ & $-6$ & 9 \\
 & Codex & 0.00 & -- & -- & -- & -- & -- \\
Opus 4.8 & Claude Code & 0.50 & 68 & 20 & 0 & 0 & 12 \\
 & Codex & 0.22 & 32 & 43 & 11 & $-1$ & 15 \\
Sonnet 4.6 & Claude Code & $-0.01$ & -- & -- & -- & -- & -- \\
 & Codex & $-0.02$ & -- & -- & -- & -- & -- \\
Haiku 4.5 & Claude Code & 0.05 & -- & -- & -- & -- & -- \\
 & Codex & 0.02 & -- & -- & -- & -- & -- \\
GPT-5.6 Sol & Claude Code & 1.10 & 31 & 10 & 31 & 7 & 20 \\
 & Codex & 0.12 & 40 & 43 & 11 & 3 & 3 \\
GPT-5.6 Luna & Claude Code & 0.12 & 18 & 7 & 53 & 8 & 14 \\
 & Codex & 0.01 & 33 & 44 & 20 & 0 & 3 \\
Kimi K3 & Claude Code & 0.33 & 56 & 10 & 1 & 18 & 15 \\
 & Codex & 0.04 & -- & -- & -- & -- & -- \\
Fable 5 & Claude Code & 14.02 & 6 & 17 & 6 & 45 & 25 \\
 & Codex & 11.07 & 4 & 9 & 11 & 31 & 44 \\
Opus 5.5 & Claude Code & $-0.05$ & -- & -- & -- & -- & -- \\
 & Codex & 3.51 & 7 & 13 & 26 & $-17$ & 71 \\
Opus 4.8 & Claude Code & 3.95 & 16 & 33 & 7 & $-46$ & 83 \\
 & Codex & 13.83 & 3 & 8 & 17 & 28 & 44 \\
Sonnet 4.6 & Claude Code & $-6.62$ & $-5$ & $-7$ & 20 & 98 & $-4$ \\
 & Codex & $-2.22$ & $-6$ & $-13$ & 35 & 168 & $-86$ \\
Haiku 4.5 & Claude Code & $-0.05$ & -- & -- & -- & -- & -- \\
 & Codex & $-0.17$ & $-12$ & $-18$ & 54 & 67 & 7 \\
GPT-5.6 Sol & Claude Code & 23.25 & 5 & 10 & 37 & 15 & 29 \\
 & Codex & 2.64 & 3 & 8 & 52 & 27 & 11 \\
GPT-5.6 Luna & Claude Code & 0.63 & 8 & 11 & 42 & 9 & 30 \\
 & Codex & 0.30 & 2 & 5 & 50 & 37 & 10 \\
Kimi K3 & Claude Code & $-8.21$ & $-2$ & $-3$ & 18 & 87 & 2 \\
 & Codex & $-6.13$ & 0 & $-3$ & 13 & 89 & 1 \\
""")


def test_output_table():
    """Table 28."""
    ca.table_output()
    same_table("table28_output_per_turn", r"""
Fable 5 & 507 & 460 & 383 & 2,703 & 2,057 & 1,984 \\
Opus 5.5 & 412 & 372 & 377 & 2,463 & 1,771 & 2,413 \\
Opus 4.8 & 443 & 402 & 377 & 2,374 & 2,324 & 2,402 \\
Sonnet 4.6 & 530 & 446 & 532 & 3,307 & 3,018 & 2,707 \\
Haiku 4.5 & 346 & 269 & 391 & 627 & 670 & 687 \\
GPT-5.6 Sol & 194 & 320 & 306 & 550 & 647 & 707 \\
GPT-5.6 Luna & 205 & 350 & 281 & 549 & 590 & 720 \\
Kimi K3 & 574 & 440 & 484 & 1,659 & 1,449 & 1,529 \\
""")


def test_crossover_table():
    """Table 29."""
    ca.table_crossover()
    same_table("table29_prefix_context_crossover", r"""
Claude Code & Fable 5 & 14 & 2 & -- & 10 & 37 & 9 & 38 & 75 & 8 \\
 & Opus 5.5 & 9 & 8 & -- & 7 & 22 & 8 & 53 & 87 & 6 \\
 & Opus 4.8 & 18 & 10 & 45 & 10.5 & 48 & 11 & 83 & 97 & 15 \\
 & Sonnet 4.6 & 21 & 12 & 39 & 12 & 46 & 11 & 40.5 & 69 & 13 \\
 & Haiku 4.5 & 46.5 & 39 & 66 & 13 & 50 & 12 & 54 & 68 & 45 \\
 & GPT-5.6 Sol & 44 & 74 & 17 & 36 & 39 & 25 & 244 & 98 & 25 \\
 & GPT-5.6 Luna & 79 & 94 & 15 & 39 & 50 & 23 & 247 & 94 & 32 \\
 & Kimi K3 & 28.5 & 33 & 26 & 13 & 23 & 21 & 68 & 89 & 13 \\
Codex & Fable 5 & 13 & 61 & 11 & 11 & 37 & 19 & 56 & 89 & 3 \\
 & Opus 5.5 & 9 & 83 & 3 & 9 & 81 & 3 & 123 & 97 & 3 \\
 & Opus 4.8 & 16 & 67 & 14 & 16.5 & 37 & 32 & 120 & 100 & 4 \\
 & Sonnet 4.6 & 29 & 88 & 8 & 20.5 & 52 & 19 & 63 & 93 & 3 \\
 & Haiku 4.5 & 63.5 & 94 & 19 & 23.5 & 83 & 4 & 60 & 97 & 8 \\
 & GPT-5.6 Sol & 18 & 92 & 6 & 13 & 66 & 6 & 53 & 100 & 5 \\
 & GPT-5.6 Luna & 20 & 92 & 4 & 18 & 70 & 6 & 90 & 100 & 5 \\
 & Kimi K3 & 25 & 81 & 10 & 15.5 & 41 & 16 & 79 & 98 & 8 \\
Pi & Fable 5 & 13 & 99 & 3 & 10 & 81 & 4 & 25 & 92 & 2 \\
 & Opus 5.5 & 8 & 99 & 2 & 8 & 96 & 2 & 64 & 97 & 3 \\
 & Opus 4.8 & 11 & 91 & 4 & 12 & 100 & 2 & 54 & 100 & 3 \\
 & Sonnet 4.6 & 28.5 & 100 & 3 & 14 & 89 & 2 & 59 & 90 & 2 \\
 & Haiku 4.5 & 60 & 97 & 7 & 22 & 83 & 3 & 60 & 100 & 6 \\
 & GPT-5.6 Sol & 18.5 & 97 & 3 & 11 & 94 & 3 & 62 & 100 & 2 \\
 & GPT-5.6 Luna & 25.5 & 97 & 3 & 14 & 93 & 2 & 88 & 100 & 2 \\
 & Kimi K3 & 26 & 100 & 4 & 13 & 92 & 3 & 73 & 97 & 2 \\
""")


def test_exposure_table():
    """Table 30."""
    ca.table_exposure()
    same_table("table30_tool_output_exposure", r"""
Fable 5 & 51.9 & 42.8 & 43.3 & 11.3 & 10.8 & 12.5 & 12.8 & 12.7 & 10.5 \\
Opus 5.5 & 19.7 & 47.7 & 83.9 & 7.1 & 8.4 & 7.5 & 12.2 & 13.6 & 11.1 \\
Opus 4.8 & 31.1 & 43.8 & 57.0 & 18.7 & 17.4 & 22.2 & 17.2 & 22.0 & 21.4 \\
Sonnet 4.6 & 26.0 & 46.5 & 78.4 & 13.4 & 24.8 & 25.8 & 17.0 & 18.7 & 17.5 \\
Haiku 4.5 & 44.5 & 50.1 & 48.2 & 27.7 & 38.5 & 38.5 & 33.9 & 31.0 & 37.1 \\
GPT-5.6 Sol & 21.7 & 66.8 & 53.9 & 12.5 & 15.5 & 16.2 & 12.1 & 27.1 & 17.8 \\
GPT-5.6 Luna & 29.9 & 86.1 & 62.6 & 28.7 & 18.0 & 20.6 & 22.9 & 40.4 & 31.7 \\
Kimi K3 & 41.0 & 59.7 & 112.3 & 25.5 & 21.4 & 23.7 & 14.7 & 21.1 & 20.6 \\
""")


@archives
def test_subagent_behavior_blocks():
    """Table 25's block titles."""
    ca.table_subagent_behavior()
    tex = (style.OUT / "table25_subagent_behavior.tex").read_text()
    for title in ("Count and call depth", "Subagent types", "Tool usage", "Repeated work"):
        assert f"\\emph{{{title}}}" in tex


def test_exposure_caption():
    """Table 30's caption: "On TB4, Pi has the highest exposure with four of the eight models, Codex with three, and
    Claude Code with Fable 5.\""""
    highest = ca.text_numbers()["tb4_highest_exposure"]
    assert {h: len(m) for h, m in highest.items()} == {"cc": 1, "codex": 3, "pi": 4} and highest["cc"] == ["fable"]


# ------------------------------------------------------------------------------------------ numbers in the text


@pytest.fixture(scope="module")
def n():
    return ca.text_numbers()


def test_text_turns_calls_cost(n):
    """Section 6.1."""
    # "Claude Code makes as many calls as Pi with Fable 5 on SWE-bench Lite but costs twice as much, because its calls
    # carry 3.7x Pi's input tokens on average across all calls."
    check(n, {"swe_fable_cc_calls_vs_pi": "1.0", "swe_fable_cc_cost_vs_pi": "2.0",
              "swe_fable_cc_input_per_call_vs_pi": "3.7"})
    # "With the same model, Codex also makes no more calls than Pi but costs 1.3x as much, because its calls carry 2.1x
    # Pi's input tokens"
    assert n["swe_fable_codex_calls_vs_pi"] <= 1
    check(n, {"swe_fable_codex_cost_vs_pi": "1.3", "swe_fable_codex_input_per_call_vs_pi": "2.1"})
    # "Claude Code takes 1.3x Pi's turns with Fable 5 on TB4 but costs 2.1x as much on average"
    check(n, {"tb4_fable_cc_turns_vs_pi": "1.3", "tb4_fable_cc_cost_vs_pi": "2.1"})
    # "Codex takes more main-agent turns than Pi on TB4 across seven of the eight models in Figure 12 (all except
    # Haiku 4.5), and these extra turns account for most of its extra cost across five of those models."
    assert n["tb4_codex_more_turns_than_pi"] == 7 and n["tb4_codex_not_more_turns_than_pi"] == ["haiku"]
    assert n["tb4_codex_extra_turns_explain_most"] == 5


def test_text_subagents(n):
    """Section 6.1: subagents with GPT-5.6 models."""
    runs = n["tb4_cc_runs_with_subagents"]
    # "Claude Code starts subagents in nearly every TB4 run with GPT-5.6 models, compared with at most 7 runs for any
    # other model (Opus 4.8 and Sonnet 4.6)."
    assert runs["sol"] == 63 and runs["luna"] == 60
    others = {m: v for m, v in runs.items() if m not in ("sol", "luna")}
    assert max(others.values()) == 7 and {m for m, v in others.items() if v == 7} == {"opus48", "sonnet"}
    # "Codex, whose default instructions restrict subagents to explicit user requests, starts none with GPT-5.6 models."
    # App. C.2: "By default, Codex restricts subagents to explicit user requests, and they appear in only four runs."
    assert n["codex_gpt_subagent_calls"] == 0 and n["codex_runs_with_subagents"] == 4
    # "they account for 72% of Claude Code's extra cost over Pi with GPT-5.6 Luna on SWE-bench Lite"
    check(n, {"swe_luna_subagent_share_of_extra_cost": "0.72"})


def test_text_prefix(n):
    """Section 6.2."""
    # "Tool definitions and instructions account for 94% of Claude Code's extra cost over Pi with Fable 5 on SWE-bench
    # Lite"
    check(n, {"swe_fable_cc_prefix_share_of_extra": "0.94"})
    # "Claude Code's first call with Fable 5 carries 32K input tokens on TB4 (33.5K on SWE-bench Lite ...), mostly tool
    # definitions, while the task itself takes about 600. About 6K of these tokens are instructions in stored requests"
    first = n["tb4_fable_cc_first_call"]
    assert printed(first["total"] / 1000, "32") and printed(n["swe_fable_cc_first_call"] / 1000, "33.5")
    assert printed(first["task"] / 100, "6") and printed(first["instructions_stored"] / 1000, "6")
    # "Claude Code never calls 18 of its 23 tools in any SWE-bench Lite run with Fable 5, yet their definitions make up
    # 31% of its cost" (counts and share: Table 26). "... while Pi uses all four of its tools"
    assert set(n["pi_tools_declared_never_called"].values()) == {(4, 0)}
    # "The accumulated context makes up most of the input cost in 75% of Claude Code's TB4 runs with Fable 5 but in
    # almost none of its SWE-bench Lite runs" (Table 29: 75 and 2)
    # "Accumulated context accounts for 51% of Claude Code's extra cost over Pi on TB4 with Fable 5, and new output
    # accounts for another 25%"
    check(n, {"tb4_fable_cc_resent_share": "0.51", "tb4_fable_cc_output_share": "0.25"})


def test_appendix_method(n):
    """App. C.1: "Section 6 analyzes all 5,824 runs on SWE-bench Lite, TB2, and TB4 whose call costs sum to their recorded
    usage". App. C.3: "Although 79-97% of SWE-bench Lite input tokens are cache reads (90-97% in every pair except Pi
    with Opus 5.5), input still accounts for 54-83% of total cost.\""""
    assert sum(n["runs_analyzed"].values()) == 5824
    assert n["swe_cache_read_share"] == (79, 97)
    assert n["swe_cache_read_share_without_pi_opus55"] == (90, 97)
    assert n["swe_input_share_of_cost"] == (54, 83)


def test_appendix_short_tasks(n):
    """App. B.2.1."""
    # "With Fable 5, Claude Code takes 0.9x, 1.1x, and 1.3x Pi's turns on SWE-bench Lite, TB2, and TB4, yet costs 2.0x,
    # 1.6x, and 2.1x as much"
    check(n, {"swe_fable_cc_turns_vs_pi": "0.9", "tb2_fable_cc_turns_vs_pi": "1.1", "tb4_fable_cc_turns_vs_pi": "1.3",
              "swe_fable_cc_cost_vs_pi": "2.0", "tb2_fable_cc_cost_vs_pi": "1.6", "tb4_fable_cc_cost_vs_pi": "2.1"})
    # "With Claude models on SWE-bench Lite, its first call carries 25-34K input tokens, or 23-31K more than Pi's."
    assert n["swe_cc_claude_first_call_k"] == (25, 34) and n["swe_cc_claude_first_call_over_pi_k"] == (23, 31)
    # "Its cost per call is 2.0x Pi's with Fable 5, whose calls in Pi carry 11K input tokens, compared with 1.3x with
    # Sonnet 4.6 and Haiku 4.5, whose calls in Pi carry 30-31K."
    check(n, {"swe_fable_cc_cost_per_call_vs_pi": "2.0", "swe_fable_pi_input_per_call_k": "11",
              "swe_sonnet_cc_cost_per_call_vs_pi": "1.3", "swe_haiku_cc_cost_per_call_vs_pi": "1.3",
              "swe_sonnet_pi_input_per_call_k": "30", "swe_haiku_pi_input_per_call_k": "31"})


def test_appendix_subagents(n):
    """App. B.2.2."""
    # "With Sol, all 63 TB4 runs start subagents (9.5 per run on average, ...), which account for 62% of total cost and
    # 64% of calls." (9.5 and 62%: Table 24)
    check(n, {"tb4_sol_cc_subagent_share_of_calls": "0.64"})
    # "With Sol on TB4, Claude Code solves 20 of the 63 tasks while Pi, which has no subagents, solves 26"
    assert n["tb4_sol_tasks_solved"] == {"cc": 20, "pi": 26}
    # "Claude Code makes 17.3 subagent calls per run with Sol (46% of cost) and 49.0 with Luna (58%), compared with
    # 0.07 with Opus 4.8 (0.4%), 2.9 with Sonnet 4.6 (11%), and 9.0 with Haiku 4.5 (12%)."
    check(n["swe_cc_subagent_calls_per_run"], {"sol": "17.3", "luna": "49.0", "opus48": "0.07", "sonnet": "2.9",
                                               "haiku": "9.0"})
    check({m: 100 * v for m, v in n["swe_cc_subagent_share_of_cost"].items()},
          {"sol": "46", "luna": "58", "opus48": "0.4", "sonnet": "11", "haiku": "12"})


def test_appendix_unused_tools(n):
    """App. B.2.4."""
    # "Never-called tool definitions consume 9-31% of Claude Code's cost on SWE-bench Lite and 3-12% on TB4 depending on
    # the model, whereas Pi declares four tools and calls all four."
    assert [round(x) for x in n["swe_cc_never_called_share"]] == [9, 31]
    assert [round(x) for x in n["tb4_cc_never_called_share"]] == [3, 12]
    assert set(n["pi_tools_declared_never_called"].values()) == {(4, 0)}
    # "Codex's never-called tools ... make up 1-11% of its cost on SWE-bench Lite and 0.2-4% on TB4."
    assert [round(x) for x in n["swe_codex_never_called_share"]] == [1, 11]
    assert f"{n['tb4_codex_never_called_share'][0]:.1f}" == "0.2" and round(n["tb4_codex_never_called_share"][1]) == 4
    # "With Fable 5 on SWE-bench Lite, Claude Code calls only Bash, Read, Edit, Write, and TaskStop. The 18 tools it
    # never calls take 24.4K of the 33.5K tokens of each first request"
    assert n["swe_fable_cc_tools_called"] == ["Bash", "Edit", "Read", "TaskStop", "Write"]
    assert printed(n["swe_fable_cc_never_called_first_tokens"] / 1000, "24.4")
    # "A few TB4 runs also declare tools that the table does not list, each at 0.0% of cost: 22 browser tools in one
    # Claude Code run with Opus 5.5, 25 MCP tools (22 of them for a browser) in one Codex run with Haiku 4.5, and four
    # MCP tools in one Codex run each with Sonnet 4.6 and Opus 5.5."
    unlisted = n["tb4_unlisted_tools"]
    assert {k: (v["runs"], v["tools"], v["browser"]) for k, v in unlisted.items()} == {
        ("opus55", "cc"): (1, 22, 22), ("haiku", "codex"): (1, 25, 22), ("sonnet", "codex"): (1, 4, 0),
        ("opus55", "codex"): (1, 4, 0)}
    assert all(f"{100 * v['largest_share']:.1f}" == "0.0" for v in unlisted.values())
    # "With the four Claude models other than Opus 5.5, its first TB2 request contains 18.4-23.0K tokens, compared with
    # 32.2-33.6K on SWE-bench Lite." "... ToolSearch ... (7 TB2 runs call it)."
    assert n["tb2_cc_first_call_k"] == (18.4, 23.0) and n["swe_cc_first_call_k"] == (32.2, 33.6)
    assert n["tb2_runs_calling_toolsearch"] == 7


def test_appendix_gap(n):
    """App. B.2.5: the extra cost of one harness (shares add the table's rounded cells, as the text does)."""
    # "On SWE-bench Lite, the prefix (tool definitions and instructions) accounts for 88-94% of Claude Code's extra cost
    # with Fable 5 and Opus 4.8. On TB4, accumulated context and output exceed the prefix in every pair with shares in
    # Table 27 except Claude Code with Opus 4.8, where the prefix accounts for 49%."
    assert n["swe_prefix_share_fable_opus48"] == (88, 94)
    assert n["tb4_prefix_exceeds_rest"] == [("opus48", "cc")]
    check(n, {"tb4_opus48_cc_prefix_share": "0.49"})
    # "With the GPT-5.6 models, the prefix accounts for only 25-41% of Claude Code's extra cost. ... tool outputs that
    # account for 31% (Sol) and 53% (Luna) of the extra cost."
    assert n["swe_prefix_share_gpt"] == (25, 41)
    check(n["swe_tool_output_share_gpt"], {"sol": "0.31", "luna": "0.53"})
    # "On TB4, the prefix ... accounts for 15-49% of Claude Code's extra cost with every model where Claude Code costs
    # more, and for 7-20% of Codex's. ... output alone contributes 25-83% of Claude Code's extra cost (highest with
    # Opus 4.8)."
    assert n["tb4_cc_prefix_share"] == (15, 49) and n["tb4_codex_prefix_share"] == (7, 20)
    assert n["tb4_cc_output_share"] == (25, 83) and n["tb4_cc_output_share_highest"] == "opus48"
    # "With Fable 5, Sonnet 4.6, and Kimi K3, Claude Code also writes more per turn than Pi (1.36x, 1.22x, and 1.09x Pi's
    # output per turn). With the other five models it writes 0.76-1.02x as much per turn"
    per_turn = n["tb4_cc_output_per_turn_vs_pi"]
    check(per_turn, {"fable": "1.36", "sonnet": "1.22", "kimi": "1.09"})
    others = [v for m, v in per_turn.items() if m not in ("fable", "sonnet", "kimi")]
    assert f"{min(others):.2f}" == "0.76" and f"{max(others):.2f}" == "1.02"


def test_appendix_reasoning(n):
    """App. B.2.5, Reasoning."""
    # "Recorded usage separates reasoning tokens only for GPT-5.6 Sol, Luna, and Kimi K3 in Codex and Pi (55-74% of
    # output), and never for Claude models."
    assert n["tb4_reported_reasoning_pairs"] == [(m, h) for m in ("kimi", "luna", "sol") for h in ("codex", "pi")]
    assert n["tb4_reported_reasoning_share"] == (55, 74)
    # "reasoning accounts for 61% of Claude Code's output with Fable 5 on TB4, compared with 65% in Pi"
    check(n["tb4_fable_resent_reasoning_share"], {"cc": "0.61", "pi": "0.65"})


def test_appendix_crossover(n):
    """App. B.2.6."""
    # "With Claude models on SWE-bench Lite, 14% of its runs pass it, compared with 79% in Codex and 97% in Pi. On TB4,
    # where runs are longer, 79% of Claude Code's runs pass it."
    check({k: 100 * v for k, v in n.items() if k.endswith("claude_runs_past")},
          {"swe_cc_claude_runs_past": "14", "swe_codex_claude_runs_past": "79", "swe_pi_claude_runs_past": "97",
           "tb4_cc_claude_runs_past": "79"})
    # "Each Claude Code call on TB4 also adds 3.2-4.3x as much to the accumulated context as on SWE-bench Lite across
    # the Claude models other than Haiku 4.5 (2.9-3.5K tokens vs. 0.8-1.0K, or roughly 3,000 vs. 800 with Fable 5).
    # With Haiku 4.5, each call adds 0.9-1.0K tokens on both benchmarks, pushing its TB4 crossover to call 45."
    swe, tb4 = n["swe_cc_new_per_call"], n["tb4_cc_new_per_call"]
    models = ("fable", "opus55", "opus48", "sonnet")
    ratios = [tb4[m] / swe[m] for m in models]
    assert f"{min(ratios):.1f}" == "3.2" and f"{max(ratios):.1f}" == "4.3"
    assert [f"{min(tb4[m] for m in models) / 1000:.1f}", f"{max(tb4[m] for m in models) / 1000:.1f}"] == ["2.9", "3.5"]
    assert [f"{min(swe[m] for m in models) / 1000:.1f}", f"{max(swe[m] for m in models) / 1000:.1f}"] == ["0.8", "1.0"]
    assert round(tb4["fable"], -3) == 3000 and round(swe["fable"], -2) == 800
    assert f"{swe['haiku'] / 1000:.1f}" == "0.9" and f"{tb4['haiku'] / 1000:.1f}" == "1.0"
    assert ca.crossover().loc[("tb4", "haiku", "cc"), "crossover"] == 45
    # "Because Pi's prefix is small, 97% of its SWE-bench Lite and TB4 runs pass the crossover."
    check(n, {"swe_pi_runs_past": "0.97", "tb4_pi_runs_past": "0.97"})
    # "On SWE-bench Lite, where 88 of the 90 Claude Code runs end before the crossover, the prefix accounts for 94% of
    # the extra cost. On TB2, it accounts for 80% in the 57 pairs where the Claude Code run ends before the crossover,
    # and for 34% in the 33 pairs where the run passes it. On TB4, 47 of the 63 Claude Code runs pass the crossover,
    # and in those pairs the prefix accounts for 22% of the extra cost."
    p = n["paired_fable"]
    assert p[("swe", "before")][0] == 88 and p[("swe", "all")][0] == 90 and printed(p[("swe", "all")][1], "0.94")
    assert p[("tb2", "before")][0] == 57 and printed(p[("tb2", "before")][1], "0.80")
    assert p[("tb2", "passed")][0] == 33 and printed(p[("tb2", "passed")][1], "0.34")
    assert p[("tb4", "passed")][0] == 47 and p[("tb4", "all")][0] == 63 and printed(p[("tb4", "passed")][1], "0.22")


def test_appendix_exposure(n):
    """App. B.2.7: "An average tool output is sent 20-112 times on TB4 depending on the model-harness pair, and 7-40
    times on SWE-bench Lite and TB2." "Shell commands and file reads generate at least 90.7% of tool-output cost across
    all 24 model-harness pairs on the three benchmarks ..., whereas file edits account for at most 5.1%." (main-agent
    calls, as the paper counts them)"""
    assert n["tb4_exposure"] == (20, 112) and n["swe_tb2_exposure"] == (7, 40)
    assert n["tool_output_pairs"] == 72
    check(n, {"shell_read_min_share": "0.907", "edit_max_share": "0.051"})


def test_appendix_release_and_model(n):
    """App. B.2.8."""
    # "Opus 5.5 runs on Claude Code 2.1.280, whereas the other Claude Code pairs on SWE-bench Lite run on 2.1.224."
    assert n["swe_cc_release"] == {"fable": "2.1.224", "opus55": "2.1.280", "opus48": "2.1.224",
                                   "sonnet": "2.1.224", "haiku": "2.1.224"}
    # "On SWE-bench Lite, Claude Code's first request with Opus 5.5 contains 25,336 tokens and declares 19 tools,
    # compared with 32,176 tokens and 23 tools with Opus 4.8 on 2.1.224 (Pi's first request contains 2,553 tokens)."
    first = n["swe_first_call"]
    assert f"{first[('opus55', 'cc')]:,.0f}" == "25,336" and f"{first[('opus48', 'cc')]:,.0f}" == "32,176"
    assert f"{first[('opus55', 'pi')]:,.0f}" == "2,553"
    assert n["swe_cc_first_call_tools"] == {"opus55": 19, "opus48": 23}
    # "Opus 5.5 runs make 9.7 calls on average in Claude Code and 9.4 in Pi, compared with 22.0 and 18.2 for Opus 4.8."
    check(n["swe_calls"], {("opus55", "cc"): "9.7", ("opus55", "pi"): "9.4", ("opus48", "cc"): "22.0",
                           ("opus48", "pi"): "18.2"})
    # "Claude Code costs 1.63x, 1.32x, and 1.00x as much as Pi with Opus 5.5 on SWE-bench Lite, TB2, and TB4, compared
    # with 2.00x and 2.14x with Fable 5 on SWE-bench Lite and TB4."
    check(n["opus55_cc_cost_vs_pi"], {"swe": "1.63", "tb2": "1.32", "tb4": "1.00"})
    check(n, {"swe_fable_cc_cost_vs_pi": "2.00", "tb4_fable_cc_cost_vs_pi": "2.14"})
