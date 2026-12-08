"""Appendix B.1.13 (Cursor CLI: Figure 11, Tables 21-23) and Cursor CLI's numbers in Sections 3-4 and Appendix A: the
paper's printed values."""

import pytest

from harnesstax_paper import cursor_cli, data, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")
archives = pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                              reason="run archives not downloaded (python fetch.py --traces)")

# Table 21 (tab:repro-cursor): success rate (%) of Claude Code, Codex, Pi and Cursor CLI, then cost per run (USD), as
# printed
CELLS = r"""
Claude Opus 5.5 & 78.9 & 85.6 & 78.9 & 84.4 & 0.408 & 0.331 & 0.310 & 0.392 \\
GPT-5.6 Sol & 76.7 & 78.9 & 83.3 & 84.4 & 1.21 & 0.809 & 0.460 & 0.557 \\
GPT-5.6 Luna & 74.4 & 72.2 & 76.7 & 73.3 & 0.089 & 0.067 & 0.048 & 0.062 \\
Claude Fable 5 & 28.6 & 42.9 & 33.3 & 38.1 & 26.26 & 23.32 & 12.24 & 24.44 \\
Claude Opus 5.5 & 57.1 & 60.3 & 57.1 & 57.1 & 11.97 & 15.53 & 12.02 & 11.26 \\
GPT-5.6 Sol & 31.7 & 38.1 & 41.3 & 30.2 & 27.81 & 7.20 & 4.56 & 10.59 \\
GPT-5.6 Luna & 12.7 & 9.5 & 7.9 & 6.3 & 1.18 & 0.851 & 0.549 & 0.585 \\
Kimi K3 & 30.2 & 25.4 & 25.4 & 15.9 & 6.49 & 9.79 & 14.70 & 8.58 \\
Claude Fable 5 & 14.3 & 21.4 & 25.7 & 20.0 & 50.33 & 37.98 & 48.29 & 46.15 \\
Claude Opus 5.5 & 64.3 & 60.0 & 54.3 & 61.4 & 23.39 & 26.68 & 22.67 & 18.34 \\
GPT-5.6 Sol & 30.0 [21.4] & 17.1 & 20.0 & 18.6 & 58.92 & 18.05 & 7.43 & 18.45 \\
GPT-5.6 Luna & 4.3 [2.9] & 4.3 & 4.3 & 1.4 & 1.91 & 1.58 & 0.606 & 1.19 \\
Kimi K3 & 8.6 & 8.6 & 5.7 & 8.6 [7.1] & 11.98 & 19.11 & 20.09 & 14.91 \\
""".strip().splitlines()

# Table 22 (tab:repro-cursor-tests): Cursor CLI's cost ratio and success gap against Claude Code, Codex and Pi (bold:
# statistically detectable), as printed
TESTS = r"""
Claude Opus 5.5 & 0.96$\times$ & +5.6 & \textbf{1.19$\times$} & $-$1.1 & \textbf{1.27$\times$} & +5.6 \\
GPT-5.6 Sol & \textbf{0.46$\times$} & +7.8 & \textbf{0.69$\times$} & +5.6 & \textbf{1.21$\times$} & +1.1 \\
GPT-5.6 Luna & \textbf{0.69$\times$} & $-$1.1 & 0.92$\times$ & +1.1 & 1.28$\times$ & $-$3.3 \\
Claude Fable 5 & 0.93$\times$ & +9.5 & 1.06$\times$ & $-$4.8 & \textbf{2.00$\times$} & +4.8 \\
Claude Opus 5.5 & 0.94$\times$ & +0.0 & \textbf{0.73$\times$} & $-$3.2 & 0.94$\times$ & +0.0 \\
GPT-5.6 Sol & \textbf{0.38$\times$} & $-$1.6 & \textbf{1.47$\times$} & $-$7.9 & \textbf{2.32$\times$} & $-$11.1 \\
GPT-5.6 Luna & \textbf{0.49$\times$} & $-$6.3 & \textbf{0.69$\times$} & $-$3.2 & 1.07$\times$ & $-$1.6 \\
Kimi K3 & 1.32$\times$ & $-$14.3 & 0.84$\times$ & $-$9.5 & \textbf{0.58$\times$} & $-$9.5 \\
Claude Fable 5 & 0.92$\times$ & +5.7 & 1.21$\times$ & $-$1.4 & 0.96$\times$ & $-$5.7 \\
Claude Opus 5.5 & \textbf{0.78$\times$} & $-$2.9 & \textbf{0.70$\times$} & +1.4 & \textbf{0.81$\times$} & +7.1 \\
GPT-5.6 Sol & \textbf{0.31$\times$} & $-$11.4 & 1.02$\times$ & +1.4 & \textbf{2.48$\times$} & $-$1.4 \\
GPT-5.6 Luna & 0.62$\times$ & $-$2.9 & 0.75$\times$ & $-$2.9 & 1.96$\times$ & $-$2.9 \\
Kimi K3 & 1.10$\times$ & +0.0 & \textbf{0.78$\times$} & +0.0 & 0.74$\times$ & +2.9 \\
""".strip().splitlines()

# Table 23 (tab:repro-cursor-subagents): runs, runs with subagents, subagents per run, most in one run, subagent share
# of cost (%), subagents on other models (runs)
SUBAGENTS = {
    ("tb2", "opus55"): (90, 0, "0.00", 0, "--", "--"),
    ("tb2", "sol"): (90, 3, "0.06", 3, "--", "--"),
    ("tb2", "luna"): (90, 4, "0.04", 1, "--", "--"),
    ("tb4", "fable"): (63, 0, "0.00", 0, "0", "--"),
    ("tb4", "opus55"): (63, 0, "0.00", 0, "0", "--"),
    ("tb4", "sol"): (63, 40, "1.84", 14, "32", "Composer 2.5 (14)"),
    ("tb4", "luna"): (63, 46, "1.59", 6, "43", "--"),
    ("tb4", "kimi"): (63, 0, "0.00", 0, "0", "--"),
    ("science", "fable"): (69, 1, "0.17", 12, "8", "--"),
    ("science", "opus55"): (70, 1, "0.10", 7, "3", "--"),
    ("science", "sol"): (70, 61, "3.20", 21, "57", "--"),
    ("science", "luna"): (68, 60, "2.35", 28, "53", "Opus 5.5, Sol (1 each)"),
    ("science", "kimi"): (70, 3, "1.99", 123, "10", "Opus 5.5, Sol, Gemini 4 Argon (1 each)"),
}
SHARE = ("the subagent share of cost needs the cost of each subagent's requests from Cursor's usage export; the "
         "release keeps only each run's total tokens from that export")


def table_rows(name):
    tex = (style.OUT / f"{name}.tex").read_text().splitlines()
    return [line for line in tex if line.startswith(("Claude ", "GPT-5.6 ", "Kimi "))]


def test_table21():
    cursor_cli.table_cursor()
    assert table_rows("table21_cursor_cli") == CELLS


def test_table22():
    cursor_cli.table_cursor_tests()
    assert table_rows("table22_cursor_cli_tests") == TESTS


def test_comparison_counts():
    # App. B.1.13: "None of its 39 success-rate gaps is statistically detectable, whereas 20 of its 39 cost gaps are (12
    # after Holm correction), with Cursor CLI being the cheaper harness in 13 of those 20"; Section 4: "Cursor CLI
    # shows the same pattern, with no statistically detectable success-rate gap and 20 cost gaps across 39 comparisons"
    df = cursor_cli.comparisons()
    assert len(df) == 39
    assert df.detectable.sum() == 0
    assert df.cost_detectable.sum() == 20 and df.cost_holm.sum() == 12
    assert (df.cost_detectable & (df.ratio < 1)).sum() == 13


def test_largest_gaps_and_ratio_range():
    df = cursor_cli.comparisons()
    # App. B.1.13: "Cursor CLI's largest success-rate gaps are +9.5% (Fable 5 on TB4, vs. Claude Code) and -14.3% (Kimi
    # K3 on TB4, vs. Claude Code), neither of which is statistically detectable."
    top, low = df.loc[df.gap.idxmax()], df.loc[df.gap.idxmin()]
    assert (top.benchmark, top.model, top.h2, round(top.gap, 1)) == ("tb4", "fable", "cc", 9.5)
    assert (low.benchmark, low.model, low.h2, round(low.gap, 1)) == ("tb4", "kimi", "cc", -14.3)
    assert not (top.detectable or low.detectable)
    # "Across all 39 cost comparisons, Cursor CLI's cost per run ranges from 0.31x to 2.48x that of the other harness"
    assert (round(df.ratio.min(), 2), round(df.ratio.max(), 2)) == (0.31, 2.48)
    # "across 11 comparisons, Claude Code with Claude models and Codex with GPT-5.6 models never lead Cursor CLI by a
    # statistically detectable gap"
    provider = df[df.h2 == df.model.map(data.PROVIDER)]
    assert len(provider) == 11 and not (provider.detectable & (provider.gap < 0)).any()


def test_models_and_tasks():
    # Section 3: "using five of the models on TB4 and TB-Science and three on TB2"; App. B.1.13: "across five models on
    # TB4 and TB-Science (Fable 5, Opus 5.5, Sol, Luna, and Kimi K3; one run per task across the 63 TB4 and 70
    # TB-Science tasks) and three models on TB2 (Opus 5.5, Sol, and Luna; three runs per task across the 30 TB2 tasks)"
    cells = cursor_cli.cells()
    assert [sum(b == bench for b, _ in cells) for bench in ("tb2", "tb4", "science")] == [3, 5, 5]
    expected = {"tb2": (30, {3}), "tb4": (63, {1}), "science": (70, {1})}  # tasks, scored runs per task
    for bench, model in cells:
        per_task = cursor_cli.arm(bench, model, "cursor").groupby("task").size()
        assert (len(per_task), set(per_task)) == expected[bench], (bench, model)


def test_three_run_check():
    # App. B.1.13: "scored across all three runs as a check, it succeeds in 57.1% of runs at $17.95 per run, compared
    # with 61.4% and $18.34 with one run per task (Table 21). This check changes no conclusion: as with one run per
    # task, no success-rate gap compared with the three primary harnesses is statistically detectable, Cursor CLI costs
    # less than each of them by a statistically detectable margin (0.68--0.79x their cost per run), and it stays on the
    # Pareto frontier."
    c = cursor_cli.check_three_runs()
    assert c["runs"] == 210 and (round(c["success"], 1), round(c["cost"], 2)) == (57.1, 17.95)
    one = cursor_cli.all_cells()[("science", "opus55", "cursor")]
    assert (round(one["success"], 1), round(one["cost"], 2)) == (61.4, 18.34)
    comps = c["comparisons"].values()
    assert not any(x["gap_detectable"] for x in comps)
    assert all(x["ratio_detectable"] and x["ratio"] < 1 for x in comps)
    assert (round(min(x["ratio"] for x in comps), 2), round(max(x["ratio"] for x in comps), 2)) == (0.68, 0.79)
    assert c["on_frontier"]


def test_figure11():
    # Figure 11's caption: "With Opus 5.5, Cursor CLI joins the Pareto frontier on TB4 and TB-Science, replacing Claude
    # Code and Pi with Opus 5.5, respectively. Cursor CLI is not evaluated on SWE-bench Lite, so panel (a) matches
    # Figure 2."
    f = cursor_cli.figure_cursor_pareto()
    for bench, replaced in (("tb4", "cc"), ("science", "pi")):
        added = f[bench]["with_cursor"] - f[bench]["without"]
        dropped = f[bench]["without"] - f[bench]["with_cursor"]
        assert added == {("opus55", "cursor")} and dropped == {("opus55", replaced)}, bench
    assert f["tb2"]["with_cursor"] == f["tb2"]["without"]
    assert f["swe"]["with_cursor"] == f["swe"]["without"]


@archives
def test_table23():
    df = cursor_cli.table_cursor_subagents().set_index(["benchmark", "model"])
    for key, (runs, starts, per_run, most, _share, others) in SUBAGENTS.items():
        r = df.loc[key]
        assert (r.runs, r.runs_with_subagents, style.num(r.per_run, 2), r.most, r.others) == \
            (runs, starts, per_run, most, others), key


@archives
@pytest.mark.xfail(reason=SHARE, strict=True)
def test_table23_subagent_share_of_cost():
    # Table 23's "Subagent share of cost (%)" column, and App. B.1.13: subagents "account for 32--57% of total cost"
    cursor_cli.table_cursor_subagents()
    shares = [line.split(" & ")[5] for line in table_rows("table23_cursor_cli_subagents")]
    assert shares == [v[4] for v in SUBAGENTS.values()]


@archives
def test_subagent_text():
    n = cursor_cli.numbers()
    # App. B.1.13: "With Sol and Luna, 63--88% of TB4 and TB-Science runs with a main-agent log start subagents ...,
    # whereas on TB2 at most 4 of 90 runs start any."
    lo, hi = n["gpt_runs_starting_subagents_pct"]
    assert (round(lo), round(hi)) == (63, 88)
    assert n["tb2_most_runs_with_subagents"] == 4
    # "one Kimi K3 run on TB-Science starts 123 across four models"
    assert n["most_subagents"] == dict(benchmark="science", model="kimi", subagents=123, models=4)


@archives
def test_builds_and_context():
    n = cursor_cli.numbers()
    # App. B.1.13: "We use Cursor CLI builds 2026.10.01-e373342, 2026.10.22-27dcf5f, 2026.11.05-86047df,
    # 2026.11.10-731fb78, and 2026.11.11-043ef28, with the last two builds used only for Opus 5.5's TB-Science check
    # runs below."
    assert n["builds"] == ["2026.10.01-e373342", "2026.10.22-27dcf5f", "2026.11.05-86047df", "2026.11.10-731fb78",
                           "2026.11.11-043ef28"]
    assert n["check_only_builds"] == ["2026.11.10-731fb78", "2026.11.11-043ef28"]
    # App. A: "Four Cursor CLI pairs span two CLI builds: Fable 5 (13 and 50 runs), Sol (57 and 6), and Kimi K3 (59 and
    # 4) on TB4, and Fable 5 (64 and 6) on TB-Science"
    assert n["two_build_pairs"] == {("tb4", "fable"): [13, 50], ("tb4", "sol"): [6, 57], ("tb4", "kimi"): [4, 59],
                                    ("science", "fable"): [6, 64]}
    # App. B.1.13: "Cursor's service sets the context window to 272K tokens for GPT-5.6 and 300K tokens for Claude
    # models (its served label reads 1M in five TB-Science runs with Fable 5), and does not disclose the window for Kimi
    # K3."
    windows = {}
    for (model, bench, window), runs in n["context_windows"].items():
        windows.setdefault(model, {}).setdefault(window, {})[bench] = runs
    assert set(windows["sol"]) == set(windows["luna"]) == {"272K"} and set(windows["opus55"]) == {"300K"}
    assert set(windows["fable"]) == {"300K", "1M"} and windows["fable"]["1M"] == {"science": 5}
    assert set(windows["kimi"]) == {None}
