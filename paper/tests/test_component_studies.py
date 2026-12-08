"""Section 8 (RQ5) with its full results in Appendix B.3 and its setup in Appendix D: the paper's printed values.

Each test names the figure, table or section it checks, by the numbers of the paper's arXiv:2612.05657v1. Values
are compared at the precision the paper prints them (rounded half up). Intervals are 95% unless named otherwise; cost
changes are in percent unless the paper prints a ratio. Table rows are copied from the paper's LaTeX.
"""

import pytest

from harnesstax_paper import component_studies as C, data, items, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")


def r(x, digits=1):
    """A value as printed: rounded half up to `digits` decimals."""
    return float(C.fmt(x, digits))


def rs(values, digits=1):
    return [r(v, digits) for v in values]


def pct(change):
    """A cost change and its interval in whole percent, as the paper prints them."""
    return r(change.cost_pct, 0), rs([100 * (v - 1) for v in change.cost_ci], 0)


def output(build) -> str:
    """The text of the table that `build` writes (its file in out/, named in items.py)."""
    build()
    return (style.OUT / items.built_by(build).outputs[0]).read_text()


def rows(build):
    """The data rows of a table that `build` writes (no rules, block titles or header)."""
    return [line for line in output(build).splitlines() if line.endswith("\\\\") and "\\multicolumn" not in line
            and not line.startswith(("\\textbf", "Comparison", "Variant", "Task"))]


# ----------------------------------------------------------------------------------------------- Table 31, subagents


@pytest.mark.parametrize("key, control, variant, ratio, ratio_ci, success, success_ci, similar", [
    ("tb2-high", 0.93, 2.84, 3.0, [2.5, 4.0], -3.3, [-13.3, 5.0], False),
    ("swe-max", 1.12, 26.93, 24.1, [21.1, 28.2], -4.4, [-11.1, 0.0], True),
    ("tb2-max", 1.60, 15.90, 10.0, [7.5, 13.8], -15.6, [-33.3, 0.0], False),
    ("science-max", 8.67, 123.26, 14.2, [9.2, 22.5], 4.4, [-15.6, 26.7], False),
])
def test_summary_subagents(key, control, variant, ratio, ratio_ci, success, success_ci, similar):  # Table 31
    c = C.subagent_changes()[key]
    assert (r(c.control["cost"], 2), r(c.variant["cost"], 2)) == (control, variant)
    assert (r(c.cost), rs(c.cost_ci)) == (ratio, ratio_ci)
    assert (r(c.success), rs(c.success_ci)) == (success, success_ci)
    assert c.similar == similar or key == "science-max"  # equivalence is evaluated only against an own control
    assert c.success_p >= 0.05  # App. B.3: "No single change to Codex has a statistically detectable effect"


def test_summary_science_footnote():  # Table 31 footnote b; Section 8.1; App. B.3.4
    c = C.subagent_changes()["science-max"]
    assert (r(c.control["success"]), r(c.variant["success"])) == (26.7, 31.1)  # "rises from 26.7% to 31.1%"
    flagged = C.flagged_science_passes()
    assert (flagged["flagged"], flagged["passes"], r(flagged["rate"]), r(flagged["change"])) == (3, 11, 24.4, -2.2)
    tasks = C.science_subagent_tasks()
    assert ((tasks.subagents > tasks.codex).sum(), (tasks.subagents < tasks.codex).sum(),
            (tasks.subagents == tasks.codex).sum()) == (5, 5, 5)  # "Five tasks improve, five worsen, and five tie"
    assert r(c.success_p, 2) == 0.85
    assert (int(tasks.codex.sum()), int(tasks.subagents.sum())) == (12, 14)  # "compared with Codex's 12"
    assert 45 - int(tasks.subagents.sum()) == 31  # "Of the 31 failing runs with subagents enabled"


# ----------------------------------------------------------------------------------------------- Table 31, tool sets


def test_summary_tool_set_range():  # Table 31: "-63 to +67%", "-8.9 to +2.2"
    ts = C.tool_set_changes()
    assert len(ts) == 12
    assert (r(min(c.cost_pct for c in ts.values()), 0), r(max(c.cost_pct for c in ts.values()), 0)) == (-63, 67)
    assert (r(min(c.success for c in ts.values())), r(max(c.success for c in ts.values()))) == (-8.9, 2.2)


@pytest.mark.parametrize("tool_set, bench, model, cost, cost_ci, success, success_ci", [
    ("pi4", "tb2", "luna", -24, [-48, -8], 3.7, [-9.6, 20.7]),
    ("pi4", "tb2", "sol", -24, [-45, 9], 0.6, [-13.3, 18.1]),
    ("native4", "tb2", "luna", -8, [-17, 5], -5.2, [-13.3, 3.0]),
    ("native4", "tb2", "sol", -19, [-31, -9], -7.9, [-15.2, -1.6]),
    ("pi4", "tb4", "luna", -9, [-42, 23], -3.8, [-11.1, 4.1]),
    ("pi4", "tb4", "sol", -61, [-83, -16], -7.9, [-23.8, 8.9]),
    ("native4", "tb4", "luna", -38, [-60, 2], -6.0, [-12.1, 0.0]),
    ("native4", "tb4", "sol", -58, [-83, -6], -5.7, [-19.4, 7.0]),
])
def test_summary_tool_set_points(tool_set, bench, model, cost, cost_ci, success, success_ci):
    # Table 31 (one Codex point per benchmark and model): the keys of Figure 7 (c, d) and Figure 16 (c, d)
    c = (C.combined_tool_sets()[tool_set] if (bench, model) == ("tb2", "sol")
         else C.pooled_point_changes()[(tool_set, bench, model)])
    assert pct(c) == (cost, cost_ci)
    assert (r(c.success), rs(c.success_ci)) == (success, success_ci)


def test_summary_tool_set_footnote_d():  # Table 31 footnote d; App. B.3.5
    c = C.combined_tool_sets()
    assert (c["pi4"].variant["runs"], c["pi4"].control["runs"]) == (7 * 15, 13 * 15)
    assert r(c["native4"].success_p, 3) == 0.063


# ------------------------------------------------------------------------------- Table 31, descriptions and outputs


@pytest.mark.parametrize("model, cost, cost_ci, success, success_ci", [
    ("sol", 2, [-5, 12], 5.0, [-1.7, 11.7]),
    ("luna", 2, [-8, 11], 5.0, [-3.3, 15.0]),
])
def test_summary_concise(model, cost, cost_ci, success, success_ci):  # Table 31; Section 8.2; App. D.3
    c = C.concise_changes()[model]
    assert pct(c) == (cost, cost_ci)  # Section 8.2: "+2% with Sol (95% interval -5% to +12%) and +2% with Luna"
    assert (r(c.success), rs(c.success_ci)) == (success, success_ci)
    assert c.cost_p >= 0.05 and c.success_p >= 0.05 and not c.similar  # "no statistically detectable effect"


@pytest.mark.parametrize("variant, model, cost, cost_ci, success, success_ci, similar", [
    ("lowfat", "luna", -13, [-24, 0], 2.2, [-3.3, 8.9], True),
    ("lowfat", "sol", -5, [-18, 5], -2.2, [-10.0, 4.4], True),
    ("preview", "luna", -24, [-35, -7], -3.3, [-10.0, 1.1], True),
    ("preview", "sol", -3, [-14, 10], -1.1, [-7.8, 4.4], True),
    ("cap", "luna", -26, [-36, -12], -1.1, [-7.8, 5.6], True),
    ("cap", "sol", -14, [-21, -6], -5.6, [-14.4, 2.2], False),
])
def test_summary_tool_outputs(variant, model, cost, cost_ci, success, success_ci, similar):
    # Table 31 and the keys of Figure 7 (e, f)
    c = C.tool_output_changes()[(variant, model)]
    assert pct(c) == (cost, cost_ci)
    assert (r(c.success), rs(c.success_ci)) == (success, success_ci)
    assert c.similar == similar
    assert c.success_p >= 0.05  # "No variant changes either model's success rate by a statistically detectable amount"


def test_summary_tool_output_footnote_f():
    # Table 31 footnote f; App. B.3.6: "adjusted p<0.001 and p=0.006"
    o = C.tool_output_changes()
    assert o[("cap", "luna")].cost_holm < 0.001
    assert r(o[("cap", "sol")].cost_holm, 3) == 0.006
    assert rs(o[("cap", "luna")].success_ci90) == [-6.7, 4.4]  # App. B.3.6: similar with Luna
    assert rs(o[("cap", "sol")].success_ci90) == [-13.3, 1.1]  # inconclusive with Sol


# Table 31's body as the paper prints it. The two subagent rows at max effort print an interval end of exactly zero as
# "0", where the rest of the paper (and the same table's TB4 Native4 Luna row) prints "0.0"; the rebuilt table prints
# "0.0" throughout, and this copy follows it in those two cells.
TABLE31 = r"""
\begin{tabular}{@{}llll@{}}
\toprule
Comparison & Model & Cost per run or change in cost & Success-rate change (\%) \\
\midrule
\multicolumn{4}{@{}l}{\emph{Subagent delegation: subagents enabled vs.\ default instructions, 15 tasks; 4 runs at high effort, 3 runs at max effort}} \\
TB2, high effort & Sol & \$0.93$\rightarrow$\$2.84 per run; ratio 3.0$\times$ $[2.5, 4.0]$ & $-3.3$ $[-13.3, +5.0]$ \\
SWE-bench Lite, max effort & Sol & \$1.12$\rightarrow$\$26.93 per run; ratio 24.1$\times$ $[21.1, 28.2]$\textsuperscript{a} & $-4.4$ $[-11.1, 0.0]$ $\equiv$ \\
TB2, max effort & Sol & \$1.60$\rightarrow$\$15.90 per run; ratio 10.0$\times$ $[7.5, 13.8]$\textsuperscript{a} & $-15.6$ $[-33.3, 0.0]$ \\
TB-Science, max effort\textsuperscript{b} & Sol & \$8.67$\rightarrow$\$123.26 per run; ratio 14.2$\times$ $[9.2, 22.5]$ & $+4.4$ $[-15.6, +26.7]$ \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Tool set: Pi4 and Native4 vs.\ their own unmodified Codex runs, 15 tasks $\times$ 3 runs, 12 comparisons\textsuperscript{c}}} \\
SWE-bench Lite, TB2, TB4 & Luna, Sol & $-63$ to $+67$\% & $-8.9$ to $+2.2$ \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Tool set vs.\ one Codex point per benchmark and model (Figures~\ref{fig:sec5-pareto}c--d and~\ref{fig:sec5-pareto-more}c--d)\textsuperscript{c}}} \\
TB2, Pi4 & Luna & $-24$\% $[-48, -8]$ & $+3.7$ $[-9.6, +20.7]$ \\
 & Sol & $-24$\% $[-45, +9]$\textsuperscript{d} & $+0.6$ $[-13.3, +18.1]$ \\
TB2, Native4 & Luna & $-8$\% $[-17, +5]$ & $-5.2$ $[-13.3, +3.0]$ \\
 & Sol & $-19$\% $[-31, -9]$\textsuperscript{d} & $-7.9$ $[-15.2, -1.6]$\textsuperscript{d} \\
TB4, Pi4 & Luna & $-9$\% $[-42, +23]$ & $-3.8$ $[-11.1, +4.1]$ \\
 & Sol & $-61$\% $[-83, -16]$ & $-7.9$ $[-23.8, +8.9]$ \\
TB4, Native4 & Luna & $-38$\% $[-60, +2]$ & $-6.0$ $[-12.1, 0.0]$ \\
 & Sol & $-58$\% $[-83, -6]$ & $-5.7$ $[-19.4, +7.0]$ \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Tool descriptions: concise vs.\ unmodified Codex, 15 tasks $\times$ 4 runs\textsuperscript{e}}} \\
TB2 & Sol & $+2$\% $[-5, +12]$ & $+5.0$ $[-1.7, +11.7]$ \\
 & Luna & $+2$\% $[-8, +11]$ & $+5.0$ $[-3.3, +15.0]$ \\
\addlinespace
\multicolumn{4}{@{}l}{\emph{Tool-output variants vs.\ unmodified Codex paired with the cap, TB2}} \\
Lowfat & Luna & $-13$\% $[-24, 0]$ & $+2.2$ $[-3.3, +8.9]$ $\equiv$ \\
 & Sol & $-5$\% $[-18, +5]$ & $-2.2$ $[-10.0, +4.4]$ $\equiv$ \\
Preview & Luna & $-24$\% $[-35, -7]$ & $-3.3$ $[-10.0, +1.1]$ $\equiv$ \\
 & Sol & $-3$\% $[-14, +10]$ & $-1.1$ $[-7.8, +4.4]$ $\equiv$ \\
Tool-output cap & Luna & $-26$\% $[-36, -12]$\textsuperscript{f} & $-1.1$ $[-7.8, +5.6]$ $\equiv$ \\
 & Sol & $-14$\% $[-21, -6]$\textsuperscript{f} & $-5.6$ $[-14.4, +2.2]$ \\
\bottomrule
\end{tabular}
\par\vspace{2pt}
\begin{minipage}{0.95\textwidth}\footnotesize
\textsuperscript{a}The ratio of the two configurations' mean recorded cost per run (Appendix~\ref{app:subagent-protocol}).
\textsuperscript{b}Compared with unmodified Codex runs of the same 15 tasks. Runs with subagents enabled had native web search disabled. Counted as failures, the three passes that fetched benchmark files give 24.4\% ($-2.2$; Appendix~\ref{app:science-subagent-traces}). Five tasks improve, five worsen, and five tie (sign-flip $p=0.85$).
\textsuperscript{c}2 variants $\times$ 3 benchmarks $\times$ 2 models; Appendix~\ref{app:tool-interface-results} gives each test. Rows compared with one Codex point pool unmodified Codex runs of the same tasks across studies (Appendix~\ref{app:component-implementations}).
\textsuperscript{d}Over seven runs per task for each variant and 13 for Codex (Appendix~\ref{app:tool-interface-protocol}). \texttt{Native4}'s lower success rate is not statistically detectable (sign-flip $p=0.063$).
\textsuperscript{e}With Sol, compared with the unmodified Codex runs of the subagent row at high effort. With Luna, compared with its own unmodified Codex runs (Appendix~\ref{app:schema-results}).
\textsuperscript{f}Both survive Holm correction across the four same-setup comparisons.
\end{minipage}
"""


def test_summary_table():  # Table 31, every line of its body
    assert output(C.table_summary).splitlines() == TABLE31.strip("\n").splitlines()


# ---------------------------------------------------------------------------------------- Section 8, main text


def test_no_codex_success_change_is_detectable():  # Section 8: "None of the 24 Codex comparisons ..."
    own = (list(C.subagent_changes().values()) + list(C.tool_set_changes().values()) +
           list(C.concise_changes().values()) +
           [c for k, c in C.tool_output_changes().items() if k[0] != "preview-vs-lowfat"])
    assert len(own) == 24 and all(c.success_p >= 0.05 for c in own)


def test_subagent_text():  # Section 8.1 and App. B.3.3
    f = C.subagent_facts()
    high = f["tb2-high"]
    assert r(high["subagents_per_run"]) == 2.9 and high["runs_with_subagents"] == high["runs"] == 60
    assert r(100 * high["subagent_cost_share"], 0) == 58  # "which account for 58% of the cost"
    assert high["tasks_costlier"] == 15 and r(high["cost_holm"], 4) == 0.0002  # "on all 15 tasks (p=0.0002 after Holm)"
    assert r(high["success_p"], 2) == 0.75
    assert (r(high["variant_min"]), r(high["control_min"])) == (5.4, 4.4)  # "5.4 minutes vs. Codex's 4.4"
    assert r(100 * (high["wall_ratio"] - 1), 0) == 24 and high["wall_p"] < 0.05  # "24% longer", detectable
    assert r(f["swe-max"]["subagents_per_run"]) == 19.9 and r(f["tb2-max"]["subagents_per_run"]) == 20.8
    assert r(f["science-max"]["subagents_per_run"]) == 60.8
    assert f["swe-max"]["tasks_differ"] == 2  # "two of 15 tasks differ"
    assert f["tb2-max"]["tasks_differ"] == 6 and r(f["tb2-max"]["success_p"], 2) == 0.16
    assert [r(f[k]["wall_ratio"], 2) for k in ("tb2-high", "swe-max", "tb2-max")] == [1.24, 1.54, 1.28]
    sub = C.subagent_changes()
    assert (r(sub["tb2-max"].cost, 0), r(sub["swe-max"].cost, 0)) == (10, 24)  # "10--24x the cost"
    assert (r(sub["tb2-high"].control["success"]), r(sub["tb2-high"].variant["success"])) == (63.3, 60.0)


def test_unmodified_codex_rarely_delegates():  # App. D.1, "Default delegation policy"
    # "across 1,937 runs of unmodified Codex spanning eight models, only four start subagents (two with Claude Sonnet 4.6
    # on TB2, and one each with Claude Fable 5 and Claude Sonnet 4.6 on TB4), and Sol and Luna start none in 243 runs
    # each"
    u = C.subagent_facts()["unmodified_codex"]
    assert (u["runs"], u["with_subagents"]) == (1937, 4)
    assert u["delegating"] == [("tb2", "sonnet"), ("tb2", "sonnet"), ("tb4", "fable"), ("tb4", "sonnet")]
    assert u["runs_per_gpt_model"] == {"luna": 243, "sol": 243} and u["gpt_with_subagents"] == 0
    settings = C.episodes()
    settings = settings[settings["study"] == "control-subagent-settings"]
    assert len(settings) == 1080 and settings["subagents"].sum() == 0  # "Neither configuration starts a subagent"


def test_material_counted_as_failed():  # App. B.1.2 and Section 8.1: the pass that fetched benchmark material
    # "Counting it as failed shifts the TB2 success-rate change from -15.6% to -17.8% (exact p from 0.16 to 0.063) and
    # the pooled change with subagents enabled from -7.3% [-14.6, -1.3] to -8.0% [-14.7, -2.3]. That pooled drop becomes
    # statistically detectable before correction (p=0.016) but does not survive Holm correction across the seven
    # variants (p=0.11, Table 32), and the change pooled across all seven variants remains within +-5%."
    m = C.subagent_material_check()
    assert m["flagged"] == ["sam-cell-seg"]
    assert (r(m["tb2-max"].success), r(m["tb2-max"].success_p, 3)) == (-17.8, 0.063)
    pooled = m["pooled"]
    assert (r(pooled["change"]), rs(pooled["ci"])) == (-8.0, [-14.7, -2.3])
    assert (r(pooled["p"], 3), r(pooled["p_holm"], 2)) == (0.016, 0.11)
    assert max(abs(v) for v in m["all"]["ci90"]) < 5


def test_tool_set_text():  # Section 8.2 and App. B.3.5
    f = C.tool_set_facts()
    assert f["cheaper"] == 10  # "cost less than Codex in 10 of 12 comparisons"
    assert len(f["cost_detectable"]) == 4  # "Four of the twelve cost changes are statistically detectable"
    assert sorted(f["cost_after_holm"]) == [("native4", "tb2", "sol"), ("pi4", "tb4", "sol")]
    assert f["success_detectable"] == []
    assert f["similar"] == 3  # "three comparisons have similar success rates and nine are inconclusive"
    key, widest = f["widest"]
    assert key == ("pi4", "tb4", "sol") and rs(widest.success_ci) == [-28.9, 11.1]
    ts = C.tool_set_changes()
    assert pct(ts[("pi4", "tb4", "sol")]) == (-63, [-84, -19])
    assert pct(ts[("native4", "tb2", "sol")]) == (-19, [-31, -9])
    assert r(ts[("native4", "tb4", "sol")].cost_pct, 0) == -37 and ts[("native4", "tb4", "sol")].cost_p >= 0.05
    assert (r(ts[("pi4", "swe", "luna")].cost_pct, 0), r(ts[("pi4", "tb4", "luna")].cost_pct, 0)) == (3, 67)
    assert r(100 * f["without_takens"]["pi4"], 0) == 23 and r(100 * f["without_takens"]["native4"], 0) == 2
    takens = f["takens"]  # "average $47 and $20 per run ... (passing 3 of 6 runs) ... fail every run at $1.2--2.1"
    assert sorted(r(v, 0) for v in takens["codex_cost"].values()) == [20, 47]
    assert (takens["codex_passes"], takens["codex_runs"], takens["variant_passes"]) == (3, 6, 0)
    assert rs(takens["variant_cost"]) == [1.2, 2.1]


def test_concise_first_call():
    # Section 8.2 and App. D.3: 492 tokens, 5% of Sol's first call, 6% of Luna's (7,775 tokens on average)
    t = C.first_call_tokens()
    by_task = t.groupby(["model", "task", "harness"])["first_call"].agg(["min", "max"])
    assert (by_task["min"] == by_task["max"]).all()
    gap = by_task["min"].unstack("harness")
    assert ((gap["codex"] - gap["codex-concise_v2"]) == 492).all()
    codex = t[t["harness"] == "codex"].groupby("model")["first_call"].mean()
    assert r(codex["luna"], 0) == 7775
    assert (r(100 * 492 / codex["sol"], 0), r(100 * 492 / codex["luna"], 0)) == (5, 6)


def test_tool_output_text():  # Section 8.3 and App. D.5
    a = C.tool_output_activation()
    assert (a["luna"]["cap"][0] + a["sol"]["cap"][0], a["luna"]["cap"][1] + a["sol"]["cap"][1]) == (576, 107)
    assert (a["luna"]["cap"][1:], a["sol"]["cap"][1:]) == ((59, 90), (48, 90))
    assert a["luna"]["preview"][0] + a["sol"]["preview"][0] == 18  # "shortens 18 outputs in 15 of the 179 runs"
    assert (a["luna"]["preview"][1:], a["sol"]["preview"][1:]) == ((10, 89), (5, 90))
    assert (a["luna"]["lowfat"][1:], a["sol"]["lowfat"][1:]) == ((1, 89), (2, 89))
    checks = {}
    for m in C.MODELS:
        for k, v in a[m]["lowfat_checks"].items():
            checks[k] = checks.get(k, 0) + v
    assert sum(checks.values()) == 3451 and a["luna"]["lowfat"][0] + a["sol"]["lowfat"][0] == 3  # "3 of 3,451"
    assert checks[("unsupported", "compound_or_dynamic_command")] == 2092
    assert checks[("unsupported", "incomplete_command_output")] == 886
    assert checks[("unsupported", "not_successful")] == 313
    o = C.tool_output_changes()
    assert all(abs(o[(v, "sol")].cost_pct) < 6 for v in ("lowfat", "preview"))  # "not by more than 6% with Sol"
    gap = o[("preview-vs-lowfat", "luna")]
    assert gap.cost_p >= 0.05  # "Its cost difference from Lowfat ... is not statistically detectable"


@pytest.mark.parametrize("model, success, success_ci, cost, cost_ci", [
    ("luna", -5.6, [-13.3, 1.1], -12.8, [-28.4, 3.2]),
    ("sol", 1.1, [-2.2, 5.6], 2.5, [-10.0, 15.8]),
])
def test_preview_against_lowfat(model, success, success_ci, cost, cost_ci):  # App. B.3.6
    c = C.tool_output_changes()[("preview-vs-lowfat", model)]
    assert (r(c.success), rs(c.success_ci)) == (success, success_ci)
    assert (r(c.cost_pct), rs([100 * (v - 1) for v in c.cost_ci])) == (cost, cost_ci)
    assert c.success_holm >= 0.05 and c.cost_holm >= 0.05


def test_cap_cost_split():  # App. B.3.6 and App. D.6
    o = C.tool_output_changes()
    assert (r(o[("cap", "luna")].cost_pct), r(o[("cap", "sol")].cost_pct)) == (-25.8, -14.3)
    calls = C.tool_output_facts()["cap_calls_change"]
    assert (r(100 * calls["luna"], 0), r(100 * calls["sol"], 0)) == (-5, 4)  # "changes little (-5% and +4%)"


@pytest.mark.xfail(strict=True, raises=NotImplementedError,
                   reason="the release has no split of the controlled studies' input tokens into tool outputs and other "
                          "input, so the five-part split of the cap's saving is not rebuilt")
def test_cap_cost_split_by_part():
    # App. B.3.6: "-21.5% [-27.8, -12.0] of the -25.8% total change with Luna and -12.7% [-19.4, -3.3] of -14.3% with
    # Sol ... The cap reduces tool-output tokens per call by 44% with Luna and 30% with Sol"
    raise NotImplementedError


def test_access_gap():
    # App. D.5: Codex costs 22.5% less through the API gateway than with the subscription login (Sol)
    a = C.tool_output_facts()["access"]
    assert r(a["sol"].cost_pct) == -22.5
    assert r(100 * (a["luna"].cost_ci[0] - 1), 0) == -27


@pytest.mark.xfail(reason="the paper's Luna interval ends at +29%; the release's runs with the tool-output study's "
                          "stream give +29.8%, and the paper's analysis of this comparison is not documented",
                   strict=True)
def test_access_gap_luna_upper():  # App. D.5: "with Luna, 95% interval -27% to +29%"
    assert r(100 * (C.tool_output_facts()["access"]["luna"].cost_ci[1] - 1), 0) == 29


# ---------------------------------------------------------------------------------------------------------- Table 32


def test_pooled_success_table():  # Table 32
    assert rows(C.table_pooled_success) == [
        r"Subagents enabled & SWE-bench Lite (max); TB2 (max, high); Sol & 300 & $-7.3$ $[-14.6, -1.3]$ & "
        r"$[-15.5, +0.8]$ \\",
        r"Pi4 tool set & 3 benchmarks $\times$ 2 models; TB2, Sol twice & 660 & $-1.2$ $[-8.3, +7.2]$ & "
        r"$[-10.7, +8.3]$ \\",
        r"Native4 tool set & 3 benchmarks $\times$ 2 models; TB2, Sol twice & 660 & $-3.3$ $[-7.8, +1.0]$ & "
        r"$[-8.7, +2.0]$ \\",
        r"Concise tool descriptions & TB2 $\times$ 2 models & 240 & $+5.0$ $[-0.9, +11.5]$ & $[-2.5, +12.5]$ \\",
        r"Tool-output cap & TB2 $\times$ 2 models, paired control & 360 & $-3.3$ $[-9.4, +2.8]$ & $[-10.7, +4.1]$ \\",
        r"Preview & TB2 $\times$ 2 models, vs.\ subscription login & 360 & $-1.7$ $[-5.0, +1.7]$ & $[-5.6, +2.3]$ \\",
        r"Lowfat & TB2 $\times$ 2 models, vs.\ subscription login & 360 & $+0.6$ $[-2.8, +4.4]$ & $[-3.9, +5.0]$ \\",
        r"All seven, pooled & 25 comparisons & 2,940 & $-1.9$ $[-5.0, +1.0]$ & 90\%: $[-4.4, +0.6]$ \\",
        r"Without subagents enabled & 22 comparisons & 2,640 & $-1.3$ $[-4.2, +1.6]$ & 90\%: $[-3.7, +1.2]$ \\",
    ]


def test_pooled_success_text():  # Section 8, App. B.3.2 and Table 32's caption
    p = C.pooled_success()
    assert p["strata"] == 465  # "(465 strata)"
    # "across all seven variants on SWE-bench Lite, TB2, and TB4 (2,580 runs)"; "(2,580 distinct runs across all seven)"
    assert p["all"]["distinct_runs"] == 2580
    # "This rules out an average change larger than 5%, or 5.4% excluding Lowfat and preview"
    assert max(abs(v) for v in p["all"]["ci90"]) < 5
    assert r(p["without_preview_lowfat_margins"]["run"]) == 5.4
    logit = p["all"]["logit"]
    assert (r(logit["odds_ratio"], 2), rs(logit["ci"], 2), r(logit["p"], 2)) == (0.77, [0.54, 1.17], 0.22)
    assert (r(p["all"]["largest_joint90"]), r(p["without_subagents"]["largest_joint90"])) == (15.5, 12.4)
    for margins, (lo, hi) in ((p["all"]["margins"], (4.11, 4.81)), (p["cap_vs_login_margins"], (4.27, 4.91)),
                              (p["without_preview_lowfat_margins"], (5.02, 5.47))):
        assert (r(min(margins.values()), 2), r(max(margins.values()), 2)) == (lo, hi)
    sub = p["variants"]["subagents"]
    assert (sub["clusters_differ"], sub["clusters"], r(sub["p"], 3)) == (8, 30, 0.055)  # "rests on 8 of 30 tasks"
    assert all(v["p"] >= 0.05 and v["p_holm"] >= 0.05 for v in p["variants"].values())


# ---------------------------------------------------------------------------------------------------------- Table 33


def test_science_subagent_tasks():  # Table 33 (passing runs out of three; ties in any order)
    assert sorted(rows(C.table_science_subagent_tasks)) == sorted([
        r"tumor-immune-interface & 0 & 3 \\", r"small-area-equivalence & 1 & 3 \\",
        r"geometric-pharmacophore-alignment & 1 & 2 \\", r"rdkit-ic-constraints & 0 & 1 \\",
        r"tamp-skill-planning & 0 & 1 \\",
        r"dna-storage-codec & 3 & 1 \\", r"spatial-cell-annotation & 2 & 1 \\", r"mendota-ice-phenology & 2 & 1 \\",
        r"masked-spherical-remap & 1 & 0 \\", r"protein-active-learning & 1 & 0 \\",
        r"Five other tasks & 1 & 1 \\",
    ])
    tasks = C.science_subagent_tasks()
    ties = tasks[tasks.codex == tasks.subagents]
    assert sorted(ties.index) == ["baseline-free-localization", "highdim-mediation-debiasing",
                                  "hysteretic-aquifer-control", "nanoindentation-property-extraction",
                                  "xrd-multiphase-qpa"]


# ---------------------------------------------------------------------------------------------------------- Figure 17


@pytest.mark.parametrize("tool_set, bench, model, success, cost", [
    ("pi4", "swe", "luna", -6.7, 1.03), ("native4", "swe", "luna", 2.2, 0.89),
    ("pi4", "swe", "sol", 2.2, 0.92), ("native4", "swe", "sol", -2.2, 0.88),
    ("pi4", "tb2", "luna", 2.2, 0.73), ("native4", "tb2", "luna", -2.2, 0.89),
    ("pi4", "tb2", "sol", 0.6, 0.76), ("native4", "tb2", "sol", -7.9, 0.81),
    ("pi4", "tb4", "luna", 2.2, 1.67), ("native4", "tb4", "luna", -4.4, 0.71),
    ("pi4", "tb4", "sol", -8.9, 0.37), ("native4", "tb4", "sol", 0.0, 0.63),
])
def test_tool_interface_figure(tool_set, bench, model, success, cost):  # Figure 17's bars
    c = C.tool_set_changes()[(tool_set, bench, model)]
    assert (r(c.success), r(c.cost, 2)) == (success, cost)
    if (tool_set, bench, model) == ("pi4", "tb4", "luna"):
        assert r(c.cost_ci[1], 2) == 3.25  # the bar's label "to 3.25"


# ------------------------------------------------------------------------------- compaction: Table 34, Figures 18, 20


def test_compaction_table():  # Table 34
    assert rows(C.table_compaction_ablation) == [
        r"64.8K tokens & 45 & 19.1 & 42.2 & $-$24.4\,{\scriptsize[$-$40.0, $-$11.1]} & 20.17 & "
        r"1.47$\times$\,{\scriptsize[0.98, 2.19]} & 1.84 & 1.56$\times$\,{\scriptsize[1.14, 2.24]} \\",
        r"100.8K tokens & 45 & 12.4 & 53.3 & $-$13.3\,{\scriptsize[$-$24.4, $-$4.4]} & 23.38 & "
        r"1.70$\times$\,{\scriptsize[1.20, 2.19]} & 1.96 & 1.66$\times$\,{\scriptsize[1.11, 2.23]} \\",
        r"167K tokens (default) & 30 & 3.6 & 66.7 & & 13.76 & & 1.18 & \\",
        r"Never (1M-token window) & 45 & 0 & 64.4 & $-$2.2\,{\scriptsize[$-$8.9, $+$4.4]} & 12.89 & "
        r"0.94$\times$\,{\scriptsize[0.76, 1.20]} & 0.85 & 0.72$\times$\,{\scriptsize[0.59, 0.96]} \\",
    ]


def test_compaction_detectable():  # Table 34's caption, Figure 18 (bold values, *), Section 8.4 and App. B.3.7
    c = C.compaction_changes()
    detectable = {(k, o) for k, ch in c.items() for o in ("success", "cost", "wall") if getattr(ch, f"{o}_p") < 0.05}
    assert detectable == {("A64", "wall"), ("A100", "wall"), ("A64", "success"), ("A100", "cost")}
    assert [r(c[k].wall, 1) for k in ("A64", "A100")] == [1.6, 1.7]  # "about 1.6x as long" (1.56, 1.66)
    assert r(100 * (1 - c["Ainf"].wall), 0) == 28  # "28% shorter on average"
    assert (r(c["A64"].success_p, 3), r(c["A64"].success_holm, 3)) == (0.016, 0.047)
    assert (r(c["A100"].success_p, 3), c["A100"].tasks_differ) == (0.063, 5)
    assert (r(c["A100"].cost_p, 3), r(c["A100"].cost_holm, 3)) == (0.029, 0.088)
    assert c["A64"].tasks_costlier == c["A100"].tasks_costlier == 13  # "13 of the 15 tasks cost more"
    assert c["A64"].extra["tasks_better"] == c["A100"].extra["tasks_better"] == 0  # "no task's success rate rises"
    # Figure 18's values: -24.4*, -13.3, -2.2; 1.47x, 1.70x*, 0.94x; 1.56x*, 1.66x*, 0.72x
    assert [r(c[k].success) for k in ("A64", "A100", "Ainf")] == [-24.4, -13.3, -2.2]
    assert [r(c[k].cost, 2) for k in ("A64", "A100", "Ainf")] == [1.47, 1.70, 0.94]
    assert [r(c[k].wall, 2) for k in ("A64", "A100", "Ainf")] == [1.56, 1.66, 0.72]


def test_compaction_text():  # Section 8.4, App. B.3.7 and App. D.7
    f = C.compaction_facts()
    s = f["settings"]
    assert (r(f["output_ratio_A100"], 2), r(s.loc["A100", "usd_output"], 2), r(s.loc["stock", "usd_output"], 2)) == \
        (1.98, 14.37, 7.25)
    assert r(f["cache_write_ratio_A100"], 2) == 1.69 and r(f["cache_read_drop_A100"], 2) == 0.22
    assert (r(f["compaction_rate"]["A100"]), r(f["compaction_rate"]["A64"])) == (3.5, 5.3)
    assert (r(s.loc["A100", "main_calls"], 0), r(s.loc["stock", "main_calls"], 0)) == (177, 141)
    assert f["stopped_A64"] == 15  # "ends a third of the runs (15 of 45)"
    w = f["A64_without_stops"]
    assert (w["tasks"], r(w["success"], 0), r(w["stock_success"], 0)) == (13, 64, 77)
    assert r(s.loc["Ainf", "peak_context"] / 1000, 0) == 356
    assert r(f["cache_read_rise_Ainf"], 2) == 2.59
    assert r(f["output_ratio_Ainf"], 2) == 0.67 and r(f["cache_write_ratio_Ainf"], 2) == 0.73  # a third, a quarter less
    assert (f["tasks_compacted_end_to_end"], r(f["calls_where_default_compacts"]["Ainf"], 0),
            r(f["calls_where_default_compacts"]["stock"], 0)) == (10, 121, 201)
    assert r(f["other_tasks"]["Ainf"]["success"], 0) == r(f["other_tasks"]["stock"]["success"], 0) == 80
    assert len(C.compaction_runs()) == 165 and C.compaction_runs()["task"].nunique() == 15  # "All 165 runs"
    # App. D.7: "3 of the study's 17 runs in which the main agent's request is refused pass"
    refused = f["refusals"]
    assert (refused["main_agent"], refused["main_agent_passed"]) == (17, 3)
    assert f["price_check"] < 0.0015  # "within 0.15%"


def test_compaction_context_figure():  # Figure 20
    out = C.figure_compaction_context()
    assert {k: (v["calls"], v["compactions"], v["passed"], r(v["cost"], 2)) for k, v in out.items()} == {
        "A64": (227, 38, False, 64.17), "A100": (541, 30, False, 43.50), "stock": (274, 6, True, 18.64),
        "Ainf": (217, 0, True, 26.83)}
    assert r(out["Ainf"]["peak"] / 1000, -1) == 670  # "grows to about 670K tokens"


# ---------------------------------------------------------------------------------------------------------- Figure 19


TB4_FREQUENCY = {  # model: (runs that compact %, compactions per run) for Claude Code, Codex, Pi, as the bars print them
    "fable": [(0, 0.0), (29, 0.4), (0, 0.0)], "opus55": [(70, 2.8), (60, 1.6), (0, 0.0)],
    "opus48": [(79, 2.0), (62, 1.6), (0, 0.0)], "sonnet": [(47, 1.3), (33, 0.9), (3, "<.1")],
    "haiku": [(0, 0.0), (0, 0.0), (2, "<.1")], "sol": [(44, 1.0), (11, 0.3), (6, 0.1)],
    "luna": [(68, 1.3), (30, 0.8), (30, 0.5)], "kimi": [(57, 1.0), (37, 0.5), (0, 0.0)],
}
SCIENCE_FREQUENCY = {
    "fable": [(0, 0.0), (43, 0.9), (0, 0.0)], "opus55": [(99, 5.2), (83, 2.6), (0, 0.0)],
    "opus48": [(91, 2.4), (64, 2.6), (0, 0.0)], "sol": [(60, 1.4), (20, 0.6), (20, 0.3)],
    "luna": [(74, 1.9), (44, 1.6), (37, 0.5)], "kimi": [(85, 1.9), (70, 1.6), (1, "<.1")],
}


def _bar(f, bench, model, harness):
    share, per_run = f.loc[(bench, model, harness), ["share", "per_run"]]
    return r(share, 0), ("<.1" if 0 < per_run < 0.05 else r(per_run))


@pytest.mark.parametrize("bench, model, harness", [
    (b, m, h) for b, table in (("tb4", TB4_FREQUENCY), ("science", SCIENCE_FREQUENCY)) for m in table
    for h in data.MAIN_HARNESSES])
def test_compaction_frequency_figure(bench, model, harness):  # Figure 19's bar labels
    expected = (TB4_FREQUENCY if bench == "tb4" else SCIENCE_FREQUENCY)[model][data.MAIN_HARNESSES.index(harness)]
    assert _bar(C.compaction_frequency(), bench, model, harness) == expected


def test_compaction_frequency_text():  # Section 8.4 and App. B.3.7
    f = C.compaction_frequency()
    by_bench = f.groupby(level="benchmark")[["runs", "compacting"]].sum()
    # "Only 1 of 2,160 SWE-bench Lite runs and 2 of 2,160 TB2 runs compact, compared with 28% of TB4 runs";
    # "On TB4, 419 of 1,504 runs compact at least once"
    assert by_bench.loc["swe"].tolist() == [2160, 1] and by_bench.loc["tb2"].tolist() == [2160, 2]
    assert by_bench.loc["tb4"].tolist() == [1504, 419] and r(100 * 419 / 1504, 0) == 28
    e = data.end_to_end()

    def compacting(bench):
        return e[(e.benchmark == bench) & (e.compactions_main > 0)][["harness", "model"]].values.tolist()
    # "(Claude Code with Sol)", "(both Claude Code with Sonnet 4.6)"
    assert compacting("swe") == [["cc", "sol"]] and compacting("tb2") == [["cc", "sonnet"]] * 2
    opus = f.loc[("science", "opus55", "cc")]
    assert (opus["compacting"], opus["runs"], r(opus["per_run"])) == (69, 70, 5.2)  # "69 of 70 runs ... 5.2 times"
    # "Claude Code compacts ... with every model except Haiku 4.5 and Fable 5, which never compact"; "Codex compacts ...
    # with every model except Haiku 4.5"
    long = f.loc[["tb4", "science"]]
    never = lambda h: sorted(m for (_, m, harness), n in long["compacting"].items() if harness == h and n == 0)  # noqa
    assert never("cc") == ["fable", "fable", "haiku"] and never("codex") == ["haiku"]
    # "Pi compacts in 26 of its 504 TB4 runs, 23 of them with GPT-5.6"
    pi4 = f.xs("pi", level="harness").loc["tb4"]
    assert (pi4["runs"].sum(), pi4["compacting"].sum(), pi4.loc[["sol", "luna"], "compacting"].sum()) == (504, 26, 23)
    # "On TB-Science, Pi compacts in 40 of its 140 runs with GPT-5.6 and in 1 of its 70 runs with Kimi K3"
    pis = f.xs("pi", level="harness").loc["science"]
    gpt = pis.loc[["sol", "luna"]]
    assert (gpt["runs"].sum(), gpt["compacting"].sum()) == (140, 40)
    assert (pis.loc["kimi", "compacting"], pis.loc["kimi", "runs"]) == (1, 70)
    assert pis["compacting"].sum() == 41


# ------------------------------------------------------------------------------------------------------- Appendix D


def test_study_sizes():  # App. D's sections and Table 4's rows of the controlled studies
    runs = data.runs()
    sets = C.tool_set_runs()
    assert sets.groupby("tool_set").size().tolist() == [540, 540]  # "Each of the two tool-set studies contains 540"
    outputs = C.study("control-tool-outputs")
    assert outputs.groupby("harness").size().eq(180).all()  # "180 runs per configuration", every one scored and priced
    assert outputs["cost_usd"].notna().all()
    assert len(C.study("control-subagent-settings")) == 1080  # "A separate 1,080-run comparison"
    # App. D.1: each configuration runs 15 tasks three times at max effort (TB-Science too) and four times at high
    sub = C.study("control-subagents")
    assert C.arm(sub, "codex-subagents").groupby("benchmark").size().to_dict() == {"science": 45, "swe": 45, "tb2": 45}
    assert C.arm(sub, "codex").groupby("benchmark").size().to_dict() == {"science": 30, "swe": 45, "tb2": 45}
    assert C.study("control-shared-tb2").groupby("harness").size().eq(60).all()
    assert (runs.study.str.startswith("control-") & (runs.harness != "cc")).sum() == 3480 + 75


# ------------------------------------------------------------------------------------------------------- the figures


@pytest.mark.parametrize("build", [C.figure_pareto, C.figure_pareto_more, C.figure_tool_interface,
                                   C.figure_compaction_ablation, C.figure_compaction_frequency],
                         ids=lambda f: items.built_by(f).name)
def test_figures_written(build):  # Figures 7, 16, 17, 18 and 19 draw (their values are checked above)
    build()
    assert all((style.OUT / name).stat().st_size > 0 for name in items.built_by(build).outputs)
