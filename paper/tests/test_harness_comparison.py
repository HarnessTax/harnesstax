"""The harness comparison (Sections 3-5 and Appendix B.1): the paper's printed values, row by row.

Table rows are copied from the paper's LaTeX, so a row passes only when every value in it matches at the printed
precision. Block titles inside the tables are not checked. Comments quote the sentence that a number comes from.
"""

import math

import pytest

from harnesstax_paper import data, harness_comparison as E, items, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")
archives = pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                              reason="run archives not downloaded (python fetch.py --traces)")


def rows(build):
    """The data rows that a table builder writes (no rules, block titles or headers)."""
    build()
    text = (style.OUT / items.built_by(build).outputs[0]).read_text().splitlines()
    return [line for line in text if line.endswith("\\\\") and not line.startswith(("\\multicolumn", "\\textbf{",
                                                                                     " & & "))]


def same_rows(got, expected):
    want = expected.strip().splitlines()
    missing = [line for line in want if line not in got]
    assert not missing, "rows that differ from the paper:\n" + "\n".join(missing)
    assert len(got) == len(want)


# ------------------------------------------------------------------------------------------------------ main text


def test_study_table():  # Table 1 (tab:sec3-study)
    same_rows(rows(E.table_study), r"""
SWE-bench Lite & $30\times3$ & 8 & high & sampled \\
TB2 & $30\times3$ & 8 & high & sampled \\
TB4 & $63\times1$ & 8 & max & all CPU \\
TB-Science & $70\times1$ & 6 & max & all \\""")
    assert len(data.end_to_end()) == 7092  # "7,092 runs in all"


def test_examples_table():  # Table 2 (tab:sec3-examples)
    same_rows(rows(E.table_examples), r"""
GPT-5.6 Luna & Claude Code vs.\ Pi & \textbf{5.1$\times$} & +2.2 \\
Claude Fable 5 & Claude Code vs.\ Pi & \textbf{2.0$\times$} & +1.1 \\
Claude Opus 4.8 & Codex vs.\ Pi & \textbf{1.8$\times$} & +0.0 \\
GPT-5.6 Sol & Codex vs.\ Pi & \textbf{1.8$\times$} & $-$4.4 \\
Claude Opus 5.5 & Claude Code vs.\ Codex & \textbf{1.2$\times$} & $-$6.7 \\
Claude Opus 4.8 & Codex vs.\ Pi & \textbf{2.1$\times$} & \textbf{+17.5} \\
Claude Opus 5.5 & Claude Code vs.\ Pi & 1.0$\times$ & +10.0 \\""")


def test_rq1_counts():  # Section 4 and the Introduction (RQ1), with Table 11
    n = E.text_numbers()
    assert n["comparisons"] == 72
    # Section 4: "cost gaps are statistically detectable ... in 51 of 72 comparisons (37 after Holm correction),
    # compared with only 2 of 72 for success-rate gaps and none after Holm correction"
    assert (n["cost_differ"], n["cost_holm"]) == (51, 37)
    assert (n["success_differ"], n["success_holm"]) == (2, 0)
    # Introduction: "In 36 of 72 comparisons, success rates are similar, with observed gaps all within 5%, yet costs
    # differ by up to 5.1x (median 1.33x)"
    assert n["similar"] == 36 and n["similar_max_gap"] <= 5
    assert f"{n['tax_median']:.2f}" == "1.33" and f"{n['tax_max']:.1f}" == "5.1"
    # Section 4: "1.30x when both success rates lie between 10% and 90%" (23 comparisons, Table 16)
    assert n["off_floor_similar"] == 23
    # Section 4: "Only 2 of 42 same-model comparisons show a statistically detectable gap, and neither survives Holm
    # correction ... One gap is on TB4, where Pi trails Codex by 17.5% with Opus 4.8"
    assert (n["long_differ"], n["long_comparisons"], n["long_holm"]) == (2, 42, 0)
    assert n["tb4_detectable_gaps"] == [17.5]
    tb4 = E.comparison("tb4", "opus48", "codex", "pi")
    assert tb4.detectable and E.num(tb4.gap, 1) == "17.5"
    sol = E.comparison("science", "sol", "cc", "codex")  # "Claude Code's lead over Codex with Sol on TB-Science"
    assert sol.detectable and sol.gap > 0


def test_rq1_examples_in_text():
    # Introduction: "Claude Code costs twice as much as Pi for a 1.1% higher success rate"
    fable_swe = E.comparison("swe", "fable", "cc", "pi")
    assert f"{fable_swe.ratio:.1f}" == "2.0" and E.num(fable_swe.gap, 1, True) == "+1.1"
    # Figure 2's caption: "The 10% gap in (d) is not statistically detectable"
    opus = E.comparison("science", "opus55", "cc", "pi")
    assert E.num(opus.gap, 1) == "10.0" and not opus.detectable
    # App. B.1.4: "Claude Code also trails Pi by 11.4% with Fable 5; although its bootstrap interval ([1.4, 21.4])
    # excludes zero, the exact sign-flip test across the 14 tasks where the two runs differ is not statistically
    # detectable (p = 0.057)"
    fable = E.comparison("science", "fable", "pi", "cc")
    assert E.num(fable.gap, 1) == "11.4" and not fable.detectable
    assert (E.num(fable.lo95, 1), E.num(fable.hi95, 1)) == ("1.4", "21.4")
    assert (fable.tasks_differ, f"{fable.p:.3f}") == (14, "0.057")
    # Section 4: "Averaged across models, Pi stays within 3.4% on TB4 and 1.2% on TB-Science of the other harnesses"
    pi = E.text_numbers()["pi_vs_others"]
    assert [E.num(max(abs(v) for v in pi[b].values()), 1) for b in ("tb4", "science")] == ["3.4", "1.2"]


def test_pi_costlier_than_claude_code():
    # Section 4: "Pi costs more than Claude Code by a statistically detectable amount in four comparisons: Kimi K3 on
    # TB4 and TB-Science, Opus 4.8 on TB-Science, and Sonnet 4.6 on TB4"
    assert E.text_numbers()["pi_dearer_than_cc"] == [("science", "kimi"), ("science", "opus48"), ("tb4", "kimi"),
                                                     ("tb4", "sonnet")]
    # App. B.1.4: "On TB-Science, Claude Code is the cheapest harness with Opus 4.8, whereas with Opus 5.5 no harness
    # is cheaper by a statistically detectable margin"
    cost = E.pairs().loc["science"].cost.unstack()
    assert cost.loc["opus48"].idxmin() == "cc"
    df = E.comparisons()
    assert not df[(df.benchmark == "science") & (df.model == "opus55")].cost_detectable.any()


def test_tb2_all_or_none():
    # App. B.1.12: "In 8 cases, a model passes a task across all three runs in one harness and in none in another";
    # "pypi-server accounts for 7 of the 8 cases"
    n = E.text_numbers()
    assert n["all_or_none"] == 8
    assert n["all_or_none_top"] == {"pypi-server": 7}
    # "Pi is the passing harness in 5 of these 8 cases and never the failing one, whereas on SWE-bench Lite it is the
    # failing harness in 5 of 6"
    tb2, swe = E.task_all_or_none("tb2"), E.task_all_or_none("swe")
    assert ((tb2.passes == "pi").sum(), (tb2.fails == "pi").sum()) == (5, 0)
    assert ((swe.fails == "pi").sum(), len(swe)) == (5, 6)


def test_frontier():  # Section 4 (a simple harness on the frontier), Figure 2 and App. B.1.4
    pi = E.frontier_membership()
    # "it reaches the Pareto frontier on all four benchmarks, both with the cheapest model (GPT-5.6 Luna) and with
    # frontier models such as Opus 5.5 and GPT-5.6 Sol"
    assert all("luna" in pi[b] for b in E.BENCHES)
    assert all({"opus55", "sol"} & set(pi[b]) for b in E.BENCHES)
    # "On TB-Science, the Pareto frontier comprises Pi with Luna, Sol, and Opus 5.5 alongside Claude Code with Opus 5.5"
    assert pi["science_frontier"] == [("luna", "pi"), ("opus55", "cc"), ("opus55", "pi"), ("sol", "pi")]


def test_rq2_provider_harness():  # Section 5 and the Introduction (RQ2), App. B.1.4
    n = E.text_numbers()
    # "never has a statistically detectable lead over the best alternative across all 21 comparisons ... and the two
    # success rates are similar in 10 of them"; "no alternative beats the provider's harness by a statistically
    # detectable gap either"
    assert n["provider_comparisons"] == 21
    assert n["provider_leads"] == 0 and n["alternative_leads"] == 0
    assert n["provider_similar"] == 10
    # "With Opus 5.5 on TB2, for example, Codex reaches 85.6% compared with Claude Code's 78.9% ... but their outcomes
    # differ on only 4 of the 30 tasks"
    assert n["opus55_tb2_tasks_differ"] == 4
    o = E.comparison("tb2", "opus55", "codex", "cc")
    assert (E.num(o.rate1, 1), E.num(o.rate2, 1), o.detectable) == ("85.6", "78.9", False)
    # "costs more than Pi in 17 of 21 comparisons, with a statistically detectable gap in 15 of them (10 after Holm)"
    assert (n["provider_dearer_than_pi"], n["provider_dearer_detectable"], n["provider_dearer_holm"]) == (17, 15, 10)
    [cheaper] = n["provider_cheaper_detectable"]  # "only once (Sonnet 4.6 on TB4, 0.58x)", not after Holm
    assert (cheaper["benchmark"], cheaper["model"], f"{cheaper['vs_pi']:.2f}", cheaper["vs_pi_holm"]) == \
        ("tb4", "sonnet", "0.58", False)
    # App. B.1.4: "never leads by a statistically detectable gap on TB-Science and trails in 1 of 5 comparisons before
    # Holm correction (0 after). That gap is Claude Code's +12.9% [2.9, 22.9] lead over Codex with Sol"
    assert (n["science_provider_comparisons"], n["science_provider_leads"]) == (5, 0)
    assert (n["science_alternative_leads"], n["science_alternative_leads_holm"]) == (1, 0)
    sol = E.comparison("science", "sol", "cc", "codex")
    assert (E.num(sol.gap, 1, True), E.num(sol.lo95, 1), E.num(sol.hi95, 1)) == ("+12.9", "2.9", "22.9")


def test_effects_figure():  # Figure 4 (fig:sec3-effects) and Section 4's text
    s = E.figure_effects()
    printed = {"pooled": ("1.8", "15.9", "1.5", "3.0"), "swe": ("0.0", "15.5", "1.6", "2.6"),
               "tb2": ("0.8", "11.7", "1.3", "2.6"), "tb4": ("3.0", "19.5", "1.6", "4.2"),
               "science": ("2.8", "20.6", "1.7", "3.8")}
    for key, values in printed.items():
        r = s[key]
        got = (f"{r['success_harness']['sigma']:.1f}", f"{r['success_model']['sigma']:.1f}",
               f"{math.exp(r['cost_harness']['sigma']):.1f}", f"{math.exp(r['cost_model']['sigma']):.1f}")
        assert got == values, key
    # the figure's 8.8x, and Section 4's "1.8 percentage points, about a ninth of the 15.9-point spread across models"
    pooled = s["pooled"]
    assert f"{pooled['success_model']['sigma'] / pooled['success_harness']['sigma']:.1f}" == "8.8"
    # Table 15's caption: "TB4's cost rows use the 17 of 24 harness comparisons and 59 of 84 model comparisons"
    assert (s["tb4"]["cost_harness"]["pairs"], s["tb4"]["cost_model"]["pairs"]) == (17, 59)


@archives
def test_teaser():  # Figure 1 (fig:teaser), its caption, the abstract and the Introduction
    t = E.figure_teaser()
    assert {h: f"{v:.1f}%" for h, v in t["success"].items()} == {"cc": "28.6%", "codex": "42.9%", "pi": "33.3%"}
    assert {h: f"{v:.0f}" for h, v in t["turns"].items()} == {"cc": "52", "codex": "79", "pi": "40"}
    assert {h: f"${v:.2f}" for h, v in t["cost"].items()} == {"cc": "$26.26", "codex": "$23.32", "pi": "$12.24"}
    # "Claude Code costs 2.1x as much as Pi with only 1.3x as many turns"; "No success-rate gap is statistically
    # detectable"
    assert f"{t['turns_ratio']:.1f}" == "1.3" and f"{t['cost_ratio']:.1f}" == "2.1"
    df = E.comparisons()
    assert not df[(df.benchmark == "tb4") & (df.model == "fable")].detectable.any()
    # "This system-level feature lets five refused Codex runs continue and pass (light purple)"
    assert len(t["codex_passes_after_refusal"]) == 5
    for h, total in t["cost"].items():  # the stacked parts add up to the bar
        assert t["parts"].loc[h].sum() == pytest.approx(total, rel=1e-6)


def test_pareto_figure_callouts():  # Figure 2 (fig:sec3-pareto)
    E.figure_pareto()
    c = E.pairs()
    ratio = lambda m: c.loc[("swe", m, "cc"), "cost"] / c.loc[("swe", m, "pi"), "cost"]  # noqa: E731
    assert f"{ratio('fable'):.1f}" == "2.0" and f"{ratio('luna'):.1f}" == "5.1"
    assert (f"{c.loc[('science', 'opus55', 'cc'), 'success']:.1f}",
            f"{c.loc[('science', 'opus55', 'pi'), 'success']:.1f}") == ("64.3", "54.3")


# ---------------------------------------------------------------------------------------------- Appendix B.1


def test_success_table():  # Table 6 (tab:repro-results)
    same_rows(rows(E.table_success), r"""
Claude Fable 5 & 97.8 (93.3--100.0) & 96.7 (91.1--100.0) & 96.7 (91.1--100.0) \\
Claude Opus 5.5 & 94.4 (85.6--100.0) & 96.7 (90.0--100.0) & 94.4 (86.7--100.0) \\
Claude Opus 4.8 & 86.7 (75.6--95.6) & 88.9 (77.8--97.8) & 82.2 (70.0--92.2) \\
Claude Sonnet 4.6 & 66.7 (51.1--81.1) & 68.9 (53.3--83.3) & 64.4 (47.8--80.0) \\
Claude Haiku 4.5 & 52.2 (36.7--67.8) & 57.8 (41.1--74.4) & 60.0 (43.3--75.6) \\
GPT-5.6 Sol & 77.8 (63.3--90.0) & 73.3 (57.8--87.8) & 74.4 (58.9--88.9) \\
GPT-5.6 Luna & 55.6 (38.9--72.2) & 55.6 (37.8--72.2) & 53.3 (35.6--70.0) \\
Kimi K3 & 76.7 (62.2--90.0) & 72.2 (57.8--85.6) & 72.2 (57.8--86.7) \\
Claude Fable 5 & 75.6 (61.1--88.9) & 72.2 (56.7--86.7) & 71.1 (55.6--85.6) \\
Claude Opus 5.5 & 78.9 (65.6--90.0) & 85.6 (73.3--95.6) & 78.9 (65.6--91.1) \\
Claude Opus 4.8 & 68.9 (52.2--84.4) & 72.2 (56.7--86.7) & 72.2 (57.8--84.4) \\
Claude Sonnet 4.6 & 62.2 (46.7--76.7) & 63.3 (46.7--80.0) & 65.6 (48.9--82.2) \\
Claude Haiku 4.5 & 41.1 (27.8--55.6) & 37.8 (22.2--53.3) & 47.8 (31.1--63.3) \\
GPT-5.6 Sol & 76.7 (62.2--90.0) & 78.9 (64.4--91.1) & 83.3 (71.1--93.3) \\
GPT-5.6 Luna & 74.4 (61.1--86.7) & 72.2 (57.8--85.6) & 76.7 (62.2--88.9) \\
Kimi K3 & 72.2 (57.8--85.6) & 71.1 (56.7--84.4) & 73.3 (60.0--85.6) \\
Claude Fable 5 & 28.6 (17.5--39.7) & 42.9 (30.2--55.6) & 33.3 (22.2--46.0) \\
Claude Opus 5.5 & 57.1 (44.4--69.8) & 60.3 (47.6--73.0) & 57.1 (44.4--69.8) \\
Claude Opus 4.8 & 20.6 (11.1--31.7) & 28.6 (17.5--39.7) & 11.1 (4.8--19.0) \\
Claude Sonnet 4.6 & 3.2 (0.0--7.9) & 1.6 (0.0--4.8) & 3.2 (0.0--7.9) \\
Claude Haiku 4.5 & 0.0 (0.0--0.0) & 0.0 (0.0--0.0) & 0.0 (0.0--0.0) \\
GPT-5.6 Sol & 31.7 (20.6--42.9) & 38.1 (27.0--50.8) & 41.3 (28.6--54.0) \\
GPT-5.6 Luna & 12.7 (4.8--20.6) & 9.5 (3.2--17.5) & 7.9 (1.6--15.9) \\
Kimi K3 & 30.2 (19.0--41.3) & 25.4 (14.3--36.5) & 25.4 (14.3--36.5) \\
Claude Fable 5 & 14.3 (7.1--22.9) & 21.4 (12.9--31.4) & 25.7 (15.7--35.7) \\
Claude Opus 5.5 & 64.3 (52.9--75.7) & 60.0 (48.6--71.4) & 54.3 (42.9--65.7) \\
Claude Opus 4.8 & 5.7 (1.4--11.4) & 7.1 (1.4--14.3) & 10.0 (4.3--17.1) \\
GPT-5.6 Sol & 30.0 (20.0--41.4) [21.4] & 17.1 (8.6--27.1) & 20.0 (11.4--30.0) \\
GPT-5.6 Luna & 4.3 (0.0--10.0) [2.9] & 4.3 (0.0--10.0) & 4.3 (0.0--10.0) \\
Kimi K3 & 8.6 (2.9--15.7) & 8.6 (2.9--15.7) & 5.7 (1.4--11.4) \\""")


def test_cost_table():  # Table 7 (tab:repro-costs)
    same_rows(rows(E.table_costs), r"""
Claude Fable 5 & 1.33 (1.10--1.59) & 0.890 (0.694--1.12) & 0.666 (0.493--0.872) \\
Claude Opus 5.5 & 0.263 (0.221--0.311) & 0.163 (0.123--0.210) & 0.161 (0.134--0.193) \\
Claude Opus 4.8 & 0.976 (0.739--1.26) & 0.694 (0.496--0.933) & 0.473 (0.271--0.721) \\
Claude Sonnet 4.6 & 0.669 (0.502--0.852) & 0.655 (0.480--0.854) & 0.679 (0.462--0.917) \\
Claude Haiku 4.5 & 0.426 (0.345--0.511) & 0.392 (0.297--0.503) & 0.374 (0.309--0.442) \\
GPT-5.6 Sol & 1.54 (1.19--2.08) & 0.561 (0.444--0.699) & 0.441 (0.339--0.552) \\
GPT-5.6 Luna & 0.152 (0.120--0.190) & 0.035 (0.028--0.044) & 0.030 (0.024--0.037) \\
Kimi K3 & 0.784 (0.563--1.04) & 0.493 (0.354--0.647) & 0.455 (0.326--0.607) \\
Claude Fable 5 & 1.75 (1.13--2.48) & 1.61 (1.12--2.17) & 1.08 (0.582--1.75) \\
Claude Opus 5.5 & 0.408 (0.256--0.620) & 0.331 (0.188--0.548) & 0.310 (0.185--0.485) \\
Claude Opus 4.8 & 1.01 (0.663--1.43) & 1.34 (0.940--1.85) & 0.758 (0.377--1.25) \\
Claude Sonnet 4.6 & 0.734 (0.499--1.00) & 0.843 (0.615--1.09) & 0.614 (0.386--0.870) \\
Claude Haiku 4.5 & 0.285 (0.178--0.407) & 0.237 (0.154--0.331) & 0.250 (0.161--0.354) \\
GPT-5.6 Sol & 1.21 (0.810--1.73) & 0.809 (0.500--1.19) & 0.460 (0.298--0.661) \\
GPT-5.6 Luna & 0.089 (0.060--0.124) & 0.067 (0.041--0.096) & 0.048 (0.028--0.073) \\
Kimi K3 & 0.527 (0.358--0.718) & 0.460 (0.285--0.668) & 0.383 (0.240--0.541) \\
Claude Fable 5 & 26.26 (16.78--38.06) & 23.32 (15.46--33.30) & 12.24 (7.53--18.53) \\
Claude Opus 5.5 & 11.97 (9.13--15.07) & 15.53 (12.03--19.35) & 12.02 (9.04--15.37) \\
Claude Opus 4.8 & 16.48 (13.58--19.75) & 26.36 (20.11--33.72) & 12.53 (9.10--16.48) \\
Claude Sonnet 4.6 & 7.36 (5.14--10.04) & 11.76 (8.27--15.75) & 13.98 (8.42--20.78) \\
Claude Haiku 4.5 & 0.781 (0.657--0.925) & 0.663 (0.550--0.792) & 0.835 (0.615--1.13) \\
GPT-5.6 Sol & 27.81 (18.20--40.59) & 7.20 (4.42--11.12) & 4.56 (3.23--6.61) \\
GPT-5.6 Luna & 1.18 (0.901--1.50) & 0.851 (0.565--1.20) & 0.549 (0.412--0.704) \\
Kimi K3 & 6.49 (5.23--7.90) & 9.79 (7.39--12.43) & 14.70 (9.05--21.57) \\
Claude Fable 5 & 50.33 (40.78--60.92) & 37.98 (29.40--47.36) & 48.29 (39.02--58.64) \\
Claude Opus 5.5 & 23.39 (19.83--27.21) & 26.68 (22.67--30.95) & 22.67 (18.38--27.34) \\
Claude Opus 4.8 & 20.56 (16.05--26.30) & 40.32 (31.55--49.66) & 29.71 (24.72--35.13) \\
GPT-5.6 Sol & 58.92 (42.70--82.90) & 18.05 (11.61--25.82) & 7.43 (5.99--9.29) \\
GPT-5.6 Luna & 1.91 (1.55--2.38) & 1.58 (1.12--2.11) & 0.606 (0.518--0.704) \\
Kimi K3 & 11.98 (10.48--13.52) & 19.11 (16.02--22.57) & 20.09 (15.92--24.62) \\""")


def test_per_model_figure():  # Figure 9 (fig:repro-per-model) prints the tables' values; TB4's at three digits
    c = E.figure_per_model()
    labels = [E._short_usd(c.loc[("tb4", m, "cc"), "cost"]) for m in ("fable", "sonnet", "haiku")]
    assert labels == ["26.3", "7.36", "0.78"]
    assert E._short_usd(c.loc[("swe", "luna", "codex"), "cost"]) == "0.035"


def test_contrasts_table():  # Table 11 (tab:repro-contrasts)
    same_rows(rows(E.table_contrasts), r"""
Comparisons & 24 & 24 & 24 & 72 & 18 \\
Success rates differ & 1 & 0 & 1 & 2 & 1 \\
\quad after Holm correction & 0 & 0 & 0 & 0 & 0 \\
Success rates equivalent within $\pm$10\% & 15 & 11 & 10 & 36 & 6 \\
Neither different nor equivalent within $\pm$10\% & 8 & 13 & 13 & 34 & 11 \\
Success rates equivalent within $\pm$5\% & 5 & 0 & 4 & 9 & 3 \\
Neither different nor equivalent within $\pm$5\% & 18 & 24 & 19 & 61 & 14 \\
Comparisons off the floor and ceiling & 18 & 24 & 17 & 59 & 11 \\
\quad success rates differ & 1 & 0 & 1 & 2 & 1 \\
\quad success rates equivalent within $\pm$10\% & 9 & 11 & 3 & 23 & 1 \\
\quad success rates equivalent within $\pm$5\% & 1 & 0 & 0 & 1 & 0 \\
Smallest gap found with 80\% power, normal approximation (\%) & 8 & 10 & 14 & 11 & 13 \\
\quad after Holm correction & 11 & 15 & 20 & -- & 17 \\
Costs differ & 16 & 16 & 19 & 51 & 12 \\
\quad after Holm correction & 16 & 9 & 12 & 37 & 10 \\""")


def test_detectable_table():  # Table 12 (tab:repro-detectable)
    same_rows(rows(E.table_detectable), r"""
SWE-bench Lite & Claude Opus 4.8 & Codex vs.\ Pi & 88.9 vs.\ 82.2 & +6.7 [+2.2, +12.2] & 0.75 \\
TB4 & Claude Opus 4.8 & Codex vs.\ Pi & 28.6 vs.\ 11.1 & +17.5 [+7.9, +28.6] & 0.08 \\
TB-Science & Claude Opus 5.5 & Claude Code vs.\ Codex & 64.3 vs.\ 60.0 & \begin{tabular}[t]{@{}l@{}}+4.3 [$-$8.6, +17.1]\\not statistically detectable\end{tabular} & 1.00 \\
TB-Science & Claude Opus 5.5 & Claude Code vs.\ Pi & 64.3 vs.\ 54.3 & \begin{tabular}[t]{@{}l@{}}+10.0 [$-$1.4, +21.4]\\not statistically detectable\end{tabular} & 1.00 \\
TB-Science & Claude Opus 5.5 & Codex vs.\ Pi & 60.0 vs.\ 54.3 & \begin{tabular}[t]{@{}l@{}}+5.7 [$-$4.3, +15.7]\\not statistically detectable\end{tabular} & 1.00 \\
TB-Science & GPT-5.6 Sol & Claude Code vs.\ Codex & 30.0 vs.\ 17.1 & +12.9 [+2.9, +22.9] & 0.40 \\""")


def test_all_comparisons_table():  # Table 13 (tab:repro-all-comparisons)
    same_rows(rows(E.table_all_comparisons), r"""
Claude Fable 5 & Claude Code vs.\ Codex & \textbf{1.49$\times$} & +1.1 & 1.09$\times$ & +3.3 & 1.13$\times$ & $-$14.3 & \textbf{1.34$\times$} & $-$7.1 \\
 & Claude Code vs.\ Pi & \textbf{2.00$\times$} & +1.1 & \textbf{1.63$\times$} & +4.4 & \textbf{2.14$\times$} & $-$4.8 & 1.04$\times$ & $-$11.4 \\
 & Codex vs.\ Pi & \textbf{1.34$\times$} & +0.0 & \textbf{1.49$\times$} & +1.1 & \textbf{1.91$\times$} & +9.5 & \textbf{0.82$\times$} & $-$4.3 \\
Claude Opus 5.5 & Claude Code vs.\ Codex & \textbf{1.61$\times$} & $-$2.2 & \textbf{1.23$\times$} & $-$6.7 & \textbf{0.77$\times$} & $-$3.2 & 0.89$\times$ & +4.3 \\
 & Claude Code vs.\ Pi & \textbf{1.63$\times$} & +0.0 & \textbf{1.32$\times$} & +0.0 & 1.00$\times$ & +0.0 & 1.03$\times$ & +10.0 \\
 & Codex vs.\ Pi & 1.01$\times$ & +2.2 & 1.07$\times$ & +6.7 & \textbf{1.29$\times$} & +3.2 & 1.16$\times$ & +5.7 \\
Claude Opus 4.8 & Claude Code vs.\ Codex & \textbf{1.41$\times$} & $-$2.2 & \textbf{0.75$\times$} & $-$3.3 & \textbf{0.62$\times$} & $-$7.9 & \textbf{0.52$\times$} & $-$1.4 \\
 & Claude Code vs.\ Pi & \textbf{2.06$\times$} & +4.4 & \textbf{1.33$\times$} & $-$3.3 & \textbf{1.31$\times$} & +9.5 & \textbf{0.69$\times$} & $-$4.3 \\
 & Codex vs.\ Pi & \textbf{1.47$\times$} & \textbf{+6.7} & \textbf{1.77$\times$} & +0.0 & \textbf{2.10$\times$} & \textbf{+17.5} & \textbf{1.37$\times$} & $-$2.9 \\
Claude Sonnet 4.6 & Claude Code vs.\ Codex & 1.02$\times$ & $-$2.2 & 0.87$\times$ & $-$1.1 & \textbf{0.57$\times$} & +1.6 & -- & -- \\
 & Claude Code vs.\ Pi & 0.99$\times$ & +2.2 & \textbf{1.20$\times$} & $-$3.3 & \textbf{0.58$\times$} & +0.0 & -- & -- \\
 & Codex vs.\ Pi & 0.96$\times$ & +4.4 & \textbf{1.37$\times$} & $-$2.2 & 0.93$\times$ & $-$1.6 & -- & -- \\
Claude Haiku 4.5 & Claude Code vs.\ Codex & 1.09$\times$ & $-$5.6 & 1.21$\times$ & +3.3 & \textbf{1.18$\times$} & +0.0 & -- & -- \\
 & Claude Code vs.\ Pi & 1.14$\times$ & $-$7.8 & 1.14$\times$ & $-$6.7 & 0.93$\times$ & +0.0 & -- & -- \\
 & Codex vs.\ Pi & 1.05$\times$ & $-$2.2 & 0.95$\times$ & $-$10.0 & \textbf{0.79$\times$} & +0.0 & -- & -- \\
GPT-5.6 Sol & Claude Code vs.\ Codex & \textbf{2.74$\times$} & +4.4 & \textbf{1.49$\times$} & $-$2.2 & \textbf{3.86$\times$} & $-$6.3 & \textbf{3.26$\times$} & \textbf{+12.9} \\
 & Claude Code vs.\ Pi & \textbf{3.50$\times$} & +3.3 & \textbf{2.62$\times$} & $-$6.7 & \textbf{6.10$\times$} & $-$9.5 & \textbf{7.93$\times$} & +10.0 \\
 & Codex vs.\ Pi & \textbf{1.27$\times$} & $-$1.1 & \textbf{1.76$\times$} & $-$4.4 & \textbf{1.58$\times$} & $-$3.2 & \textbf{2.43$\times$} & $-$2.9 \\
GPT-5.6 Luna & Claude Code vs.\ Codex & \textbf{4.30$\times$} & +0.0 & \textbf{1.34$\times$} & +2.2 & \textbf{1.39$\times$} & +3.2 & 1.21$\times$ & +0.0 \\
 & Claude Code vs.\ Pi & \textbf{5.09$\times$} & +2.2 & \textbf{1.86$\times$} & $-$2.2 & \textbf{2.16$\times$} & +4.8 & \textbf{3.15$\times$} & +0.0 \\
 & Codex vs.\ Pi & \textbf{1.18$\times$} & +2.2 & \textbf{1.39$\times$} & $-$4.4 & \textbf{1.55$\times$} & +1.6 & \textbf{2.60$\times$} & +0.0 \\
Kimi K3 & Claude Code vs.\ Codex & \textbf{1.59$\times$} & +4.4 & 1.15$\times$ & +1.1 & \textbf{0.67$\times$} & +4.8 & \textbf{0.67$\times$} & +0.0 \\
 & Claude Code vs.\ Pi & \textbf{1.72$\times$} & +4.4 & \textbf{1.38$\times$} & $-$1.1 & \textbf{0.44$\times$} & +4.8 & \textbf{0.61$\times$} & +2.9 \\
 & Codex vs.\ Pi & 1.08$\times$ & +0.0 & 1.20$\times$ & $-$2.2 & 0.77$\times$ & +0.0 & 0.95$\times$ & +2.9 \\""")
    # the caption: costs paired on "61--63 of 63 on TB4, and 63--70 of 70 on TB-Science"
    df = E.comparisons()
    for bench, (lo, hi) in (("tb4", (61, 63)), ("science", (63, 70))):
        tasks = df[df.benchmark == bench].cost_tasks
        assert (tasks.min(), tasks.max()) == (lo, hi)


def test_margins_table():  # Table 16 (tab:repro-margins)
    same_rows(rows(E.table_margins), r"""
90\% interval within $\pm$10\% (main text) & 36 & (15 / 11 / 10) & 4.4 & 1.33$\times$ & 5.09$\times$ & 25 \\
90\% interval within $\pm$7.5\% & 21 & (11 / 4 / 6) & 2.2 & 1.34$\times$ & 4.30$\times$ & 16 \\
90\% interval within $\pm$5\% & 9 & (5 / 0 / 4) & 2.2 & 1.34$\times$ & 4.30$\times$ & 7 \\
95\% interval within $\pm$10\% & 27 & (12 / 8 / 7) & 4.4 & 1.37$\times$ & 4.30$\times$ & 21 \\
$\pm$10\%, after Holm correction & 15 & (9 / 0 / 6) & 2.2 & 1.41$\times$ & 4.30$\times$ & 12 \\
$\pm$10\%, off the floor and ceiling & 23 & (9 / 11 / 3) & 4.4 & 1.30$\times$ & 5.09$\times$ & 15 \\
Gap not statistically detectable & 70 & (23 / 24 / 23) & 14.3 & 1.36$\times$ & 6.10$\times$ & 49 \\
Every comparison with costs & 72 & (24 / 24 / 24) & 17.5 & 1.37$\times$ & 6.10$\times$ & 51 \\""")


def test_margins_text():  # Appendix B.1.8 and B.1.5
    df = E.comparisons()
    core = df[df.benchmark.isin(E.CORE)]
    w = E.interval_widths()
    # B.1.8: "The median 90% interval ... spans +-4.4% on SWE-bench Lite, +-6.1% on TB2, and +-7.9% on TB4"
    assert [f"{w[b]['gap90']:.1f}" for b in E.CORE] == ["4.4", "6.1", "7.9"]
    # B.1.5: "typically +-6% for a paired gap vs. +-14% for a single pair on SWE-bench Lite"; "median +-9.5% and
    # +-11.1% on TB4"
    assert (f"{w['swe']['gap95']:.0f}", f"{w['swe']['cell95']:.0f}") == ("6", "14")
    assert (f"{w['tb4']['gap95']:.1f}", f"{w['tb4']['cell95']:.1f}") == ("9.5", "11.1")
    # B.1.8: "At a +-5% margin, success rates are similar in 9 of the 72 comparisons ... All but one of these 9 sit at
    # the SWE-bench Lite ceiling or the TB4 floor, with the sole exception of Claude Code vs. Codex with Luna on
    # SWE-bench Lite"
    five = core[core.similar5]
    assert len(five) == 9
    exception = five[~five.floor_ceiling][["benchmark", "model", "h1", "h2"]].values.tolist()
    assert exception == [["swe", "luna", "cc", "codex"]]
    # B.1.8: "the median harness tax stays between 1.30x and 1.41x, compared with 1.33x at +-10%"; "1.36x across 70
    # comparisons, though it admits gaps whose intervals reach 29%"
    m = E.table_margins().set_index("rule")
    assert (f"{m['median'].min():.2f}", f"{m['median'].max():.2f}") == ("1.30", "1.41")
    loose = m.loc["Gap not statistically detectable"]
    assert loose.comparisons == 70 and f"{loose['median']:.2f}" == "1.36" and f"{loose.largest_ci95:.0f}" == "29"


def test_harness_tax_numbers():  # Appendix B.1.4, "Harness tax"
    t = E.harness_tax()
    # "a median of 1.33x (geometric mean 1.43x) across the 36 comparisons with similar success rates"
    assert (t["comparisons"], f"{t['median']:.2f}", f"{t['gmean']:.2f}") == (36, "1.33", "1.43")
    # "It reaches 5.09x [4.44, 5.82] for Claude Code over Pi with Luna on SWE-bench Lite"
    assert f"{t['max']:.2f}" == "5.09" and [f"{x:.2f}" for x in t["max_ci"]] == ["4.44", "5.82"]
    assert t["max_at"] == t["max_off_at"] == ("swe", "luna", "cc", "pi")
    # "The more expensive harness is Claude Code in 17 of the 36 comparisons, Codex in 12, and Pi in 7"
    assert t["dear"] == {"cc": 17, "codex": 12, "pi": 7}
    # "Cost gaps are statistically detectable in 25 of these 36 comparisons (16 after Holm correction), and 8 have a
    # 95% interval entirely above 1.36x"; "Across all 72 comparisons, 21 cost gaps have a 95% interval entirely beyond
    # 1.36x"
    assert (t["detectable"], t["holm"], t["beyond_drift"], t["beyond_drift_all"]) == (25, 16, 8, 21)


def test_published_table():  # Table 19 (tab:repro-published)
    same_rows(rows(E.table_published), r"""
Claude Opus 5.5$^{a}$ & 64.8 (Claude Code) & \textbf{57.1} & 60.3 & 57.1 \\
Claude Fable 5 & 44.5 (Claude Code) & \textbf{28.6} & 42.9 & 33.3 \\
GPT-5.6 Sol & 37.3 (Codex) & 31.7 & \textbf{38.1} & 41.3 \\
Claude Opus 4.8 & 23.6 (Claude Code) & \textbf{20.6} & 28.6 & 11.1 \\
GPT-5.6 Luna & 17.3 (Codex) & 12.7 & \textbf{9.5} & 7.9 \\
Top entry$^{b}$ & 68.1 (Codex) & -- & -- & -- \\
Claude Opus 5.5 & 63.3 (Claude Code) & \textbf{64.3} & 60.0 & 54.3 \\
GPT-5.6 Sol & 22.4 (Codex) & 30.0 [21.4] & \textbf{17.1} & 20.0 \\
Claude Fable 5 & 21.4 (Claude Code) & \textbf{14.3} & 21.4 & 25.7 \\
Claude Opus 4.8 & 10.5 (Claude Code) & \textbf{5.7} & 7.1 & 10.0 \\
Kimi K3 & 7.1 (Claude Code) & \textbf{8.6} & 8.6 & 5.7 \\
GPT-5.6 Luna & 3.3 (Codex) & 4.3 [2.9] & \textbf{4.3} & 4.3 \\
Claude Sonnet 4.6$^{c}$ & 51.9 (Claude Code) & \textbf{62.2} & 63.3 & 65.6 \\
Claude Haiku 4.5$^{d}$ & 27.5 (Claude Code) & \textbf{41.1} & 37.8 & 47.8 \\
Top entry$^{e}$ & 60.3 & \multicolumn{3}{c}{52.2--97.8 (all 24 pairs)} \\""")


def test_published_text():  # Appendix B.1.11
    p = E.table_published()
    sci, tb4 = p[p.benchmark == "science"], p[p.benchmark == "tb4"].set_index("model")
    assert sci.inside.all()  # "every leaderboard value lies inside our 95% interval for the same pair"
    # "our score in the leaderboard's harness is lower for four of our five listed models (all except Sol), though our
    # 95% interval excludes the leaderboard value only for Fable 5"
    assert sorted(tb4.index[tb4.ours < tb4.published]) == ["fable", "luna", "opus48", "opus55"]
    assert list(tb4.index[~tb4.inside]) == ["fable"]
    # "Refusals by Opus 5.5 end 9 of its 63 runs in Claude Code, 7 in Codex, and 8 in Pi, and the verifier fails all 24"
    c = E.published_checks()
    assert c["refusals"] == {"cc": 9, "codex": 7, "pi": 8} and c["refusals_passed"] == 0
    # "TB2.1 changed 28 of its 89 tasks, 11 of them in our sample. On those 11 tasks, our pairs succeed in 47.1% of
    # runs, compared with 82.7% on the other 19"
    assert c["tb21_tasks"] == 11
    assert (f"{c['tb21_changed']:.1f}", f"{c['tb21_other']:.1f}") == ("47.1", "82.7")


@archives
def test_published_codex_retries():  # Appendix B.1.11
    # "In 3 more Codex runs, Codex retries a refused request and the run passes"
    assert len(E.codex_passes_after_refusal("tb4", "opus55")) == 3
