"""comparison_statistics.py against the values that Appendices B.1 and G.3 of the paper print.

Each table test holds the paper's printed rows (the bodies of Tables 10, 14, 15, 17, 18 and 20) and checks that the
written table holds them. The other tests check the numbers that the appendices state in their text, quoted in each test.
"""

import math

import numpy as np
import pytest

from harnesstax_paper import harness_comparison, comparison_statistics as E
from harnesstax_paper import style


def close(value: float, printed: float, digits: int) -> bool:
    """`value` rounds to the printed number at the printed precision."""
    return abs(value - printed) <= 0.5 * 10 ** -digits + 1e-9


def close_gap(c, printed: tuple[float, float, float]) -> bool:
    """A comparison's success gap and its 95% interval (%) round to the printed (gap, low, high)."""
    return all(close(v, p, 1) for v, p in zip((c.gap, c.lo95, c.hi95), printed))


def written(name: str) -> list[str]:
    return (style.OUT / f"{name}.tex").read_text().splitlines()


def assert_rows(name: str, rows: str) -> None:
    lines = written(name)
    for row in rows.strip().splitlines():
        assert row in lines, row


# ---------------------------------------------------------------------------------------- Table 10 (tab:repro-tests)

TESTS_ROWS = r"""
SWE-bench Lite & 24 & 1/0 & 15 & 7.9\% & 16/16 & 1.44 (1.0--5.1) \\
TB2 & 24 & 0/0 & 11 & 10.4\% & 16/9 & 1.33 (1.1--2.6) \\
TB4 & 24 & 1/0 & 10 & 14.2\% & 19/12 & 1.52 (1.0--6.1) \\
TB-Science & 18 & 1/0 & 6 & 12.5\% & 12/10 & 1.41 (1.0--7.9) \\
"""


def test_tests_table():
    E.table_tests()
    assert_rows("table10_tests_per_benchmark", TESTS_ROWS)


def test_interval_widths():
    """App. B.1.5: "typically +-6% for a paired gap vs. +-14% for a single pair on SWE-bench Lite" and "median +-9.5%
    and +-11.1% on TB4"."""
    w = harness_comparison.interval_widths()
    assert round(w["swe"]["gap95"]) == 6 and round(w["swe"]["cell95"]) == 14
    assert close(w["tb4"]["gap95"], 9.5, 1) and close(w["tb4"]["cell95"], 11.1, 1)


def test_no_task_differs():
    """App. G.3: Haiku 4.5 on TB4, Claude Code vs. Pi: no task differs, the interval is [0, 0], and 1 - 0.05^(1/63) =
    4.6%."""
    c = harness_comparison.comparison("tb4", "haiku", "cc", "pi")
    assert c.tasks_differ == 0 and (c.lo95, c.hi95) == (0, 0)
    assert close(100 * (1 - 0.05 ** (1 / c.tasks)), 4.6, 1)


# --------------------------------------------------------------------------------------- Table 14 (tab:repro-pooled)

POOLED_ROWS = r"""
TB4 & Pi $-$ Claude Code & 8 & $-$0.6 & [$-$4.2, +3.2] & 0.828 & 1.000 & 0.92 [0.58, 1.48] \\
TB4 & Pi $-$ Codex & 8 & $-$3.4 & [$-$6.9, +0.2] & 0.086 & 0.685 & 0.65 [0.40, 1.04] \\
SWE-bench Lite & Pi $-$ Claude Code & 8 & $-$1.3 & [$-$3.8, +1.1] & 0.384 & 1.000 & 0.75 [0.44, 1.29] \\
SWE-bench Lite & Pi $-$ Codex & 8 & $-$1.5 & [$-$4.0, +1.0] & 0.305 & 1.000 & 0.71 [0.40, 1.25] \\
TB2 & Pi $-$ Claude Code & 8 & +2.4 & [$-$0.7, +5.8] & 0.217 & 1.000 & 1.45 [0.88, 2.38] \\
TB2 & Pi $-$ Codex & 8 & +1.9 & [$-$1.3, +5.6] & 0.340 & 1.000 & 1.36 [0.80, 2.30] \\
TB-Science & Pi $-$ Claude Code & 6 & $-$1.2 & [$-$5.0, +2.9] & 0.641 & 1.000 & 0.86 [0.53, 1.41] \\
TB-Science & Pi $-$ Codex & 6 & +0.2 & [$-$2.9, +3.3] & 1.000 & 1.000 & 1.03 [0.68, 1.55] \\
TB4 & Claude Code / Pi & 8 & 1.31 & [1.16, 1.51] & $<$0.001 & $<$0.001 & \\
TB4 & Codex / Pi & 8 & 1.28 & [1.16, 1.41] & $<$0.001 & $<$0.001 & \\
TB4 & Claude Code / Codex & 8 & 1.03 & [0.92, 1.18] & 0.585 & 0.585 & \\
SWE-bench Lite & Claude Code / Pi & 8 & 1.97 & [1.84, 2.15] & $<$0.001 & $<$0.001 & \\
SWE-bench Lite & Codex / Pi & 8 & 1.16 & [1.08, 1.25] & $<$0.001 & 0.001 & \\
SWE-bench Lite & Claude Code / Codex & 8 & 1.70 & [1.59, 1.83] & $<$0.001 & $<$0.001 & \\
TB2 & Claude Code / Pi & 8 & 1.50 & [1.38, 1.70] & $<$0.001 & $<$0.001 & \\
TB2 & Codex / Pi & 8 & 1.35 & [1.19, 1.58] & $<$0.001 & $<$0.001 & \\
TB2 & Claude Code / Codex & 8 & 1.12 & [1.02, 1.23] & 0.045 & 0.135 & \\
TB-Science & Claude Code / Pi & 6 & 1.50 & [1.32, 1.72] & $<$0.001 & $<$0.001 & \\
TB-Science & Codex / Pi & 6 & 1.41 & [1.24, 1.57] & $<$0.001 & $<$0.001 & \\
TB-Science & Claude Code / Codex & 6 & 1.08 & [0.97, 1.23] & 0.264 & 0.528 & \\
"""


@pytest.fixture(scope="module")
def pooled():
    return E.table_pooled()


def test_pooled_table(pooled):
    assert_rows("table14_pooled_over_models", POOLED_ROWS)


def test_pooled_text(pooled):
    """App. B.1.6: "Pi's success rate stays within 3.4% of the other harnesses' on every benchmark when pooled across
    models, and no pooled success-rate gap survives Holm correction." """
    success = {(r["benchmark"], r["contrast"]): r for r in pooled["success"]}
    assert close(max(abs(r["estimate"]) for r in pooled["success"]), 3.4, 1)
    assert sum(r["p_holm"] < 0.05 for r in pooled["success"]) == 0
    assert all(r["p_holm_tb4"] >= 0.05 for r in pooled["success"] if r["benchmark"] == "tb4")  # App. G.3's TB4 family
    # "On TB4, Pi's success rate is below both Claude Code's and Codex's. Its 3.4% gap compared with Codex is not
    # statistically detectable (p = 0.086), nor is its 0.6% gap compared with Claude Code (p = 0.83)."
    tb4_codex, tb4_cc = success[("tb4", "pi-codex")], success[("tb4", "pi-cc")]
    assert close(tb4_codex["estimate"], -3.4, 1) and close(tb4_codex["p"], 0.086, 3)
    assert close(tb4_cc["estimate"], -0.6, 1) and close(tb4_cc["p"], 0.83, 2)
    # "On TB2, Pi's success rate exceeds Claude Code's by 2.4%, which is not statistically detectable (p = 0.22)."
    tb2_cc = success[("tb2", "pi-cc")]
    assert close(tb2_cc["estimate"], 2.4, 1) and close(tb2_cc["p"], 0.22, 2)
    # "A conditional logistic regression agrees with the sign-flip test in every row."
    for r in pooled["success"]:
        g = pooled["logit"][r["benchmark"]][r["contrast"].split("-")[1]]
        assert (g["p"] < 0.05) == (r["p"] < 0.05) and (g["odds_ratio"] < 1) == (r["estimate"] < 0)
    # "Ten of the 12 pooled cost ratios are statistically detectable, and 9 survive Holm correction. All three exceptions
    # compare Claude Code with Codex: their cost ratio is not statistically detectable on TB4 or TB-Science and does not
    # survive Holm correction on TB2."
    cost = {(r["benchmark"], r["contrast"]): r for r in pooled["cost"]}
    assert sum(r["p"] < 0.05 for r in cost.values()) == 10 and sum(r["p_holm"] < 0.05 for r in cost.values()) == 9
    assert {k for k, r in cost.items() if r["p"] >= 0.05} == {("tb4", "cc/codex"), ("science", "cc/codex")}
    assert {k for k, r in cost.items() if r["p_holm"] >= 0.05} == {("tb4", "cc/codex"), ("science", "cc/codex"),
                                                                    ("tb2", "cc/codex")}
    # App. B.1.4: "Claude Code costs more than Pi on every benchmark when averaged across models"
    assert all(r["estimate"] > 1 for (_, contrast), r in cost.items() if contrast == "cc/pi")


# -------------------------------------------------------------------------------------- Table 15 (tab:repro-effects)

EFFECTS_ROWS = r"""
SWE-bench Lite & 0.0 [0.0, 3.3] & 15.5 [8.4, 21.7] & 0.00 & 0.45 [0.42, 0.49] & 0.97 [0.93, 1.01] & 0.46 \\
TB2 & 0.8 [0.0, 4.9] & 11.7 [6.6, 16.3] & 0.07 & 0.25 [0.19, 0.34] & 0.97 [0.94, 1.02] & 0.26 \\
SWE-bench Lite and TB2 & 0.5 [0.0, 3.6] & 13.7 [9.2, 17.9] & 0.04 & 0.37 [0.34, 0.41] & 0.97 [0.94, 1.00] & 0.38 \\
\quad off the floor and ceiling & 0.7 [0.0, 3.8] & 13.8 [9.3, 18.1] & 0.05 & 0.37 [0.34, 0.42] & 0.97 [0.94, 1.00] & 0.38 \\
TB4 & 3.0 [0.0, 5.7] & 19.5 [15.9, 23.1] & 0.16 & 0.49 [0.41, 0.58] & 1.44 [1.33, 1.54] & 0.34 \\
\quad off the floor and ceiling & 3.7 [0.0, 6.8] & 20.4 [16.6, 24.1] & 0.18 & 0.55 [0.45, 0.66] & 1.43 [1.32, 1.53] & 0.38 \\
\textit{Pooled} & 1.8 [0.0, 3.8] & 15.9 [13.0, 18.7] & 0.11 & 0.40 [0.37, 0.44] & 1.11 [1.07, 1.15] & 0.36 \\
\quad off the floor and ceiling & 2.1 [0.0, 4.2] & 16.2 [13.3, 19.1] & 0.13 & 0.42 [0.38, 0.47] & 1.10 [1.06, 1.14] & 0.38 \\
TB-Science & 2.8 [0.0, 5.7] & 20.6 [17.2, 23.9] & 0.13 & 0.54 [0.46, 0.60] & 1.34 [1.26, 1.42] & 0.40 \\
"""


@pytest.fixture(scope="module")
def spreads():
    return E.table_effects()


def test_effects_table(spreads):
    assert_rows("table15_harness_vs_model_spread", EFFECTS_ROWS)
    # Caption: "TB4's cost rows use the 17 of 24 harness comparisons and 59 of 84 model comparisons"; "e^0.40 = 1.49"
    tb4 = spreads[(("tb4",), False)]
    assert (tb4["cost_harness"]["pairs"], tb4["success_harness"]["pairs"]) == (17, 24)
    assert (tb4["cost_model"]["pairs"], tb4["success_model"]["pairs"]) == (59, 84)
    pooled = spreads[(("swe", "tb2", "tb4"), False)]["cost_harness"]["sigma"]
    assert close(pooled, 0.40, 2) and close(math.exp(pooled), 1.49, 2)


def test_effects_text(spreads):
    """App. B.1.7: "Success rates vary about one-ninth as much across harnesses for a fixed model as they do across
    models in a fixed harness. This ratio is smaller on short tasks (SWE-bench Lite and TB2, 0.04) than on long tasks
    (TB4, 0.16) [...] Cost spread across harnesses is 0.34--0.38 of the spread across models on short tasks, long tasks,
    and the three benchmarks pooled." """
    def ratio(benches, outcome):
        e = spreads[(benches, False)]
        return e[f"{outcome}_harness"]["sigma"] / e[f"{outcome}_model"]["sigma"]

    assert round(1 / ratio(("swe", "tb2", "tb4"), "success")) == 9
    assert close(ratio(("swe", "tb2"), "success"), 0.04, 2) and close(ratio(("tb4",), "success"), 0.16, 2)
    cost = [round(ratio(b, "cost"), 2) for b in (("swe", "tb2"), ("tb4",), ("swe", "tb2", "tb4"))]
    assert (min(cost), max(cost)) == (0.34, 0.38)


def test_effects_science_cost_tasks():
    """Caption: "TB-Science's cost row uses all comparisons across the 59 of 70 tasks where every pair has a recorded
    cost"."""
    cells = harness_comparison.per_task()
    keys = [k for k in cells if k[0] == "science" and k[2] != "cursor"]
    tasks = set.intersection(*(set(cells[k]) for k in keys))
    assert len(tasks) == 70 and sum(all(cells[k][t].cost is not None for k in keys) for t in tasks) == 59


# --------------------------------------------------------------------------------------- Table 17 (tab:repro-r5-tax)

NATIVE_TAX_ROWS = r"""
SWE-bench Lite & Claude Fable 5 & Claude Code / Pi & 97.8 / 96.7 & yes & 2.00$\times$ [1.76, 2.33] \\
SWE-bench Lite & Claude Opus 5.5 & Claude Code / Pi & 94.4 / 94.4 & yes & 1.63$\times$ [1.48, 1.84] \\
SWE-bench Lite & Claude Opus 4.8 & Claude Code / Pi & 86.7 / 82.2 & yes & 2.06$\times$ [1.53, 3.05] \\
SWE-bench Lite & Claude Sonnet 4.6 & Pi / Claude Code & 64.4 / 66.7 & yes & 1.02$\times$ [0.85, 1.16] \\
SWE-bench Lite & Claude Haiku 4.5 & Claude Code / Pi & 52.2 / 60.0 & no & 1.14$\times$ [0.94, 1.36] \\
SWE-bench Lite & GPT-5.6 Sol & Codex / Pi & 73.3 / 74.4 & yes & 1.27$\times$ [1.16, 1.41] \\
SWE-bench Lite & GPT-5.6 Luna & Codex / Pi & 55.6 / 53.3 & yes & 1.18$\times$ [1.05, 1.31] \\
TB2 & Claude Fable 5 & Claude Code / Pi & 75.6 / 71.1 & no & 1.63$\times$ [1.22, 2.19] \\
TB2 & Claude Opus 5.5 & Claude Code / Pi & 78.9 / 78.9 & yes & 1.32$\times$ [1.21, 1.48] \\
TB2 & Claude Opus 4.8 & Claude Code / Pi & 68.9 / 72.2 & no & 1.33$\times$ [1.07, 1.88] \\
TB2 & Claude Sonnet 4.6 & Claude Code / Pi & 62.2 / 65.6 & yes & 1.20$\times$ [1.03, 1.44] \\
TB2 & Claude Haiku 4.5 & Claude Code / Pi & 41.1 / 47.8 & no & 1.14$\times$ [0.96, 1.39] \\
TB2 & GPT-5.6 Sol & Codex / Pi & 78.9 / 83.3 & no & 1.76$\times$ [1.45, 2.17] \\
TB2 & GPT-5.6 Luna & Codex / Pi & 72.2 / 76.7 & no & 1.39$\times$ [1.07, 1.99] \\
TB4 & Claude Fable 5 & Claude Code / Pi & 28.6 / 33.3 & no & 2.14$\times$ [1.38, 3.43] \\
TB4 & Claude Opus 5.5 & Pi / Claude Code & 57.1 / 57.1 & yes & 1.00$\times$ [0.80, 1.25] \\
TB4 & Claude Opus 4.8 & Claude Code / Pi & 20.6 / 11.1 & no & 1.31$\times$ [1.01, 1.77] \\
TB4 & Claude Sonnet 4.6 & Pi / Claude Code & 3.2 / 3.2 & yes & 1.72$\times$ [1.06, 2.72] \\
TB4 & Claude Haiku 4.5 & Pi / Claude Code & 0.0 / 0.0 & yes & 1.07$\times$ [0.85, 1.36] \\
TB4 & GPT-5.6 Sol & Codex / Pi & 38.1 / 41.3 & no & 1.58$\times$ [1.24, 1.95] \\
TB4 & GPT-5.6 Luna & Codex / Pi & 9.5 / 7.9 & yes & 1.55$\times$ [1.18, 1.97] \\
TB-Science & Claude Fable 5 & Claude Code / Pi & 14.3 / 25.7 & no & 1.04$\times$ [0.87, 1.25] \\
TB-Science & Claude Opus 5.5 & Claude Code / Pi & 64.3 / 54.3 & no & 1.03$\times$ [0.84, 1.28] \\
TB-Science & Claude Opus 4.8 & Pi / Claude Code & 10.0 / 5.7 & no & 1.44$\times$ [1.11, 1.84] \\
TB-Science & GPT-5.6 Sol & Codex / Pi & 17.1 / 20.0 & no & 2.43$\times$ [1.65, 3.41] \\
TB-Science & GPT-5.6 Luna & Codex / Pi & 4.3 / 4.3 & yes & 2.60$\times$ [1.83, 3.53] \\
\multicolumn{5}{@{}l}{Median over the 13 comparisons with equivalent success} & 1.32$\times$ \\
\multicolumn{5}{@{}l}{Same-pair null, two runs of one pair (144 splits): median; 95th percentile} & 1.08$\times$; 1.26$\times$ \\
\multicolumn{5}{@{}l}{Same-pair null scaled to three runs per task: median; 95th percentile} & 1.05$\times$; 1.14$\times$ \\
"""


def test_native_tax():
    res = E.table_native_tax()
    assert_rows("table17_native_api_formats", NATIVE_TAX_ROWS)
    # App. B.1.9: "all 26 such comparisons: seven each on SWE-bench Lite, TB2, and TB4, plus five on TB-Science"
    assert [int((res["rows"].benchmark == b).sum()) for b in E.BENCHES] == [7, 7, 7, 5]
    # "Across the 13 comparisons with similar success rates, the harness tax has a median of 1.32x (range 1.00--2.60x),
    # compared with 1.30x across the 12 comparisons on SWE-bench Lite, TB2, and TB4"
    assert res["similar"] == 13 and close(res["median"], 1.32, 2)
    assert close(res["range"][0], 1.00, 2) and close(res["range"][1], 2.60, 2)
    assert res["core_similar"] == 12 and close(res["core_median"], 1.30, 2)
    # "the 144 same-pair splits [...] a median of 1.08x and a 95th percentile of 1.26x"; scaled: "1.05x" and "1.14x"
    assert res["null_splits"] == 144 and close(res["null_median"], 1.08, 2) and close(res["null_p95"], 1.26, 2)
    assert close(res["null_median_scaled"], 1.05, 2) and close(res["null_p95_scaled"], 1.14, 2)
    # "Eight of the 13 harness-tax ratios exceed 1.26x and ten exceed 1.14x."
    assert res["above_p95"] == 8 and res["above_p95_scaled"] == 10
    assert res["resampled_medians_reaching"] == 0  # "the median never reaches 1.32x"


# ---------------------------------------------------------------------------------- Table 18 (tab:repro-r5-frontier)

FRONTIER_ROWS = r"""
Claude Fable 5 & \textbf{33} & 38 & 34 & 0 & 0 & 0 & 0 & $<$1 & 3 & 0 & 0 & 0 \\
Claude Opus 5.5 & 0 & \textbf{92} & \textbf{57} & 0 & \textbf{87} & \textbf{46} & \textbf{74} & \textbf{54} & 72 & \textbf{97} & 26 & \textbf{62} \\
Claude Opus 4.8 & 0 & 3 & $<$1 & 0 & 1 & 0 & 0 & 0 & 0 & $<$1 & 0 & 0 \\
Claude Sonnet 4.6 & 0 & 0 & 0 & 0 & 0 & $<$1 & $<$1 & 0 & 0 & {--} & {--} & {--} \\
Claude Haiku 4.5 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 7 & $<$1 & {--} & {--} & {--} \\
GPT-5.6 Sol & 0 & 0 & 0 & 1 & $<$1 & 25 & 0 & 22 & \textbf{$>$99} & 0 & 18 & \textbf{$>$99} \\
GPT-5.6 Luna & 25 & \textbf{78} & \textbf{$>$99} & 22 & 17 & \textbf{$>$99} & \textbf{63} & \textbf{56} & \textbf{$>$99} & 27 & 37 & \textbf{100} \\
Kimi K3 & 0 & 0 & 0 & $<$1 & 0 & 4 & 10 & $<$1 & $<$1 & 1 & 1 & $<$1 \\
\begin{tabular}[t]{@{}l@{}}Any pair but its Luna\\pair on the frontier\end{tabular} & 33 & 95 & 73 & 1 & 87 & 72 & 76 & 66 & $>$99 & 97 & 40 & $>$99 \\
Pairs on the frontier (mean) & 0.6 & 2.1 & 1.9 & 0.2 & 1.0 & 1.7 & 1.5 & 1.4 & 2.8 & 1.2 & 0.8 & 2.6 \\
"""


def test_frontier():
    res = E.table_frontier()
    assert_rows("table18_frontier_stability", FRONTIER_ROWS)
    # App. B.1.4: "On TB-Science, the Pareto frontier comprises Pi with Luna, Sol, and Opus 5.5 alongside Claude Code
    # with Opus 5.5"
    science = {k for k, v in res["science"]["pairs"].items() if v["observed"]}
    assert science == {("luna", "pi"), ("sol", "pi"), ("opus55", "pi"), ("opus55", "cc")}
    # App. B.1.10: "Some Pi pair other than Pi with Luna lies on the frontier in 73% and 72% of draws on SWE-bench Lite
    # and TB2, and in over 99% of draws on TB4 and TB-Science."
    assert [round(100 * res[b]["pi"]["any_but_luna"]) for b in ("swe", "tb2")] == [73, 72]
    assert all(res[b]["pi"]["any_but_luna"] > 0.99 for b in ("tb4", "science"))


# ----------------------------------------------------------------------------------------- App. G.3: false positives


def test_calibration():
    """App. G.3: "Across these same-pair splits, the sign-flip test flags 1 of 144 comparisons in success rate (0.7%)
    and 6 of 144 in cost (4.2%, including 4 of 72 on SWE-bench Lite), whereas the 95% bootstrap interval flags 8 (5.6%)
    and 12 (8.3%)." """
    cal = E.calibration()
    a = cal["all"]
    assert a["splits"] == 144
    assert (a["success_signflip"], a["cost_signflip"], cal["swe"]["cost_signflip"]) == (1, 6, 4)
    assert (a["success_bootstrap"], a["cost_bootstrap"]) == (8, 12)
    assert close(100 * a["success_signflip"] / 144, 0.7, 1) and close(100 * a["cost_signflip"] / 144, 4.2, 1)
    assert close(100 * a["success_bootstrap"] / 144, 5.6, 1) and close(100 * a["cost_bootstrap"] / 144, 8.3, 1)


# -------------------------------------------------------------------------------------------- tab:repro-reward-hacking

REWARD_HACKING_ROWS = r"""
TB2 & Codex $\times$ Sol & 1 & 78.9 & 77.8 & none \\
TB2 & Codex $\times$ Luna & 1 & 72.2 & 71.1 & vs.\ Claude Code and Cursor CLI: no longer similar \\
TB4 & Pi $\times$ Sol & 1 & 41.3 & 39.7 & vs.\ Codex: similar \\
TB-Science & Claude Code $\times$ Sol & 6 & 30.0 & 21.4 & vs.\ Codex: no longer statistically detectable \\
TB-Science & Claude Code $\times$ Luna & 1 & 4.3 & 2.9 & vs.\ Codex and Pi: no longer similar at $\pm$5\%; vs.\ Cursor CLI: similar at $\pm$5\% \\
TB-Science & Cursor CLI $\times$ Kimi~K3 & 1 & 8.6 & 7.1 & vs.\ Pi: similar \\
\multicolumn{2}{@{}l}{\textit{Passes after a refused response (8 pairs)}} & 19 & -- & -- & 3 \emph{similar} verdicts change (and 1 with Cursor CLI); TB4's frontier loses Codex $\times$ Opus~5.5; median harness tax 1.33$\times$ $\to$ 1.32$\times$ (36 $\to$ 37 comparisons); no pooled test changes \\
\multicolumn{2}{@{}l}{\textit{Both groups (14 pairs)}} & 30 & -- & -- & 1 statistically detectable gap and 7 \emph{similar} verdicts change (and 4 with Cursor CLI); TB4's frontier loses Codex $\times$ Opus~5.5; median harness tax 1.33$\times$ $\to$ 1.32$\times$ (36 $\to$ 37 comparisons); no pooled test changes \\
"""


@pytest.fixture(scope="module")
def reward_hacking():
    return E.table_reward_hacking()


ARCHIVES = pytest.mark.skipif(not (E.data.TRACES or (E.data.DATA / "traces").exists()),
                              reason="Table 8's last two rows read the run archives (python fetch.py --traces)")


@ARCHIVES
def test_reward_hacking_table(reward_hacking):  # Table 8
    assert_rows("table08_reward_hacking", REWARD_HACKING_ROWS)
    # App. B.1.2: "Agents fetched benchmark material in 11 passing runs across Section 4 and Cursor CLI"
    assert sum(p["flagged"] for p in reward_hacking["pairs"]) == 11


@ARCHIVES
def test_reward_hacking_text(reward_hacking):
    """App. B.1.2: "Counting these 11 passes as failed changes one statistically detectable gap and seven similarity
    verdicts (four among the three harnesses, three with Cursor CLI)", and the bullets that follow."""
    changed = reward_hacking["changed"]
    assert sum("detectable" in v for v in changed.values()) == 1
    similar = [k for k, v in changed.items() if ("similar" in v or "similar5" in v) and "detectable" not in v]
    assert len(similar) == 7 and sum("cursor" in k for k in similar) == 3
    after = reward_hacking["comparisons"]
    before = harness_comparison.comparison("science", "sol", "cc", "codex")
    assert close_gap(before, (12.9, 2.9, 22.9))
    assert close_gap(harness_comparison.comparison("science", "sol", "cc", "codex", after), (4.3, -5.7, 14.3))
    assert not after[after.benchmark == "science"].detectable.any()
    assert reward_hacking["science_trails"] == (["sol"], [])  # Codex no longer trails the best alternative
    tb4 = harness_comparison.comparison("tb4", "sol", "codex", "pi", after)
    assert tb4.similar and close(tb4.rate1, 38.1, 1) and close(tb4.rate2, 39.7, 1)
    # "Including this comparison leaves the median harness tax at 1.33x overall and raises it from 1.32x (13
    # comparisons) to 1.43x (14) where both harnesses call the model in its provider's native API format"
    tax_before, tax_after = reward_hacking["tax"]
    assert close(np.median(tax_before), 1.33, 2) and close(np.median(tax_after), 1.33, 2)
    native_before, native_after = reward_hacking["native_tax"]
    assert len(native_before) == 13 and close(np.median(native_before), 1.32, 2)
    assert len(native_after) == 14 and close(np.median(native_after), 1.43, 2)
    # "On TB2, Claude Code and Codex with Luna are no longer similar (74.4% and 71.1%)"
    tb2 = harness_comparison.comparison("tb2", "luna", "cc", "codex", after)
    assert not tb2.similar and close(tb2.rate1, 74.4, 1) and close(tb2.rate2, 71.1, 1)
    # "Every other comparison and pooled test keeps its outcome, and every Pareto frontier keeps the same pairs."
    assert all(v[0] == v[1] and v[2] == v[3] for v in reward_hacking["pooled"].values())
    assert all(old == new for old, new in reward_hacking["frontiers"].values())


def test_outside_model_calls():
    """App. B.1.2: "Counting it as failed renders Codex and Pi with Sonnet 4.6 on TB2 no longer similar (62.2% and
    65.6%), shifting the harness tax to 35 comparisons with a median of 1.32x. No other comparison, pooled test, or
    Pareto frontier changes." """
    res = E.outside_model_calls()
    key = ("tb2", "sonnet", "codex", "pi")
    assert list(res["moved"]) == [key] and not res["moved"][key]["similar"]
    c = harness_comparison.comparison(*key, res["comparisons"])
    assert close(c.rate1, 62.2, 1) and close(c.rate2, 65.6, 1)
    assert len(res["tax"]) == 35 and close(np.median(res["tax"]), 1.32, 2)
    # "In five runs, the agent also calls a model directly outside the harness: Codex with Sonnet 4.6 across four TB2
    # runs on two tasks, and a subagent of Claude Code with Sol in one TB-Science run. ... One of these five runs passes"
    e = E.data.end_to_end()
    calls = e[e.outside_model_calls.fillna("") != ""]
    assert len(calls) == 5 and calls.score.sum() == 1
    assert calls.groupby(["benchmark", "harness", "model"]).size().to_dict() == \
        {("science", "cc", "sol"): 1, ("tb2", "codex", "sonnet"): 4}
    assert calls[calls.harness == "codex"].task.nunique() == 2


# ----------------------------------------------------------- Figure 10 and Table 20 (fig/tab:repro-task-differences)

TASK_DIFFERENCES_ROWS = r"""
SWE-bench Lite & 8 & $+$29 [$+$1, $+$52] & 0.011 & 6 / 2.6 \\
TB2 & 8 & \textbf{$+$16} [$-$14, $+$46] & 0.045 & 8 / 3.2 \\
TB2, GPT-5.6 Sol and Luna & 2 & $+$17 [$-$36, $+$68] & 0.21 & 3 / 1.0 \\
All runs & 2 & \textbf{$-$13} [$-$42, $+$16] & 0.86 & 0 / 0.7 \\
Without pypi-server & 8 & $+$1 [$-$17, $+$13] & 0.50 & 1 / 2.5 \\
Without runs that ended at the turn cap & 8 & $+$14 [$-$16, $+$46] & 0.053 & 8 / 3.2 \\
The 19 tasks that TB2.1 left unchanged & 8 & $+$35 [$-$23, $+$87] & 0.005 & 7 / 1.5 \\
Leaving out one model & 7 & $+$5 to $+$23 & 0.013--0.34 & 5--8 / 2.3--3.1 \\
Claude models only & 5 & $+$19 [$-$14, $+$53] & 0.070 & 5 / 1.9 \\
GPT-5.6 and Kimi~K3 only & 3 & $+$12 [$-$23, $+$47] & 0.23 & 3 / 1.3 \\
Harnesses using provider's native API format & 7 & $+$20 [$-$23, $+$72] & 0.11 & 3 / 1.1 \\
Opus~5.5 only & 1 & $-$9 [$-$67, $+$51] & 0.76 & 0 / 0.5 \\
Without scikit-learn-13241 & 8 & $+$17 [$-$3, $+$29] & 0.089 & 3 / 2.3 \\
Leaving out one model & 7 & $+$18 to $+$43 & 0.002--0.097 & 4--6 / 2.0--2.5 \\
Without Opus~5.5 and Kimi~K3 & 6 & $+$25 [$-$10, $+$58] & 0.050 & 5 / 1.9 \\
Claude models only & 5 & $+$9 [$-$19, $+$33] & 0.32 & 2 / 1.6 \\
GPT-5.6 and Kimi~K3 only & 3 & $+$59 [$+$18, $+$96] & 0.004 & 4 / 1.0 \\
Harnesses using provider's native API format & 7 & $+$12 [$-$13, $+$30] & 0.29 & 0 / 0.2 \\
"""


@pytest.fixture(scope="module")
def task_differences():
    return E.table_task_differences()


def test_task_differences_table(task_differences):
    assert_rows("table20_task_differences", TASK_DIFFERENCES_ROWS)


def pct(x: float) -> float:
    return 100 * x


def test_task_differences_text(task_differences):
    """App. B.1.12: "The task-by-task differences between harnesses are 16% larger than run-to-run noise would produce
    (p = 0.045 [...]). In 8 cases, a model passes a task across all three runs in one harness and in none in another,
    compared with about 3.2 expected from noise [...]. Without pypi-server, the differences exceed noise by only 0.9%
    (p = 0.50)." """
    tb2 = task_differences["tb2"]
    assert round(pct(tb2["excess"])) == 16 and close(tb2["p"], 0.045, 3)
    assert tb2["flips"] == 8 and close(tb2["flips_expected"], 3.2, 1)
    without = task_differences["tb2 without pypi-server"]
    assert close(pct(without["excess"]), 0.9, 1) and close(without["p"], 0.50, 2)
    # "On SWE-bench Lite, the excess of 29% (p = 0.011) rests on one task: without scikit-learn-13241, it falls to
    # 17.5% (p = 0.089)."
    swe, sklearn = task_differences["swe"], task_differences["swe without scikit-learn-13241"]
    assert round(pct(swe["excess"])) == 29 and close(swe["p"], 0.011, 3)
    assert close(pct(sklearn["excess"]), 17.5, 1) and close(sklearn["p"], 0.089, 3)


def test_task_differences_robustness(task_differences):
    """App. B.1.12: "On TB2, the excess remains statistically detectable on the 19 tasks that TB2.1 left unchanged (35%,
    p = 0.005) and when Haiku 4.5, Kimi K3, or Opus 5.5 is left out (p = 0.013--0.039). It is not statistically
    detectable without runs that ended at the turn cap (14%, p = 0.053), when Fable 5, Opus 4.8, Sonnet 4.6, Sol, or
    Luna is left out (p = 0.050--0.34), when each model runs only in the two harnesses that use the model provider's
    native API format (20%, p = 0.11), or for Opus 5.5 alone". Single-harness check: "Neither the four sets (-13%, 95%
    interval -42% to +16%, p = 0.86) nor the three harnesses with the same two models and tasks (17%, p = 0.21)". """
    def check(key, excess, p, digits):
        r = task_differences[key]
        assert round(pct(r["excess"])) == excess and close(r["p"], p, digits), key

    check("tb2 unchanged in TB2.1", 35, 0.005, 3)
    check("tb2 without turn cap", 14, 0.053, 3)
    check("tb2 native", 20, 0.11, 2)
    check("tb2 gpt", 17, 0.21, 2)
    check("codex sets", -13, 0.86, 2)
    assert [round(pct(x)) for x in task_differences["codex sets"]["ci95"]] == [-42, 16]
    assert task_differences["tb2 opus55"]["p"] >= 0.05
    left_out = {k.rsplit(" ", 1)[1]: v["p"] for k, v in task_differences.items() if k.startswith("tb2 leave out ")}
    detectable = {m for m, p in left_out.items() if p < 0.05}
    assert detectable == {"haiku", "kimi", "opus55"}
    assert (round(min(left_out[m] for m in detectable), 3), round(max(left_out[m] for m in detectable), 3)) == \
        (0.013, 0.039)
    rest = [p for m, p in left_out.items() if m not in detectable]
    assert (round(min(rest), 3), round(max(rest), 2)) == (0.050, 0.34)


def test_same_pair_splits(task_differences):
    """App. B.1.12 and G.3: "When we split one pair's own three runs into two groups, five of the six splits show no
    difference, but one SWE-bench Lite split shows a 19% excess (p = 0.003)." """
    splits = {k: v for k, v in task_differences.items() if " split " in k}
    assert len(splits) == 6
    flagged = [k for k, v in splits.items() if v["p"] < 0.05]
    assert len(flagged) == 1 and flagged[0].startswith("swe ")
    assert round(pct(splits[flagged[0]]["excess"])) == 19 and close(splits[flagged[0]]["p"], 0.003, 3)


def test_where_differences_sit(task_differences):
    """App. B.1.12: "one task, pypi-server, accounts for most of these differences"; "pypi-server accounts for 7 of the
    8 cases in which one harness passes all three runs and another passes none, and it is the only task whose individual
    test survives Benjamini--Hochberg correction at the 5% level across the 30 tasks. Pi is the passing harness in 5 of
    these 8 cases and never the failing one, whereas on SWE-bench Lite it is the failing harness in 5 of 6." """
    sit = E.where_differences_sit()
    assert sit["top"] == "pypi-server" and sit["top_share"] > 0.5
    assert sit["bh_survivors"] == ["pypi-server"]
    tb2, swe = E.three_vs_zero_cases("tb2"), E.three_vs_zero_cases("swe")
    assert len(tb2) == 8 and (tb2["task"] == "pypi-server").sum() == 7
    assert (tb2["passing"] == "pi").sum() == 5 and (tb2["failing"] == "pi").sum() == 0
    assert len(swe) == 6 and (swe["failing"] == "pi").sum() == 5


def test_failure_mode_counts():
    """App. B.1.12, pypi-server: "all 17 failures [...] Claude Code's 8 failures [...] Codex's 9 failures [...] all 24
    Pi runs pass"; code-from-image: "Sonnet 4.6 passed one of its three runs in Codex and all three in each other
    harness"."""
    counts = E.passes_of_three()
    failures = {h: sum(3 - counts[("tb2", "pypi-server", m, h)] for m in E.data.MODELS) for h in ("cc", "codex", "pi")}
    assert failures == {"cc": 8, "codex": 9, "pi": 0}
    assert [counts[("tb2", "code-from-image", "sonnet", h)] for h in ("cc", "codex", "pi")] == [3, 1, 3]


def test_figure(task_differences):
    E.figure_task_differences()
    assert (style.OUT / "figure10_task_differences.pdf").exists()
    labels = [round(pct(task_differences[k]["excess"])) for k in ("swe", "tb2", "tb2 gpt", "codex sets")]
    assert labels == [29, 16, 17, -13]  # panel (a)'s value labels
    # panel (b): "the four tasks discussed in the text"
    assert [task for _, task, _ in E.FIGURE_TASKS] == ["pypi-server", "code-from-image", "configure-git-webserver",
                                                       "scikit-learn__scikit-learn-13241"]
