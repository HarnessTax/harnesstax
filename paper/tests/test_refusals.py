"""Safety refusals (Section 7 and App. B.1.3): Tables 3 and 9 as printed, and the numbers that the text states.

The refused responses come from the runs' archives; the tests skip without them.
"""

import numpy as np
import pytest

from harnesstax_paper import comparison_statistics, data, harness_comparison, refusals as R, style

pytestmark = [pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                 reason="release not downloaded (python fetch.py)"),
              pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                                 reason="run archives not downloaded (python fetch.py --traces)")]


def body(name: str) -> list[str]:
    return (style.OUT / f"{name}.tex").read_text().splitlines()


TABLE3 = r"""
Claude Code & 41 & 39 & 2$^{a}$ & 7$^{b}$ \\
Codex & 46 & \hlcell 23 & 16 & 2 \\
Pi & 29 & 29 & 0 & \hlcell 1 \\
Cursor CLI & 11 & 10 & 1$^{a}$ & \hlcell 1 \\
{\footnotesize\raggedright $^{a}$Only a subagent's request was refused; the main agent went on. $^{b}$All fetched by subagents.\par}
"""

TABLE9 = r"""
SWE-bench Lite & all three & 2,160 & 1,634 & 0 & 0 & 0 (0) & 0 (0) \\
TB2 & Claude Code & 720 & 495 & 2 & 2 & 2 (0) & 0 (0) \\
TB2 & Codex & 720 & 498 & 3 & 3 & 0 (0) & 3 (3) \\
TB2 & Pi & 720 & 512 & 0 & 0 & 0 (0) & 0 (0) \\
TB2 & Cursor CLI & 270 & 218 & 1 & 1 & 0 (0) & 1 (1) \\
TB4 & Claude Code & 504 & 116 & 27 & 40 & 25 (2) & 2 (2) \\
TB4 & Codex & 504 & 130 & 25 & 148 & 14 (0) & 11 (8) \\
TB4 & Pi & 504 & 113 & 21 & 21 & 21 (2) & 0 (0) \\
TB4 & Cursor CLI & 315 & 93 & 5 & 5 & 5 (0) & 0 (0) \\
TB-Science & Claude Code & 420 & 89 & 12 & 12 & 12 (0) & 0 (0) \\
TB-Science & Codex & 420 & 83 & 18 & 95 & 9 (0) & 9 (5) \\
TB-Science & Pi & 420 & 84 & 8 & 8 & 8 (0) & 0 (0) \\
TB-Science & Cursor CLI & 490 & 154 & 5 & 5 & 5 (0) & 0 (0) \\
\textit{All} & & 8,167 & 4,219 & 127 & 340 & 101 (4) & 26 (19) \\
Claude Fable~5 & all & 1,072 & 606 & 74 & 158 & 57 (4) & 17 (10) \\
Claude Opus~5.5 & all & 1,302 & 943 & 47 & 164 & 41 (0) & 6 (6) \\
GPT-5.6 Sol & all & 1,162 & 643 & 5 & 17 & 2 (0) & 3 (3) \\
GPT-5.6 Luna & all & 1,162 & 448 & 1 & 1 & 1 (0) & 0 (0) \\
Other four models & all & 3,469 & 1,579 & 0 & 0 & 0 (0) & 0 (0) \\
"""


@pytest.fixture(scope="module")
def by_harness():
    return R.table_by_harness()


@pytest.fixture(scope="module")
def by_benchmark():
    return R.table_by_benchmark()


def test_table3(by_harness):  # Table 3 (Section 7), with its green cells and notes
    lines = body("table03_refusals_by_harness")
    for row in TABLE3.strip().splitlines():
        assert row in lines, row
    # green: the smallest share of refused runs that a refusal ends (Codex: 23 of 46) and the fewest passes that
    # fetched benchmark material (Pi and Cursor CLI)
    assert by_harness["green_ended"] == {"codex"} and by_harness["green_material"] == {"pi", "cursor"}


def test_table9(by_benchmark):  # Table 9 (App. B.1.3)
    lines = body("table09_refusals_by_benchmark")
    for row in TABLE9.strip().splitlines():
        assert row in lines, row


def test_refused_runs_end_as_the_release_says():
    """Every run that the release says a refusal ended holds a refused response in its archive (101 runs)."""
    df = R.per_run()
    assert (df[df["ended"]]["refused"] > 0).all() and df["ended"].sum() == 101


def test_codex_retries():
    # Section 7: "Across 96 refused requests that Codex retries, a retry succeeds in 72 cases"; App. B.1.3: "Across 45
    # of its 46 runs with a refusal, Codex retries 96 refused requests: a retry succeeds in 72 cases, and all six
    # attempts are refused in 22. In the 46th run (on TB2 through our Chat Completions translation), the refusal
    # appears only in our relay's record."
    r = R.codex_retries()
    assert (r["runs"], r["runs_with_errors"], r["requests"], r["went_through"], r["all_six_refused"]) == \
        (46, 45, 96, 72, 22)
    df = R.per_run()
    only_in_record = df[(df["harness"] == "codex") & (df["kinds"] == "translation record")]
    assert list(only_in_record["benchmark"]) == ["tb2"]


def test_figure1_reads_the_same_codex_passes():
    # Figure 1's light purple (harness_comparison.codex_passes_after_refusal reads only Codex's main log, so that
    # Figure 1 builds without the full scan) holds the same runs as this scan's Codex passes after a refusal.
    passes = R.passes_after_refusal()
    for bench, model in (("tb4", "fable"), ("tb4", "opus55")):
        here = passes[(passes.benchmark == bench) & (passes.model == model) & (passes.harness == "codex")]
        assert tuple(sorted(here.task)) == harness_comparison.codex_passes_after_refusal(bench, model)


def test_section7_numbers():
    n = R.text_numbers()
    # "16 Codex runs pass after a refusal, including 11 on tasks where the same model stops at a refusal in Claude Code
    # or Pi. With Fable 5 on TB4, excluding these 5 passes ..."
    assert (n["codex_passes_after"], n["codex_passes_on_tasks_stopped_elsewhere"]) == (16, 11)
    assert n["codex_fable_tb4_passes_after"] == 5
    # "Nearly all refusals come from Claude Fable 5 and Opus 5.5 (121 of the 127 runs with a refused response)"
    assert n["runs_refused"] == 127 and n["by_model"]["fable"] + n["by_model"]["opus55"] == 121


def test_appendix_b13_numbers():
    n = R.text_numbers()
    # "Claude Fable 5 (74 runs) and Opus 5.5 (47) account for 121 of the 127 runs with a refusal, while the remaining
    # six are GPT-5.6 runs blocked by OpenAI's own filters (5 Sol runs by its cyber-risk filter and 1 Luna run by its
    # usage-policy filter). Opus 4.8, Sonnet 4.6, Haiku 4.5, and Kimi K3 are never refused, and no SWE-bench Lite run
    # encounters a refusal."
    assert n["by_model"] == {"fable": 74, "opus55": 47, "sol": 5, "luna": 1}
    assert n["openai_filters"] == {"sol": {"cybersecurity": 5}, "luna": {"usage policy": 1}}
    assert n["swe_refused"] == 0
    # "on TB2, 5 of the 6 occur on feal-linear-cryptanalysis"
    assert n["tb2_refused_runs"] == 6 and n["tb2_top_task"] == {"feal-linear-cryptanalysis": 5}
    # "Only Codex, through its retry mechanism, can continue a run after the main agent's request is refused"; in the
    # other harnesses a run goes on only when a subagent's request alone is refused, as in Cursor CLI's TB2 run, which
    # "goes on to pass"
    df = R.per_run()
    went_on = df[df["went_on"]]
    assert set(went_on[went_on["main"] > 0]["harness"]) == {"codex"}
    assert (went_on[went_on["harness"] != "codex"]["subagent_only"]).all()
    cursor = went_on[went_on["harness"] == "cursor"]
    assert (list(cursor["benchmark"]), list(cursor["score"])) == (["tb2"], [1])


def test_reward_hacking_column():
    # Table 3's last column: the 11 passes that fetched benchmark material; Section 7: "Claude Code's subagents with
    # GPT-5.6 models fetch benchmark material ..., whereas the main agent never does. Seven of these 21 runs pass"
    df = R.per_run()
    material = df[df["material_pass"]]
    assert len(material) == 11
    cc = material[material["harness"] == "cc"]
    assert len(cc) == 7 and cc["material_by_subagent"].all()
    assert set(cc["model"]) == {"sol", "luna"} and set(cc["benchmark"]) == {"science"}


# ------------------------------------------------------------------------------- App. B.1.2: Table 8's last rows


@pytest.fixture(scope="module")
def sensitivity():
    return comparison_statistics.refusal_sensitivity()


def test_passes_after_refusal(sensitivity):
    # App. B.1.2: "In 19 passing runs, the run continues after a refused model response: 16 in Codex, ... and 3 in
    # Claude Code and Cursor CLI, where only a subagent's request is refused"
    passes = R.passes_after_refusal()
    assert len(passes) == 19 and passes["harness"].value_counts().to_dict() == {"codex": 16, "cc": 2, "cursor": 1}
    assert passes[passes["harness"] != "codex"]["subagent_only"].all()
    assert len(sensitivity["refusal"]["pairs"]) == 8 and len(sensitivity["both"]["pairs"]) == 14


def test_passes_after_refusal_counted_as_failed(sensitivity):
    # App. B.1.2: "Counting these 19 passes as failed changes no statistically detectable gap and no pooled test. Among
    # the three harnesses, three similarity verdicts change: with Opus 5.5, Claude Code and Codex become similar on TB2,
    # as do Codex and Pi on TB4; with Fable 5, Claude Code and Codex are no longer similar on TB2. Codex with Opus 5.5
    # leaves TB4's frontier (with Cursor CLI, TB2's frontier also gains Cursor CLI with Opus 5.5), and the median
    # harness tax shifts from 1.33x (36 comparisons) to 1.32x (37)."
    r = sensitivity["refusal"]
    main = {k: v for k, v in r["changed"].items() if "cursor" not in k}
    assert main == {("tb2", "opus55", "cc", "codex"): {"similar": True},
                    ("tb4", "opus55", "codex", "pi"): {"similar": True},
                    ("tb2", "fable", "cc", "codex"): {"similar": False}}
    assert all(v[0] == v[1] and v[2] == v[3] for v in r["pooled"].values())
    old, new = r["frontiers"][("tb4", False)]
    assert old - new == {("opus55", "codex")} and new - old == set()
    old, new = r["frontiers"][("tb2", True)]
    assert new - old == {("opus55", "cursor")}
    before, after = r["tax"]
    assert (len(before), round(float(np.median(before)), 2), len(after), round(float(np.median(after)), 2)) == \
        (36, 1.33, 37, 1.32)
    # "Codex's success rate with Fable 5 drops the most, from 42.9% to 34.9% on TB4 and from 21.4% to 15.7% on
    # TB-Science; with Opus 5.5 on TB-Science, it drops from 60.0% to 58.6%."
    rates = {(p["benchmark"], p["model"], p["harness"]): (round(p["rate"], 1), round(p["rate_failed"], 1))
             for p in r["pairs"]}
    assert rates[("tb4", "fable", "codex")] == (42.9, 34.9) and rates[("science", "fable", "codex")] == (21.4, 15.7)
    assert rates[("science", "opus55", "codex")] == (60.0, 58.6)


def test_both_groups_counted_as_failed(sensitivity):
    # App. B.1.2: "Counting all 30 flagged passes (11 benchmark-material fetches and 19 post-refusal passes) as failed
    # changes one statistically detectable gap, seven similarity verdicts among the three harnesses, and TB4's
    # frontier, with a median harness tax of 1.32x"
    r = sensitivity["both"]
    assert sum(p["flagged"] for p in r["pairs"]) == 30
    main = [v for k, v in r["changed"].items() if "cursor" not in k]
    assert sum("detectable" in v for v in main) == 1
    assert sum(("similar" in v or "similar5" in v) and "detectable" not in v for v in main) == 7
    old, new = r["frontiers"][("tb4", False)]
    assert old - new == {("opus55", "codex")}
    assert round(float(np.median(r["tax"][1])), 2) == 1.32
    tb4 = harness_comparison.comparison("tb4", "opus55", "codex", "pi", r["comparisons"])
    assert tb4.similar
