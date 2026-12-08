"""Section 7 (RQ4) and Appendix E: how runs end. The paper's printed values, at the precision it prints them.

Table rows (Tables 35, 36 and 37) are copied from the paper's LaTeX; each other test quotes the sentence it checks. The
archive-based tests read the runs' archives.
"""

import pytest

from harnesstax_paper import data, trajectory_analysis as E, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")
archives = pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                              reason="run archives not downloaded (python fetch.py --traces)")


def pct(x, digits=1):
    return round(100 * x, digits)


def rows(name):
    """The data rows of a table that the module wrote (no rules or block titles)."""
    text = (style.OUT / f"{name}.tex").read_text().splitlines()
    return [line for line in text if line.endswith("\\\\") and not line.startswith("\\multicolumn")]


def same_rows(got, expected):
    want = expected.strip("\n").splitlines()
    missing = [line for line in want if line not in got]
    assert not missing, "rows that differ from the paper:\n" + "\n".join(missing)


# ---------------------------------------------------------------------------------- release tables (no archives)


@pytest.fixture(scope="module")
def outcomes():
    return E.table_outcomes()


def test_outcomes_table(outcomes):  # Table 35
    same_rows(rows("table35_science_opus55_endings"), r"""
\quad Request-size cap & \textbf{0} & 3 & \textbf{4} \\
\quad Hung tool call & \textbf{0} & --$^{a}$ & \textbf{1} \\
\quad Wait limit & 0 & 3 & 0 \\
Refusal & 2 & 5 & 1 \\
Completed, rejected & 23 & 17 & 26 \\
Completed, passed & 45 & 42 & 38 \\
Success rate (\%) & 64.3 & 60.0 & 54.3 \\
Claude Code $-$ Pi & $+10.0$ [$-1.4$, 21.4] \\
Codex $-$ Pi & $+5.7$ [$-4.3$, 15.7] \\
Claude Code $-$ Codex & $+4.3$ [$-8.6$, 17.1] \\""")


def test_section7_limits_outside_the_model(outcomes):
    # Section 7: "Five of Pi's 70 runs with Opus 5.5 on TB-Science end at a limit outside the model, compared with none
    # of Claude Code's"; "Four hit the provider's 30 MB request-size cap"; "Codex also hits the request-size cap in 3 of
    # 70 runs (plus 3 runs ended by its wait limit)"
    c = outcomes["counts"]
    limits = ["Request-size cap", "Hung tool call", "Wait limit"]
    assert c.loc[limits, "pi"].sum() == 5 and c.loc[limits, "cc"].sum() == 0
    assert c.loc["Request-size cap", "pi"] == 4 and c.loc["Request-size cap", "codex"] == 3
    assert c.loc["Wait limit", "codex"] == 3


def test_completed_runs():  # App. E.2 ("Across the 63 tasks where both runs complete, ...")
    r = E.completed_runs()
    assert r["tasks"] == 63 and r["passes"] == {"cc": 41, "pi": 37}
    g = r["gap"]
    assert (pct(g.a), pct(g.b), pct(g.gap), pct(g.ci95[0]), pct(g.ci95[1])) == (65.1, 58.7, 6.3, -4.8, 17.5)
    assert round(r["sign_test_p"], 2) == 0.42
    assert r["wins"] == {"cc": 13, "pi": 6} and r["wins_completed"] == {"cc": 9, "pi": 5}
    assert r["cc_wins_where_pi_ends_at_a_limit"] == {"request_size_cap": 3, "deadline": 1}
    assert r["pi_wins_where_cc_refuses"] == 1
    assert r["rejected"] == {"cc": 23, "pi": 26}  # the 49 rejected runs
    assert r["wins"]["cc"] + r["wins"]["pi"] == 19  # App. E.1: the tasks where one harness passes and the other fails


def test_request_size_cap_by_model():
    # App. E.3: "Across the six models, Pi's scored TB-Science runs hit the request-size cap 24 times (Opus 5.5 4,
    # Fable 5 3, Opus 4.8 3, Sol 5, Luna 6, Kimi K3 3) and Codex's hit it 16 times (3, 2, 1, 4, 3, 3), whereas Claude
    # Code's main agent hits it only once, with Fable 5"
    t = E.request_size_cap_by_model()
    assert list(t.pi) == [4, 3, 3, 5, 6, 3] and t.pi.sum() == 24
    assert list(t.codex) == [3, 2, 1, 4, 3, 3] and t.codex.sum() == 16
    assert t.cc.sum() == 1 and t.cc["fable"] == 1


def test_cap_share_of_gap():
    r = E.cap_share_of_gap()
    assert pct(r["observed"].gap) == 10.0
    # Section 7: "Claude Code passes three of these four tasks, so the cap accounts for at most 4.3 percentage points of
    # the 10.0% gap"
    assert sum(r["fill"]["ii"].values()) == 3 and pct(r["share"]["ii"]) == 4.3
    # App. E.3: "Scoring each crashed run as Pi's pass rate on tasks with matching Claude Code outcomes, or as Claude
    # Code's outcome on the same task, narrows the +10.0% gap by 3.7--4.3% (to +5.7% [-5.7, 17.1] under the latter).
    # Crediting every crashed run as a pass narrows it by 5.7%."
    assert (pct(r["share"]["i"]), pct(r["share"]["ii"]), pct(r["share"]["upper"])) == (3.7, 4.3, 5.7)
    g = r["left"]["ii"]
    assert (pct(g.gap), pct(g.ci95[0]), pct(g.ci95[1])) == (5.7, -5.7, 17.1)
    # App. E.3: "Counting it [the duan-thesis run, which passes all nine verifier tests] as a pass would narrow the gap
    # to +8.6% [-2.9, 20.0]"
    g = r["left"]["iii"]
    assert (pct(g.gap), pct(g.ci95[0]), pct(g.ci95[1])) == (8.6, -2.9, 20.0)


def test_section7_benchmark_material():
    # Section 7: "Seven of these 21 runs pass ...; counting them as failed lowers the tasks it solves from 21 to 15 with
    # Sol (Pi solves 14) and from 3 to 2 with Luna"; App. E.5: "including 6 of Claude Code's 21 Sol passes"
    n = E.text_numbers()
    s = n["solved_as_graded_and_without_material"]
    assert s[("sol", "cc")] == (21, 15) and s[("sol", "pi")] == (14, 14) and s[("luna", "cc")] == (3, 2)
    assert n["cc_gpt_passes_with_material"] == 7


@pytest.mark.xfail(strict=True, reason="the release flags 10 Sol runs and 3 Luna runs (all 7 passes among them); the "
                                       "paper counts the runs of a later scan of the archives, which the release's "
                                       "flags do not carry for failed runs")
def test_section7_runs_with_material():
    # Section 7: "Claude Code's subagents with GPT-5.6 models fetch benchmark material in 21 TB-Science runs"; App. E.5:
    # "in 12 Sol runs" and, with Luna, "in 9 runs"
    assert E.text_numbers()["cc_gpt_runs_with_material"] == {"sol": 12, "luna": 9}


def test_section7_pypi_server():
    # Section 7: "Claude Code and Codex stop any server started through their background tools when the agent
    # finishes, which fails 17 of their 48 runs, whereas all 24 Pi runs pass"
    assert E.text_numbers()["pypi_server"] == dict(cc_codex_failed=17, cc_codex_runs=48, pi_passed=24, pi_runs=24)


# ------------------------------------------------------------------------------------- request sizes (archives)


@pytest.fixture(scope="module")
def sizes():
    return E.request_sizes()


@archives
def test_crashes_table(sizes):  # Table 36
    E.table_crashes(sizes)
    same_rows(rows("table36_request_size_crashes"), r"""
supraglacial-lake-classification & 71K & 21 & 30.25 & 10.83 & -- & -- & 0/6 \\
cell-lineage-reconstruction & 124K & 18 & 30.69 & 6.40 & -- & -- & 0/4 \\
ankle-mri-findings & 150K & 71 & 30.43 & 26.68 & -- & -- & 1/5 \\""")


@archives
@pytest.mark.xfail(strict=True, reason="the paper ran the compaction estimate on 40 evenly spaced calls of the run, "
                                       "where compaction fires late; on every call it fires earlier and gives 13.81 MB")
def test_crashes_table_duan_thesis(sizes):  # Table 36
    E.table_crashes(sizes)
    same_rows(rows("table36_request_size_crashes"), r"duan-thesis & 549K & 97 & 30.69 & 27.17 & 14.98 & 16.47 & 9/9 \\")


@archives
def test_crashes_duan_thesis_except_compaction_at_167k(sizes):  # Table 36, the columns that match
    r = sizes["crashes"].set_index("task").loc["duan-thesis"]
    assert (round(r.context / 1000), r.images) == (549, 97)
    assert (round(r.request / 1e6, 2), round(r.reencoded / 1e6, 2)) == (30.69, 27.17)
    assert round(r.window_200k / 1e6, 2) == 16.47 and r.tests == (9, 9)


@archives
def test_request_sizes(sizes):  # App. E.3 and Section 7
    c = sizes["crashes"].set_index("task")
    assert (round(c.request.min() / 1e6, 2), round(c.request.max() / 1e6, 2)) == (30.25, 30.69)
    assert round(sizes["pi_largest_ok_request"] / 1e6, 2) == 29.46
    assert (pct(c.image_share.min(), 0), pct(c.image_share.max(), 1)) == (95, 99.5)  # images 95-99.5% of the bytes
    assert (c.images == c.images_before + 1).all()  # each fatal turn appends one image
    assert (round(c.added.min() / 1e6, 1), round(c.added.max() / 1e6, 1)) == (1.0, 2.8)
    assert (round(c.before.min() / 1e6, 1), round(c.before.max() / 1e6, 1)) == (27.9, 29.5)
    assert (c.context < E.PI_200K_COMPACT).sum() == 3 and round(c.context.min() / 1000) == 71
    assert round(c.loc[c.context < E.PI_200K_COMPACT].context.max() / 1000) == 150
    assert round(sizes["cc_largest_request"] / 1e6, 2) == 28.06 and pct(sizes["cc_largest_request"] / E.CAP) == 93.5
    assert sizes["cc_largest_request_images"] == 49
    assert round(sizes["cc_most_image_bytes"] / 1e6) == 146
    assert round(sizes["cc_median_mean_image"] / 1e3) == 256 and round(sizes["pi_median_mean_image"] / 1e3) == 329
    assert round(sizes["pi_largest_image"] / 1e6, 1) == 3.5 and round(sizes["cc_largest_image"] / 1e6, 1) == 0.7
    assert (c.images_to_cap.min(), c.images_to_cap.max()) == (59, 108)  # Claude Code-sized images reach the cap
    assert (c.cc_images.min(), c.cc_images.max()) == (156, 437) and (c.cc_images > c.images_to_cap).all()
    # Section 7: Pi crashes after 18 images on cell-lineage-reconstruction; Claude Code reads 437 images and passes
    assert c.loc["cell-lineage-reconstruction", "images"] == 18
    assert sizes["cc_images_read"]["cell-lineage-reconstruction"] == 437


@archives
def test_codex_images():  # App. E.3: Sol asks for full detail in 70% of image calls; median image 0.49 MB
    r = E.codex_images()
    assert pct(r["original"], 0) == 70 and round(r["median_image"] / 1e6, 2) == 0.49


# ------------------------------------------------------------------------------------ hung commands and timeouts


@archives
def test_hung_commands():  # App. E.4 and Section 7
    r = E.hung_commands()
    assert [round(h["hours"], 1) for h in r["opus55_hung"]] == [7.5]  # one Pi run, held 7.5 h until the deadline
    hours = sorted(o["hours"] for o in r["onsets"])
    calls = [o["model_calls"] for o in r["onsets"]]
    assert len(hours) == 5 and round(hours[-1], 1) == 1.9 and sum(h * 60 <= 32 for h in hours) == 3
    assert (min(calls), max(calls)) == (16, 159) and all(8 - h > 6 for h in hours)
    assert r["fable_pi_hung"] == 3 and r["fable_pi_hung_in_wait_loop"] == 1
    assert r["fable_cc_wait_loops"] == 5 and r["fable_cc_wait_loops_returned"] == 2


@archives
def test_tool_timeouts():  # App. E.4
    r = E.tool_timeouts()
    assert r["cc_calls_at_10_min"] == 32 and r["cc_runs_with_calls_at_10_min"] == 20
    assert r["cc_timeout_settings"] == 3841 and pct(r["cc_timeout_raised"], 0) == 94
    assert pct(r["shell_timeout_runs"]["cc"], 0) == 79 and pct(r["shell_timeout_runs"]["pi"], 0) == 72
    assert r["sol_pi_runs_with_bash"] == r["sol_pi_runs_setting_timeout"] == 70
    assert (r["fable_pi_runs_setting_timeout"], r["fable_pi_runs_with_bash"]) == (22, 67)


@archives
def test_subagent_prompts():  # App. E.5 and Section 7
    r = E.subagent_prompts()
    assert r["runs_with_subagents"] == r["runs"] == 70
    assert (r["median_subagents"], r["max_subagents"]) == (9, 138)
    assert r["prompts"] == 484 and pct(r["restated"], 0) == 24 and r["runs_never_restating"] == 33
    assert (r["web_subagents"], r["web"]) == (840, 846)


# ----------------------------------------------------------------------------------------------- TB4 (archives)


@pytest.fixture(scope="module")
def tb4_runs():
    return E.tb4()


WITHHELD = ("the Codex run with Opus 4.8 on live-database-cutover is withheld from the release (no ending, no archive, "
            "no per-call records); the paper counts it as ended by the model and includes its run time")


@archives
@pytest.mark.parametrize("row", [
    r"Opus~4.8 & Pi & 59 & 0 & 2 & 2 & 7 & 11.9 & 0.50 \\",
    r" & Claude Code & 60 & 1 & 2 & 0 & 13 & 21.7 & 0.98 \\",
    pytest.param(r" & Codex & 56 & 0 & 3 & 4 & 18 & 30.4 & 1.31 \\",
                 marks=pytest.mark.xfail(strict=True, reason=WITHHELD)),
])
def test_tb4_table(tb4_runs, row):  # Table 37
    E.table_tb4(tb4_runs)
    same_rows(rows("table37_tb4_opus48_endings"), row)


@archives
def test_tb4_table_codex_without_the_withheld_run(tb4_runs):  # Table 37, Codex: what the release gives
    t = E.table_tb4(tb4_runs).set_index("harness").loc["codex"]
    assert (t.ended, t.output, t.other, t.error, t.passed) == (55, 0, 3, 4, 18)  # the paper: 56 ended by the model
    assert (tb4_runs[tb4_runs.harness == "codex"].column.isna().sum(), round(t.hours, 2)) == (1, 1.30)


@pytest.fixture(scope="module")
def tb4_bullets(tb4_runs):
    return E.tb4_runs(tb4_runs)


@archives
def test_tb4_output_limits(tb4_bullets):
    # App. E.6: "With Opus 4.8, however, no run in Pi or Codex ends at an output limit." Claude Code: "After three
    # consecutive resumes, the next truncated response ends the run with an API error, which stops one Claude Code run."
    assert tb4_bullets["output_limit"] == {"cc": 1, "codex": 0, "pi": 0}
    assert tb4_bullets["cc_ended_at_output_limit"] == 1


@archives
def test_tb4_task_lists(tb4_bullets):
    # App. E.6: "Claude Code invokes them in 55 of 60 completed Opus 4.8 runs"
    assert tb4_bullets["cc_task_lists"] == dict(runs=60, using=55)


@archives
@pytest.mark.parametrize("other, ratio, fewer, tasks", [
    ("cc", 0.63, 47, 57),
    pytest.param("codex", 0.43, 50, 53, marks=pytest.mark.xfail(
        strict=True, reason=WITHHELD + "; without it the release pairs 52 tasks: 0.44x, fewer on 49")),
])
def test_tb4_paired_calls(tb4_bullets, other, ratio, fewer, tasks):
    # App. E.6: "Pi with Opus 4.8 makes 0.63x Claude Code's model calls on the same tasks (fewer on 47 of 57 tasks) and
    # 0.43x Codex's (fewer on 50 of 53)"
    r = tb4_bullets["paired_calls"][other]
    assert (round(r["ratio"], 2), r["fewer"], r["tasks"]) == (ratio, fewer, tasks)


@archives
def test_tb4_paired_calls_codex_without_the_withheld_run(tb4_bullets):  # App. E.6, Codex: what the release gives
    r = tb4_bullets["paired_calls"]["codex"]
    assert (round(r["ratio"], 2), r["fewer"], r["tasks"]) == (0.44, 49, 52)
