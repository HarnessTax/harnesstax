"""Appendix A (the dataset: Tables 4 and 5, Figure 8) and Appendix G (run conditions, prices, output limits, turn caps
and failure scoring: Tables 40 and 41): the paper's printed values."""

import pytest

from harnesstax_paper import data, dataset, style

pytestmark = pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(),
                                reason="release not downloaded (python fetch.py)")
archives = pytest.mark.skipif(not (data.TRACES or (data.DATA / "traces").exists()),
                              reason="run archives not downloaded (python fetch.py --traces)")


def tex_rows(name):
    """The data rows of a table that the module wrote (no rules or headers)."""
    lines = (style.OUT / f"{name}.tex").read_text().splitlines()
    return [line for line in lines if line.endswith("\\\\") and not line.startswith(("\\textbf", " & "))]


# Table 4 (tab:repro-dataset), as printed: tasks, models, runs, recorded cost (USD), and the runs with per-call records:
# runs, model calls, tokens (billions)
TABLE4 = r"""
SWE-bench Lite & 30 & 8 & 2,160 & 1,197.29 & 2,160 & 64,811 & 2.25 \\
TB2 & 30 & 8 & 2,160 & 1,404.90 & 2,160 & 46,870 & 1.78 \\
TB4 & 63 & 8 & 1,512 & 16,645.29 & 1,504 & 196,118 & 22.69 \\
TB-Science & 70 & 6 & 1,260 & 30,363.00 & 1,242 & 293,457 & 37.31 \\
Section~\ref{sec:study-design}, all four benchmarks & & & 7,092 & 49,610.48 & 7,066 & 601,256 & 64.04 \\
Cursor CLI (Appendix~\ref{app:cursor}) & 30--70 & 5 & 1,075 & 13,002.83 & -- & -- & -- \\
Codex controlled studies (Section~\ref{sec:components}) & 15--30 & 2 & 3,480$^{a}$ & 4,652.08 & 3,478 & 202,851 & 11.76 \\
Codex subagents, TB-Science (Section~\ref{sec:execution-interventions}) & 15 & 1 & 75$^{a}$ & 5,792.37 & 75 & 129,818 & 8.15 \\
Claude Code compaction (Section~\ref{sec:compaction}) & 15 & 1 & 165 & 2,952.63 & 165 & 23,158 & 2.59 \\
All runs & & & 11,887 & 76,010.38 & 10,784 & 957,083 & 86.54 \\
""".strip().splitlines()


def test_table4():
    df = dataset.table_dataset()
    assert tex_rows("table04_dataset") == TABLE4
    # caption: "Section 3's runs equal tasks x runs per task x pairs (Table 1), split evenly across the three harnesses"
    e = data.end_to_end()
    pairs = e.groupby("benchmark").model.nunique() * e.harness.nunique()
    per_task = {"swe": 3, "tb2": 3, "tb4": 1, "science": 1}  # Table 1's runs per task
    assert sum(e[e.benchmark == b].task.nunique() * per_task[b] * pairs[b] for b in data.BENCHMARKS) == \
        df.loc["Section 3", "runs"] == 7092
    assert set(e.harness.value_counts()) == {7092 // 3}


# Table 5 (tab:repro-workloads), as printed: benchmark, task set, tasks x runs, selection criteria and environment
TABLE5 = r"""
SWE-bench Lite & 30-task sample, seed 42 & $30\times3$ & A random sample, stratified by repository. The agent has no network access, and hosted web tools are disabled. One task (\texttt{psf\_\_requests-1963}) needs the network for its tests, so its runs are graded with network access. \\
TB2 & dataset \texttt{c6fc2e23\ldots} & $30\times3$ & A random sample (seed 42) of 25 tasks, plus five drawn by a fixed rule in place of four tasks that Fable~5 refuses in at least one harness and one whose verifier repeatedly times out. Task containers have internet access. \\
TB4 & CPU task set \texttt{e950d473\ldots} & $63\times1$ & All 63 tasks of the CPU task set, one scored run per task and pair. \\
TB-Science & dataset \texttt{91531bf5\ldots} & $70\times1$ & All 70 tasks across six models (excluding Sonnet~4.6 and Haiku~4.5; Appendix~\ref{app:failures}). \\
""".strip().splitlines()


def test_table5():
    df = dataset.table_workloads()
    assert tex_rows("table05_benchmarks") == TABLE5
    assert {b: (r.tasks, r.runs_per_task, r.models) for b, r in df.iterrows()} == \
        {"swe": (30, 3, 8), "tb2": (30, 3, 8), "tb4": (63, 1, 8), "science": (70, 1, 6)}


def test_weakest_models_on_tb4():
    # App. A: Sonnet 4.6 and Haiku 4.5 "are our two weakest models on TB4 (at most 3.2% success rate in any harness)"
    best = dataset.weakest_on_tb4()
    assert round(best["sonnet"], 1) == 3.2 and best["haiku"] < best["sonnet"]


@archives
def test_run_lengths():
    # App. A: "A median run takes about two minutes on SWE-bench Lite, four minutes on TB2, half an hour on TB4, and two
    # hours on TB-Science (Figure 8). The longest runs on TB4 and TB-Science take more than eight hours."
    n = dataset.run_lengths()
    med = n["median_minutes"]
    assert round(med["swe"]) == 2 and round(med["tb2"]) == 4
    assert 25 <= med["tb4"] <= 35 and round(med["science"] / 60) == 2
    assert n["longest_hours"]["tb4"] > 8 and n["longest_hours"]["science"] > 8
    q = dataset.figure_durations()
    # Figure 8 times every end-to-end run but three on TB4: two whose archives hold no outcome file, and the run
    # published as a row only
    assert q.runs.sum() == 7089
    assert dict(q.runs.groupby(level=0).sum()) == {"science": 1260, "swe": 2160, "tb2": 2160, "tb4": 1509}


# Table 40 (tab:repro-runs), as printed: rows and notes
RUN_CONDITIONS = r"""
Claude Code & API gateway & 2.1.224$^{a}$ & 100 & 6 & 92--97 \\
Codex & API gateway & 0.146.0 & none & -- & 94--96 \\
Pi & API gateway & 0.85.1 & 100 & 7 & 79--97 \\
Claude Code & Subscription$^{b}$ & 2.1.224$^{a}$ & 100 & 7 & 90--98 \\
Codex & API gateway$^{c}$ & 0.146.0 & 100$^{d}$ & 5 & 89--97 \\
Pi & Subscription$^{e}$ & 0.73.1$^{f}$ & none$^{g}$ & 0 & 88--95 \\
Claude Code & API gateway & 2.1.224$^{a}$ & none & -- & 91--98 \\
Codex & API gateway & 0.146.0 & none & -- & 92--98 \\
Pi & API gateway & 0.85.1 & none & -- & 93--98 \\
Claude Code & API gateway & 2.1.280 & none & -- & 93--97 \\
Codex & API gateway & 0.146.0 & none & -- & 96--99 \\
Pi & API gateway & 0.85.1 & none & -- & 91--98 \\
""".strip().splitlines()
RUN_CONDITION_NOTES = (
    r"{\raggedright $^{a}$2.1.280 with Opus~5.5. $^{b}$API gateway with Opus~5.5, GPT-5.6 Sol, GPT-5.6 Luna, and "
    r"Kimi~K3. $^{c}$Subscription with GPT-5.6 Sol and GPT-5.6 Luna. $^{d}$No turn cap with Opus~5.5, GPT-5.6 Sol, "
    r"and GPT-5.6 Luna. $^{e}$API gateway with Opus~5.5 and Kimi~K3. $^{f}$0.85.1 with Opus~5.5. $^{g}$A cap of 100 "
    r"with Opus~5.5.\par}")


def test_table40():
    dataset.table_run_conditions()
    tex = (style.OUT / "table40_run_conditions.tex").read_text().splitlines()
    assert [line for line in tex if line.startswith(("Claude Code &", "Codex &", "Pi &"))] == RUN_CONDITIONS
    assert tex[-1] == RUN_CONDITION_NOTES


# Table 41 (tab:repro-models-prices): requested id, fresh input, cache read, cache write, output (USD per million
# tokens)
PRICES = {
    "fable": ("claude-fable-5", 10.00, 1.00, 12.50, 50.00),
    "opus55": ("claude-opus-5-5", 4.00, 0.20, 5.00, 20.00),
    "opus48": ("claude-opus-4-8", 5.00, 0.50, 6.25, 25.00),
    "sonnet": ("claude-sonnet-4-6", 3.00, 0.30, 3.75, 15.00),
    "haiku": ("claude-haiku-4-5-20251001", 1.00, 0.10, 1.25, 5.00),
    "sol": ("gpt-5.6-sol", 4.00, 0.40, 5.00, 20.00),
    "luna": ("gpt-5.6-luna", 0.20, 0.02, 0.25, 1.20),
    "kimi": ("kimi-k3", 3.00, 0.30, 3.75, 15.00),
}


def test_table41():
    df = dataset.table_prices()
    for m, (model_id, fresh, read, write, output) in PRICES.items():
        r = df.loc[m]
        assert (r.model_id, round(r.fresh, 2), round(r.read, 2), round(r.write, 2), round(r.output, 2)) == \
            (model_id, fresh, read, write, output), m
    # caption: "The cheapest model, GPT-5.6 Luna, costs a fiftieth of the most expensive, Claude Fable 5, per input
    # token."
    assert df.fresh.idxmin() == "luna" and df.fresh.idxmax() == "fable"
    assert df.fresh.max() / df.fresh.min() == pytest.approx(50)


def test_gateway_and_caching_numbers():
    n = dataset.run_condition_numbers()
    # Table 39 (tab:run-conditions), Codex's web tools: disabled "in the 549 TB2 runs through the API gateway"
    assert n["tb2_codex_gateway_runs"] == 549
    # App. G.1, access on TB2: "Codex with GPT-5.6 uses the gateway in 9 of its 180 TB2 runs."
    assert (n["tb2_codex_gpt_gateway_runs"], n["tb2_codex_gpt_runs"]) == (9, 180)
    # App. G.1, runs without prompt caching: "Two SWE-bench Lite runs of Codex with Haiku 4.5 receive no cache-read
    # discount ... They raise Codex's mean SWE-bench Lite cost per run with Haiku 4.5 by about 11%. One TB2 run of Codex
    # with Fable 5 (constraints-scheduling) also reads no cache."
    assert n["swe_codex_no_cache_runs"] == {"haiku": 2}
    assert {m: round(v) for m, v in n["swe_codex_cost_raise_pct"].items()} == {"haiku": 11}
    assert n["other_codex_no_cache_runs"] == [("tb2", "fable", "constraints-scheduling")]
    # Section 3: "we also price each recorded model call across 7,066 runs (per-call records)"
    assert n["percall_runs"] == 7066


def test_output_limits():
    o = dataset.output_limits()
    # App. G.1, relay output limits on TB4: Codex's longest response with Kimi K3 "reaches 59,584 output tokens"; "Only
    # Sonnet 4.6 reaches the 128,000-token limit, in 23 responses across 8 runs, and no response with Haiku 4.5 reaches
    # 32,000."
    assert o["tb4_codex_longest"]["kimi"] == 59584
    assert o["tb4_codex_at_128k"] == {"sonnet": (23, 8)}
    assert o["tb4_codex_longest"]["haiku"] < 32_000
    # App. G.1, reasoning effort and output limits: "On TB4, this cap truncates at least one response in 40 Claude Code
    # runs with Sonnet 4.6, 12 with Kimi K3, 6 with Fable 5, and at most 4 with any other model."
    cc = o["tb4_claude_code_runs_at_cap"]
    assert (cc["sonnet"], cc["kimi"], cc["fable"]) == (40, 12, 6)
    assert max(v for m, v in cc.items() if m not in ("sonnet", "kimi", "fable")) == 4
    # "On TB2, Codex's Claude responses through Chat Completions stop at 32K tokens (2 with Opus 4.8 and 10 with
    # Sonnet 4.6)"
    assert o["tb2_codex_at_32k"] == {"opus48": 2, "sonnet": 10}


def test_turn_caps():
    t = dataset.turn_caps()
    # App. G.1: "The cap ends 13 runs on SWE-bench Lite (6 of 720 in Claude Code, 7 of 720 in Pi) and 12 on TB2 (7 in
    # Claude Code, 5 in Codex), or about 1% of the runs subject to it"
    assert t["hits"] == {("swe", "cc"): 6, ("swe", "pi"): 7, ("tb2", "cc"): 7, ("tb2", "codex"): 5}
    assert round(t["share_pct"]) == 1
    # "On SWE-bench Lite, 8 of the 13 capped runs still pass ..., whereas on TB2 all 12 fail."
    assert t["passes"] == {"swe": 8, "tb2": 0}


def test_failed_runs():
    # App. G.4: "9 scored TB-Science runs that pass the verifier count as failures: 4 ended by the deadline, 4 refusals,
    # and 1 request-size crash"; "In 24 of the 1,260 task-pair combinations, the scored run ends when a model response
    # exceeds the harness's wait limit or the API gateway's 20-minute limit on one streamed response"
    f = dataset.failure_numbers()
    assert f["counted_as_failed"] == {"deadline": 4, "refusal": 4, "request_size_cap": 1}
    assert (f["wait_limit"], f["combinations"]) == (24, 1260)
