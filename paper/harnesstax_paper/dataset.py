"""Appendix A (the dataset) and Appendix G (run conditions, token prices and failure scoring).

- Table 4: every scored run, its recorded cost and its per-call records, by row of the table.
- Table 5: the tasks of each benchmark, how they were chosen, and the scored runs per task.
- Figure 8: wall-clock time per run.
- Table 40: the run conditions of each harness on each benchmark.
- Table 41: the requested model ids and the fixed token prices.
- The numbers that the text of both appendices states (weakest_on_tb4, run_lengths, run_condition_numbers,
  turn_caps, failure_numbers).
"""

from __future__ import annotations

import json
from datetime import datetime
from email.utils import parsedate_to_datetime
from functools import cache

import pandas as pd

from . import data, style

ROWS = {  # Table 4's rows, in order: the release's name for each row (its `paper_table_row` column) and the paper's label
    "SWE-bench Lite": "SWE-bench Lite",
    "TB2": "TB2",
    "TB4": "TB4",
    "TB-Science": "TB-Science",
    "Cursor CLI": r"Cursor CLI (Appendix~\ref{app:cursor})",
    "Codex controlled studies": r"Codex controlled studies (Section~\ref{sec:components})",
    "Codex subagents, TB-Science": r"Codex subagents, TB-Science (Section~\ref{sec:execution-interventions})",
    "Claude Code compaction": r"Claude Code compaction (Section~\ref{sec:compaction})",
}
END_TO_END_ROWS = ("SWE-bench Lite", "TB2", "TB4", "TB-Science")
CONTROL_ROWS = ("Codex controlled studies", "Codex subagents, TB-Science")  # each Codex variant with its paired control runs
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def thousands(x) -> str:
    return f"{x:,}"


# ----------------------------------------------------------------------------------------------------------- Table 4


@cache
def percall_counts() -> pd.DataFrame:
    """Logged model calls and tokens (input, cached included, plus output) of each run's per-call record.

    Keyed by the per-call file that the runs table names (`percall_file`) and the run. A call that stands for usage the
    harness reported only in its final record is not a logged call (the release's verify_release.py, same rule).
    """
    rows = []
    for bench in ("swe", "tb2", "tb4"):
        for rec in data.percall_calls(bench):
            logged = [c for c in rec["calls"] if "derived_from_final_usage" not in (c.get("flags") or [])]
            rows.append(("percall/end_to_end_runs.csv", rec["run_key"], len(logged),
                         sum(c["P"] + c["O"] for c in logged)))
    summaries = {  # the columns that Table 4 counts, as the release's verify_release.py reads them
        "tb_science_runs.csv": ("calls_tb4", ["pc_tb4_fresh_input", "pc_tb4_cache_write", "pc_tb4_cache_read",
                                              "pc_tb4_output"]),
        "control_runs.csv": ("calls", ["input_tokens", "output_tokens"]),
        "compaction_runs.csv": ("calls", ["pc_input", "pc_cache_write", "pc_cache_read", "pc_output"]),
    }
    for name, (calls, tokens) in summaries.items():
        df = data.percall(name)
        for key, n, tok in zip(df.run_key, df[calls].fillna(0), df[tokens].fillna(0).sum(axis=1)):
            rows.append((f"percall/{name}", key, int(n), int(tok)))
    return pd.DataFrame(rows, columns=["percall_file", "run_key", "calls", "tokens"])


def _task_range(runs: pd.DataFrame) -> str:
    counts = runs.groupby(["study", "benchmark"]).task.nunique()
    lo, hi = counts.min(), counts.max()
    return str(lo) if lo == hi else f"{lo}--{hi}"


def table_dataset() -> pd.DataFrame:
    """Table 4 (tab:repro-dataset): runs, recorded cost and per-call records by row, for the end-to-end study of
    Section 3 (all four benchmarks) and for all runs."""
    runs = data.runs()
    counts = percall_counts()
    with_records = runs[runs.percall_file != ""].merge(counts, on=["percall_file", "run_key"], how="left")
    assert with_records.calls.notna().all(), "every run that names a per-call file has a record there"

    def summarize(sel: pd.Series) -> dict:
        r, pc = runs[sel], with_records[with_records.run_key.isin(runs.run_key[sel])]
        return dict(tasks=_task_range(r), models=r.model.nunique(), runs=len(r), cost=r.cost_usd.sum(),
                    percall_runs=len(pc), calls=int(pc.calls.sum()), tokens=pc.tokens.sum() / 1e9)

    rows = {row: summarize(runs.paper_table_row == row) for row in ROWS}
    rows["Section 3"] = summarize(runs.paper_table_row.isin(END_TO_END_ROWS))
    rows["All runs"] = summarize(runs.paper_table_row != "")
    df = pd.DataFrame.from_dict(rows, orient="index")
    style.write_table("table04_dataset", _dataset_tex(df))
    return df


def _dataset_tex(df: pd.DataFrame) -> str:
    def line(label, r, tasks=True):
        runs = thousands(r.runs) + ("$^{a}$" if label in CONTROL_ROWS else "")
        cells = [r.tasks, str(r.models)] if tasks else ["", ""]
        if r.percall_runs:
            percall = [thousands(r.percall_runs), thousands(r.calls), f"{r.tokens:.2f}"]
        else:
            percall = ["--"] * 3
        values = [*cells, runs, f"{r.cost:,.2f}", *percall]
        return ROWS.get(label, label) + "".join(f" & {v}" if v else " &" for v in values) + r" \\"

    head = [
        r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
        r" & & & & & \multicolumn{3}{c@{}}{\textbf{Runs with per-call records}} \\", r"\cmidrule(l){6-8}",
        r"\textbf{Benchmark} & \textbf{Tasks} & \textbf{Models} & \textbf{Runs} & "
        r"\begin{tabular}[b]{@{}c@{}}\textbf{Recorded}\\\textbf{cost (USD)}\end{tabular} & \textbf{Runs} & "
        r"\textbf{Model calls} & \begin{tabular}[b]{@{}c@{}}\textbf{Tokens}\\\textbf{(billions)}\end{tabular} \\",
        r"\midrule",
    ]
    body = [line(row, df.loc[row]) for row in END_TO_END_ROWS]
    body += [r"\midrule", line(r"Section~\ref{sec:study-design}, all four benchmarks", df.loc["Section 3"], False)]
    body += [line(row, df.loc[row]) for row in ROWS if row not in END_TO_END_ROWS]
    body += [r"\midrule", line("All runs", df.loc["All runs"], False)]
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}"]) + "\n"


# ----------------------------------------------------------------------------------------------------------- Table 5

WORKLOADS = {  # the task set and how its tasks were chosen, as the paper describes them
    "swe": ("30-task sample, seed 42",
            r"A random sample, stratified by repository. The agent has no network access, and hosted web tools are "
            r"disabled. One task (\texttt{psf\_\_requests-1963}) needs the network for its tests, so its runs are "
            r"graded with network access."),
    "tb2": (r"dataset \texttt{c6fc2e23\ldots}",
            "A random sample (seed 42) of 25 tasks, plus five drawn by a fixed rule in place of four tasks that "
            "Fable~5 refuses in at least one harness and one whose verifier repeatedly times out. Task containers have "
            "internet access."),
    "tb4": (r"CPU task set \texttt{e950d473\ldots}",
            "All {tasks} tasks of the CPU task set, one scored run per task and pair."),
    "science": (r"dataset \texttt{91531bf5\ldots}",
                r"All {tasks} tasks across {models} models (excluding {left_out}; Appendix~\ref{app:failures})."),
}


def table_workloads() -> pd.DataFrame:
    """Table 5 (tab:repro-workloads): each benchmark's tasks and scored runs per task and pair, with how the tasks
    were chosen. The counts come from the runs; the rest is the paper's description of each task set."""
    e = data.end_to_end()
    per_pair = e.groupby(["benchmark", "model", "harness", "task"]).size()
    rows = {}
    for bench in data.BENCHMARKS:
        runs_per_task = per_pair[bench].unique()
        assert len(runs_per_task) == 1, "every pair runs each task equally often"
        sub = e[e.benchmark == bench]
        models = [m for m in data.MODELS if m in set(sub.model)]
        rows[bench] = dict(tasks=sub.task.nunique(), runs_per_task=int(runs_per_task[0]), models=len(models),
                           left_out=[m for m in data.MODELS if m not in models])
    df = pd.DataFrame.from_dict(rows, orient="index")
    lines = [r"\begin{tabularx}{\textwidth}{@{}l l c >{\raggedright\arraybackslash}X@{}}", r"\toprule",
             r"\textbf{Benchmark} & \textbf{Task set} & \textbf{Tasks $\times$ runs} & "
             r"\textbf{Selection criteria and environment} \\",
             r"\midrule"]
    for bench, r in df.iterrows():
        task_set, how = WORKLOADS[bench]
        how = (how.replace("{tasks}", str(r.tasks)).replace("{models}", NUMBER_WORDS[r.models])
               .replace("{left_out}", _join([data.short_name(m) for m in r.left_out]) if r.left_out else ""))
        lines.append(f"{data.BENCHMARKS[bench]} & {task_set} & ${r.tasks}\\times{r.runs_per_task}$ & {how} \\\\")
    style.write_table("table05_benchmarks", "\n".join(lines + [r"\bottomrule", r"\end{tabularx}"]) + "\n")
    return df


# ---------------------------------------------------------------------------------------------- Figure 8: run length


def _iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def _trial_seconds(files: dict[str, bytes]) -> float | None:
    """Harbor's trial, from setup to verification, from its result record (result.json, or verifier/result.raw)."""
    for name in ("result.json", "verifier/result.raw"):
        if name in files:
            d = json.loads(files[name])
            if d.get("started_at") and d.get("finished_at"):
                return _iso(d["finished_at"]) - _iso(d["started_at"])
    return None


def _jsonl(raw: bytes):
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _session_seconds(harness: str, files: dict[str, bytes]) -> float | None:
    """The agent session of a SWE-bench Lite run: from the harness's own start record to its last output.

    The release keeps no record of the moment the harness wrote its last output, so the end is the last model response
    that the gateway relayed (its Date header, in whole seconds) or, in Pi, the last message's own time stamp if later.
    Claude Code times its session itself: a run with one result event takes that event's duration; a run that Claude
    Code resumes (several result events) spans its gateway responses.
    """
    out = list(_jsonl(files.get("agent/stdout.raw", b"")))
    receipts = list(_jsonl(files.get("gateway/receipts.jsonl", b"")))
    dates, turn_starts = [], []
    for r in receipts:
        if not (r.get("route") or {}).get("inference_request"):
            continue
        headers = dict(r.get("response_headers") or [])
        if "date" in headers:
            dates.append(parsedate_to_datetime(headers["date"]).timestamp())
        meta = dict(r.get("request_headers") or []).get("x-codex-turn-metadata")
        if meta:
            turn_starts.append(json.loads(meta)["turn_started_at_unix_ms"] / 1000)
    if harness == "cc":
        results = [o for o in out if o.get("type") == "result"]
        if len(results) == 1:
            return results[0]["duration_ms"] / 1000
        return max(dates) - min(dates) if len(dates) > 1 else None
    if harness == "codex":
        return max(dates) - min(turn_starts) if dates and turn_starts else None
    messages = [o["message"] for o in out if isinstance(o.get("message"), dict)]
    stamps = [m["timestamp"] / 1000 for m in messages if isinstance(m.get("timestamp"), int)]
    start = next((_iso(o["timestamp"]) for o in out if o.get("type") == "session"), None)
    end = max(dates + stamps, default=None)
    return end - start if start is not None and end is not None else None


def _minutes(run) -> float | None:
    if run.benchmark == "swe":
        files = data.archive_files(run.run_key, ("agent/stdout.raw", "gateway/receipts.jsonl"))
        seconds = _session_seconds(run.harness, files)
    else:
        seconds = _trial_seconds(data.archive_files(run.run_key, ("result.json", "verifier/result.raw")))
    return None if seconds is None else seconds / 60


@cache
def run_minutes() -> pd.DataFrame:
    """Wall-clock minutes of every end-to-end run.

    SWE-bench Lite times the agent session (_session_seconds); TB2, TB4 and TB-Science time Harbor's whole trial,
    including setup and verification.
    """
    e = data.end_to_end()
    df = e[["run_key", "benchmark", "model", "harness", "task"]].copy()
    df["minutes"] = data.map_runs(_minutes, e)
    return df


def figure_durations() -> pd.DataFrame:
    """Figure 8 (fig:repro-durations): wall-clock time per run by benchmark and harness, pooled across models (log
    scale).

    Boxes span the 25th to 75th percentiles, thick lines mark medians, whiskers span the 5th to 95th percentiles, and
    short ticks mark the longest run.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    df = run_minutes().dropna(subset=["minutes"])
    q = df.groupby(["benchmark", "harness"]).minutes.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    q["max"] = df.groupby(["benchmark", "harness"]).minutes.max()
    q["runs"] = df.groupby(["benchmark", "harness"]).size()

    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.25))
    for i, bench in enumerate(data.BENCHMARKS):
        for j, h in enumerate(data.MAIN_HARNESSES):
            x, r, c = 4 * i + j, q.loc[(bench, h)], style.HARNESS_COLOR[h]
            ax.add_patch(Rectangle((x - 0.32, r[0.25]), 0.64, r[0.75] - r[0.25], facecolor="white", edgecolor=c,
                                   lw=1.3, zorder=3))
            ax.plot([x - 0.32, x + 0.32], [r[0.5]] * 2, color=c, lw=2.0, zorder=4, solid_capstyle="butt")
            ax.plot([x, x], [r[0.05], r[0.25]], color=c, lw=1.0, zorder=2)
            ax.plot([x, x], [r[0.75], r[0.95]], color=c, lw=1.0, zorder=2)
            ax.plot([x], [r["max"]], marker="_", color=c, ms=7, mew=1.1, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.12, 1500)
    ticks = {0.25: "15 s", 1: "1 min", 3: "3 min", 10: "10 min", 30: "30 min", 60: "1 h", 180: "3 h", 600: "10 h"}
    ax.set_yticks(list(ticks), list(ticks.values()))
    ax.minorticks_off()
    names = {"swe": "SWE-bench\nLite", "tb2": "TB2", "tb4": "TB4", "science": "TB-Science"}
    ax.set_xticks([4 * i + 1 for i in range(4)], [names[b] for b in data.BENCHMARKS], fontweight="bold",
                  color=style.INK)
    ax.set_xlim(-0.7, 14.7)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylabel("Wall-clock time per run (log scale)")
    style.grid(ax)
    handles = [Patch(facecolor="white", edgecolor=style.HARNESS_COLOR[h], lw=1.3, label=data.HARNESSES[h])
               for h in data.MAIN_HARNESSES]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.58, 1.02), handlelength=1.4,
               columnspacing=1.2)
    style.save(fig, "figure08_run_durations")
    return q


# ------------------------------------------------------------------------------------------ Table 40: run conditions


def _join(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1]


class _Notes:
    """Lettered table notes; the same text gets the same letter."""

    def __init__(self):
        self.texts: list[str] = []

    def mark(self, text: str) -> str:
        if text not in self.texts:
            self.texts.append(text)
        return "$^{%s}$" % "abcdefghijklmnopqrstuvwxyz"[self.texts.index(text)]


def _majority_cell(sel: pd.DataFrame, column: str, notes: _Notes, phrase) -> str:
    """The value most models share (a tie goes to the first model), with a note naming the models that differ."""
    counts = sel[column].value_counts(sort=False)
    top = max(counts.index, key=lambda v: (counts[v], -list(sel[column]).index(v)))
    marks = "".join(notes.mark(phrase(value, [data.short_name(m) for m in group.model]))
                    for value, group in sel[sel[column] != top].groupby(column, sort=False))
    return f"{top}{marks}"


def table_run_conditions() -> pd.DataFrame:
    """Table 40 (tab:repro-runs): access, release, turn cap, cap hits and cache-read share of each harness on each
    benchmark.

    Each cell gives the setting that most of the harness's models share, and the notes name the models that differ.
    """
    cond = data.conditions()
    notes, rows, lines = _Notes(), [], []
    with_models = lambda v, ms: f"{v} with {_join(ms)}"  # noqa: E731
    for bench, bench_name in data.BENCHMARKS.items():
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{bench_name}}}}} \\"]
        for h in data.MAIN_HARNESSES:
            sel = cond[(cond.benchmark == bench) & (cond.harness == h)]
            access = _majority_cell(sel, "access", notes, with_models)
            release = _majority_cell(sel, "release", notes, with_models)
            cap = _majority_cell(sel, "turn_cap", notes,
                                 lambda v, ms: f"{'No turn cap' if v == 'none' else 'A cap of ' + v} with {_join(ms)}")
            hits = [int(x) for x in sel.cap_hits if str(x).isdigit()]
            shares = sorted(zip(sel.cache_read_pct.astype(int), sel.model))
            low_note = ""
            if len(shares) > 2 and shares[1][0] - shares[0][0] >= 20:  # one model far below the rest gets a note
                low_note = notes.mark(f"{shares[0][0]}\\% with {data.short_name(shares[0][1])}, most of whose runs "
                                      "read no cache")
                shares = shares[1:]
            lo, hi = shares[0][0], shares[-1][0]
            row = dict(benchmark=bench, harness=h, access=access, release=release, turn_cap=cap,
                       cap_hits=sum(hits) if hits else None,
                       cache_reads=(f"{lo}" if lo == hi else f"{lo}--{hi}") + low_note)
            rows.append(row)
            hits_cell = "--" if row["cap_hits"] is None else str(row["cap_hits"])
            cells = [data.HARNESSES[h], access, release, cap, hits_cell, row["cache_reads"]]
            lines.append(" & ".join(cells) + r" \\")
    note_text = " ".join(f"$^{{{chr(97 + i)}}}${t[0].upper() + t[1:]}." for i, t in enumerate(notes.texts))
    tex = [r"\begin{tabular}{@{}l l l l r r@{}}", r"\toprule",
           r"\textbf{Harness} & \textbf{Access} & \textbf{Release} & \textbf{Turn cap} & "
           r"\begin{tabular}[b]{@{}r@{}}\textbf{Cap}\\\textbf{hits}\end{tabular} & "
           r"\begin{tabular}[b]{@{}r@{}}\textbf{Cache}\\\textbf{reads (\%)}\end{tabular} \\"]
    tex += lines
    tex += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"{\raggedright " + note_text + r"\par}"]
    style.write_table("table40_run_conditions", "\n".join(tex) + "\n")
    df = pd.DataFrame(rows)
    df.attrs["notes"] = notes.texts
    return df


# -------------------------------------------------------------------------------------------------- Table 41: prices


def table_prices() -> pd.DataFrame:
    """Table 41 (tab:repro-models-prices): each model's requested id and fixed token prices (USD per million tokens),
    as data.prices() reads them back from the per-call records."""
    ids = data.runs().groupby("model").model_id.unique()
    assert all(len(ids[m]) == 1 for m in data.MODELS)
    df = data.prices().assign(model_id=[ids[m][0] for m in data.MODELS])
    lines = [r"\begin{tabular}{@{}l l r r r r@{}}", r"\toprule",
             r"\textbf{Model} & \textbf{Requested model ID} & \textbf{Fresh input} & \textbf{Cache read} & "
             r"\textbf{Cache write} & \textbf{Output} \\", r"\midrule"]
    for m, r in df.iterrows():
        lines.append(f"{data.full_name(m)} & \\texttt{{{r.model_id}}} & {r.fresh:.2f} & {r.read:.2f} & {r.write:.2f} & "
                     f"{r.output:.2f} \\\\")
    style.write_table("table41_model_prices", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return df


# ------------------------------------------------------------------------------------------------------ text numbers


def weakest_on_tb4() -> dict:
    """Appendix A: the best success rate (%) of Sonnet 4.6 and Haiku 4.5 on TB4 in any harness."""
    e = data.end_to_end()
    tb4 = e[e.benchmark == "tb4"].groupby(["model", "harness"]).score.mean()
    return {m: 100 * tb4[m].max() for m in ("sonnet", "haiku")}


def run_lengths() -> dict:
    """Appendix A: the median run (minutes) and the longest run (hours) of each benchmark."""
    minutes = run_minutes().dropna(subset=["minutes"]).groupby("benchmark").minutes
    return dict(median_minutes=minutes.median().to_dict(), longest_hours=(minutes.max() / 60).to_dict())


def run_condition_numbers() -> dict:
    """Numbers in Appendix G.1's text (and Table 39) on the API gateway and prompt caching, and the count of runs with
    per-call records that Section 3 states."""
    e = data.end_to_end()
    cond = data.conditions()
    codex_tb2 = e[(e.benchmark == "tb2") & (e.harness == "codex")]
    gateway_models = cond.query("benchmark == 'tb2' and harness == 'codex' and access == 'API gateway'").model
    # On TB2, Codex reaches GPT-5.6 through its subscription login, except in the runs whose per-call records are
    # the gateway's captures.
    pc = data.percall_runs()
    gpt_gateway = pc[(pc.benchmark == "tb2") & (pc.harness == "codex") & pc.model.isin(["sol", "luna"])
                     & pc.role_source.str.contains("gateway captures")]
    no_cache = e[(e.no_prompt_caching != "") & (e.harness == "codex")]

    def cost_raise(model):
        """How much the runs without prompt caching raise Codex's mean cost on SWE-bench Lite, against the same runs
        priced at the mean of their task's other runs."""
        p = e[(e.benchmark == "swe") & (e.harness == "codex") & (e.model == model)]
        cost = p.cost_usd.copy()
        for i, r in p[p.no_prompt_caching != ""].iterrows():
            cost[i] = p[(p.task == r.task) & (p.index != i)].cost_usd.mean()
        return 100 * (p.cost_usd.mean() / cost.mean() - 1)

    swe_no_cache = no_cache[no_cache.benchmark == "swe"]
    return dict(
        tb2_codex_gateway_runs=int(codex_tb2.model.isin(gateway_models).sum()) + len(gpt_gateway),
        tb2_codex_gpt_gateway_runs=len(gpt_gateway),
        tb2_codex_gpt_runs=int(codex_tb2.model.isin(["sol", "luna"]).sum()),
        swe_codex_no_cache_runs=swe_no_cache.groupby("model").size().to_dict(),
        swe_codex_cost_raise_pct={m: cost_raise(m) for m in swe_no_cache.model.unique()},
        other_codex_no_cache_runs=sorted(no_cache[no_cache.benchmark != "swe"][["benchmark", "model", "task"]]
                                         .itertuples(index=False, name=None)),
        percall_runs=int((e.percall_file != "").sum()),
    )


CLAUDE_CODE_OUTPUT_CAP = {"fable": 64_000, "opus48": 64_000, "opus55": 128_000}  # 32K tokens with every other model


def output_limits() -> dict:
    """Appendix G.1: responses that stop at an output limit, from the per-call records (a response whose output reaches
    the limit stops there).

    On TB4, Codex sends no limit of its own: the relay sets 128,000 output tokens with Claude models on the gateway's
    Responses format and the translation to Anthropic Messages sets 32,000 with Haiku 4.5; Claude Code sets its own
    limit per model (CLAUDE_CODE_OUTPUT_CAP). On TB2, Codex's Claude responses through Chat Completions stop at 32K.
    """
    out = dict(tb4_codex_at_128k={}, tb4_codex_longest={}, tb4_claude_code_runs_at_cap={}, tb2_codex_at_32k={})
    for rec in data.percall_calls("tb4"):
        h, m, outputs = rec["harness"], rec["model"], [c["O"] for c in rec["calls"]]
        if h == "codex":
            out["tb4_codex_longest"][m] = max(out["tb4_codex_longest"].get(m, 0), max(outputs, default=0))
            hits = sum(o >= 128_000 for o in outputs)
            if hits:
                responses, runs = out["tb4_codex_at_128k"].get(m, (0, 0))
                out["tb4_codex_at_128k"][m] = (responses + hits, runs + 1)
        if h == "cc" and any(o >= CLAUDE_CODE_OUTPUT_CAP.get(m, 32_000) for o in outputs):
            out["tb4_claude_code_runs_at_cap"][m] = out["tb4_claude_code_runs_at_cap"].get(m, 0) + 1
    for rec in data.percall_calls("tb2"):
        if rec["harness"] == "codex" and rec["model"] in data.CLAUDE:
            hits = sum(c["O"] >= 32_000 for c in rec["calls"])
            if hits:
                out["tb2_codex_at_32k"][rec["model"]] = out["tb2_codex_at_32k"].get(rec["model"], 0) + hits
    return out


def turn_caps() -> dict:
    """Appendix G.1's turn caps: the runs the cap ends, how many of them pass, and their share of the runs subject to
    the cap."""
    e = data.end_to_end()
    keys = ["benchmark", "model", "harness"]
    subject = len(e.merge(data.conditions().query("turn_cap == '100'")[keys], on=keys))
    hit = e[e.ending == "turn_cap"]
    return dict(
        hits=hit.groupby(["benchmark", "harness"]).size().to_dict(),
        passes=hit.groupby("benchmark").score.sum().to_dict(),
        subject_runs=subject,
        share_pct=100 * len(hit) / subject,
    )


def failure_numbers() -> dict:
    """Appendix G.4: TB-Science passes that the paper's rules count as failed, and the scored runs that end at a wait
    limit."""
    s = data.end_to_end().query("benchmark == 'science'")
    return dict(counted_as_failed=s[s.score_basis == "counted_as_failed"].ending.value_counts().to_dict(),
                wait_limit=int((s.ending == "wait_limit").sum()), combinations=len(s))
