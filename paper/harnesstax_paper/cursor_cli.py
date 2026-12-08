"""Appendix B.1.13 (app:cursor): Cursor CLI as a fourth harness, and the numbers that Sections 3 and 4 cite about it.

- Figure 11: Figure 2 with Cursor CLI added.
- Table 21: success rate and cost per run of Cursor CLI beside the three harnesses.
- Table 22: Cursor CLI compared with each harness running the same model.
- Table 23: Cursor CLI's subagents by model.

Cursor CLI runs five models on TB4 and TB-Science and three on TB2, once per task on TB4 and TB-Science and three times
on TB2. With Opus 5.5 it ran each TB-Science task three times: the first run of each task is the scored one, and all
three enter a check (check_three_runs). Each comparison pairs Cursor CLI with one of the three harnesses on the same
model and tasks, with Section 4's comparisons (harness_comparison.comparison_table): a cost ratio is Cursor CLI's cost
over the other's and a gap is Cursor CLI's rate minus the other's.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction
from functools import cache

import numpy as np
import pandas as pd

from . import data, stats, style
from .harness_comparison import comparison_table, frontier, pair_point, per_task, points, task_cells, usd
from .style import num

MODELS = ("fable", "opus55", "sol", "luna", "kimi")  # Cursor CLI's five models, in the paper's order
BENCHMARKS = ("tb2", "tb4", "science")
PAPER_SCAN = "flagged by the paper's scan"  # benchmark_material flags of the paper's own scan
OTHER_MODELS = {"composer-2.5": "Composer 2.5", "gemini-4-argon": "Gemini 4 Argon"}  # Cursor's helper models
# The random-stream name of the three-run check's comparisons (in place of the benchmark), as the paper's own analysis
# named it; a stream's draws depend on its name.
THREE_RUN_STREAM = "science3"


# ----------------------------------------------------------------------------------------------------- runs and arms


def cells() -> list[tuple[str, str]]:
    """The (benchmark, model) cells that Cursor CLI runs, in the paper's order."""
    c = data.cursor()
    return [(b, m) for b in BENCHMARKS for m in MODELS if ((c.benchmark == b) & (c.model == m)).any()]


def arm(bench: str, model: str, harness: str) -> pd.DataFrame:
    """The scored runs of one pair on one benchmark."""
    runs = data.cursor().query("scored") if harness == "cursor" else data.end_to_end()
    return runs[(runs.benchmark == bench) & (runs.model == model) & (runs.harness == harness)]


@cache
def all_cells() -> dict:
    """Every scored pair's success rate and cost with their 95% intervals (harness_comparison.pair_point): the
    end-to-end pairs, then Cursor CLI's."""
    keys = [k for k in per_task() if k[2] != "cursor"] + [(b, m, "cursor") for b, m in cells()]
    return {key: pair_point(per_task()[key], key) for key in keys}


# ------------------------------------------------------------------------------------- Tables 21 and 22: comparisons


def comparisons(cells_: dict | None = None) -> pd.DataFrame:
    """Cursor CLI against each of the three harnesses on the same model: 39 success gaps and 39 cost ratios, with Holm
    correction within each benchmark and outcome over Cursor CLI's comparisons. On the scored runs' task cells, or on
    `cells_` (the same runs with some passes counted as failed)."""
    if cells_ is None:
        return _scored_comparisons()
    return comparison_table(cells_, [(b, m, "cursor", h) for b, m in cells() for h in data.MAIN_HARNESSES])


@cache
def _scored_comparisons() -> pd.DataFrame:
    return comparisons(per_task())


def table_cursor() -> pd.DataFrame:
    """Table 21 (tab:repro-cursor): success rate (%) and mean cost per run (USD) of Cursor CLI and the three harnesses.

    Square brackets give the success rate with the passes that the paper's scan flags for reaching benchmark material
    counted as failed, on TB-Science, as Table 6 shows it for the three harnesses.
    """
    harnesses = (*data.MAIN_HARNESSES, "cursor")
    head = {"tb2": r"TB2 (30 tasks $\times$ 3)", "tb4": r"TB4 (63 tasks $\times$ 1)",
            "science": r"TB-Science (70 tasks $\times$ 1)"}
    names = " & ".join(rf"\textbf{{{data.HARNESSES[h]}}}" for h in harnesses)
    lines = [r"\begin{tabular}{@{}l rrrr rrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{\textbf{Success rate (\%)}} & "
             r"\multicolumn{4}{c@{}}{\textbf{Cost per run (\$)}} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}", rf"\textbf{{Model}} & {names} & {names} \\"]
    rows = []
    for bench in BENCHMARKS:
        lines += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{head[bench]}}}}} \\"]
        for b, m in cells():
            if b != bench:
                continue
            row = dict(benchmark=b, model=m)
            success, cost = [], []
            for h in harnesses:
                runs = arm(b, m, h)
                v = all_cells()[(b, m, h)]
                row[h] = v["success"]
                row[f"{h}_cost"] = v["cost"]
                text = num(v["success"], 1)
                flagged = runs.benchmark_material.str.startswith(PAPER_SCAN)
                if b == "science" and flagged.any():
                    score = runs.score.where(~flagged, 0)
                    rates = [Fraction(int(s.sum()), len(s)) for _, s in score.groupby(runs.task)]
                    row[f"{h}_flagged_failed"] = 100 * float(np.mean(rates))
                    text += f" [{num(row[f'{h}_flagged_failed'], 1)}]"
                success.append(text)
                cost.append(usd(v["cost"]))
            rows.append(row)
            lines.append(" & ".join([data.full_name(m), *success, *cost]) + r" \\")
    style.write_table("table21_cursor_cli", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return pd.DataFrame(rows)


def table_cursor_tests() -> pd.DataFrame:
    """Table 22 (tab:repro-cursor-tests): Cursor CLI's cost ratio and success gap against each harness; bold:
    statistically detectable."""
    df = comparisons()
    bold = lambda s, on: rf"\textbf{{{s}}}" if on else s  # noqa: E731
    lines = [r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{vs.\ Claude Code}} & \multicolumn{2}{c}{\textbf{vs.\ Codex}} & "
             r"\multicolumn{2}{c@{}}{\textbf{vs.\ Pi}} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"\textbf{Model} & \textbf{Cost} & \textbf{Success} & \textbf{Cost} & \textbf{Success} & \textbf{Cost} & "
             r"\textbf{Success} \\"]
    for bench in BENCHMARKS:
        lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{data.BENCHMARKS[bench]}}}}} \\"]
        for _, m in [c for c in cells() if c[0] == bench]:
            row = [data.full_name(m)]
            for r in df[(df.benchmark == bench) & (df.model == m)].itertuples():
                row += [bold(num(r.ratio, 2) + r"$\times$", r.cost_detectable), bold(num(r.gap, 1, True), r.detectable)]
            lines.append(" & ".join(row) + r" \\")
    style.write_table("table22_cursor_cli_tests", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return df


# ----------------------------------------------------------------------------------------------- Table 23: subagents


def _log_facts(run) -> dict:
    """What Cursor CLI's main-agent log and Harbor's result say about one run: its CLI build, the model label that
    Cursor served, and the subagents it started (completed task calls that start a new subagent and succeed)."""
    files = data.archive_files(run.run_key, ("agent/cursor-cli.txt", "result.json"))
    result = json.loads(files.get("result.json", b"{}"))
    facts = dict(run_key=run.run_key, build=(result.get("agent_info") or {}).get("version"),
                 has_log="agent/cursor-cli.txt" in files, label=None)
    models = []
    for line in files.get("agent/cursor-cli.txt", b"").decode(errors="replace").splitlines():
        if not (line.startswith("{") and ('"subtype":"init"' in line or "taskToolCall" in line)):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("subtype") == "init":
            facts["label"] = facts["label"] or event.get("model")
        task = (event.get("tool_call") or {}).get("taskToolCall")
        if event.get("subtype") == "completed" and isinstance(task, dict):
            args = task.get("args") or {}
            if not args.get("resume") and "success" in (task.get("result") or {}):
                models.append(args.get("model") or "")
    facts.update(subagents=len(models), subagent_models=tuple(sorted(set(models) - {""})))
    return facts


@cache
def log_facts() -> pd.DataFrame:
    """_log_facts of every Cursor CLI run, joined to its row of the runs table."""
    c = data.cursor()
    return c.merge(pd.DataFrame(data.map_runs(_log_facts, c)), on="run_key")


def _model_name(label: str) -> str:
    """Display name of a model as Cursor labels it, such as 'gpt-5.6-sol-medium' -> 'GPT-5.6 Sol'."""
    ids = data.runs().groupby("model").model_id.first()
    names = {**{model_id: data.full_name(m) for m, model_id in ids.items()}, **OTHER_MODELS}
    return next(name for prefix, name in names.items() if label.startswith(prefix))


def table_cursor_subagents() -> pd.DataFrame:
    """Table 23 (tab:repro-cursor-subagents): Cursor CLI's subagents by model, from its main-agent logs.

    Runs: scored runs with a main-agent log. Subagents on other models: runs with a subagent on a model other than the
    run's own. The subagent share of cost needs the cost of each subagent's requests from Cursor's usage export; the
    release keeps only each run's total tokens from that export (the cursor_* columns), and the usage record in Cursor
    CLI's own log leaves out more than the subagents' requests, so it cannot stand in. The column reads 0 where no run
    starts a subagent, "--" on TB2 (the paper's "--": Cursor's records do not separate subagents there), and "n.a."
    where the paper prints a share.
    """
    f = log_facts()
    f = f[f.scored & f.has_log]
    rows, lines = [], [
        r"\begin{tabular}{@{}l rrrr r l@{}}", r"\toprule",
        r" & & \textbf{Runs with} & \textbf{Subagents} & \textbf{Most in} & \textbf{Subagent share} & "
        r"\textbf{Subagents on} \\",
        r"\textbf{Model} & \textbf{Runs} & \textbf{subagents} & \textbf{per run} & \textbf{one run} & "
        r"\textbf{of cost (\%)} & \textbf{other models (runs)} \\"]
    for bench in BENCHMARKS:
        lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{data.BENCHMARKS[bench]}}}}} \\"]
        for _, m in [c for c in cells() if c[0] == bench]:
            sel = f[(f.benchmark == bench) & (f.model == m)]
            own = data.full_name(m)
            other = pd.Series([n for ms in sel.subagent_models for n in {_model_name(x) for x in ms} - {own}],
                              dtype=object).value_counts()
            short = {n: n.replace("Claude ", "").replace("GPT-5.6 ", "") for n in other.index}
            if len(other) > 1 and other.nunique() == 1:
                others = ", ".join(short[n] for n in sorted(other.index)) + f" ({other.iloc[0]} each)"
            else:
                by_runs = sorted(other.items(), key=lambda kv: (-kv[1], kv[0]))
                others = ", ".join(f"{short[n]} ({k})" for n, k in by_runs)
            starts = int((sel.subagents > 0).sum())
            share = "--" if bench == "tb2" else "0" if starts == 0 else "n.a."
            row = dict(benchmark=bench, model=m, runs=len(sel), runs_with_subagents=starts,
                       per_run=sel.subagents.mean(), most=int(sel.subagents.max()), others=others or "--")
            rows.append(row)
            lines.append(" & ".join([own, str(row["runs"]), str(starts), num(row["per_run"], 2), str(row["most"]),
                                     share, row["others"]]) + r" \\")
    style.write_table("table23_cursor_cli_subagents", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- Figure 11: frontier


def frontiers() -> dict:
    """Each benchmark's frontier with and without Cursor CLI, as sets of (model, harness) pairs."""
    with_cursor = data.MAIN_HARNESSES + ("cursor",)
    return {b: dict(without=set(frontier(points(per_task(), b))),
                    with_cursor=set(frontier(points(per_task(), b, with_cursor)))) for b in data.BENCHMARKS}


MARKER = {"cc": "s", "codex": "^", "pi": "o", "cursor": "h"}
LIMITS = {  # cost axis, success axis, cost ticks: Figure 2's
    "swe": ((0.022, 2.4), (41, 108), (0.03, 0.1, 0.3, 1)),
    "tb2": ((0.028, 2.4), (26, 92), (0.03, 0.1, 0.3, 1)),
    "tb4": ((0.3, 50), (-6, 66), (0.3, 1, 3, 10, 30)),
    "science": ((0.45, 80), (-6, 77), (1, 3, 10, 30)),
}


def figure_cursor_pareto() -> dict:
    """Figure 11 (fig:repro-cursor-pareto): Figure 2 with Cursor CLI added (hexagons), the frontier recomputed with
    it.

    Colour is the model, shape the harness; whiskers show 95% task-bootstrap intervals; the step line is the observed
    cost-success frontier. Cursor CLI does not run SWE-bench Lite, so panel (a) is Figure 2's.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE, 4.1), gridspec_kw=dict(hspace=0.42, wspace=0.12))
    for i, (ax, bench) in enumerate(zip(axes.flat, data.BENCHMARKS)):
        (x0, x1), ylim, ticks = LIMITS[bench]
        pts = {(m, h): v for (b, m, h), v in all_cells().items() if b == bench}
        on = set(frontier({k: (v["success"], v["cost"]) for k, v in pts.items()}))
        for (m, h), v in pts.items():
            light = style.tint(style.MODEL_COLOR[m], 0.75)
            ax.plot((v["cost_lo"], v["cost_hi"]), [v["success"]] * 2, color=light, lw=0.6, zorder=1)
            ax.plot([v["cost"]] * 2, (v["success_lo"], v["success_hi"]), color=light, lw=0.6, zorder=1)
        steps = sorted((pts[k]["cost"], pts[k]["success"]) for k in on)
        xs = [c for c, _ in steps for _ in (0, 1)][1:] + [x1]
        ys = [s for _, s in steps for _ in (0, 1)]
        ax.plot(xs, ys, color=style.INK, lw=1.15, zorder=2)
        for (m, h), v in sorted(pts.items(), key=lambda kv: (kv[0] in on, kv[1]["cost"])):
            ax.scatter(v["cost"], v["success"], s=80 if h == "cursor" else 42, marker=MARKER[h],
                       color=style.MODEL_COLOR[m], edgecolors="white", linewidths=0.6, zorder=4 if (m, h) in on else 3)
        ax.set_xscale("log")
        ax.set_xlim(x0, x1)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.spines[["top", "right"]].set_visible(True)
        style.grid(ax)
        ax.set_title(f"({'abcd'[i]}) {data.BENCHMARKS[bench]}", loc="left")
    fig.subplots_adjust(top=0.85)
    fig.supxlabel("Cost per run (USD, log scale)", fontsize=7.5, y=0.02)
    fig.supylabel("Task success (%)", fontsize=7.5, x=0.075)
    model_keys = [Line2D([], [], ls="", marker="s", ms=5, color=style.MODEL_COLOR[m]) for m in data.MODELS]
    fig.legend(model_keys, [data.full_name(m) for m in data.MODELS], loc="upper center", ncol=8,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.9)
    harness_keys = [Line2D([], [], ls="", marker=MARKER[h], ms=6 if h == "cursor" else 5, color="#4d4d4d")
                    for h in MARKER] + [Line2D([], [], color=style.INK, lw=1.15)]
    fig.legend(harness_keys, [data.HARNESSES[h] for h in MARKER] + ["Observed cost–success frontier"],
               loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.965), handletextpad=0.3, columnspacing=1.2)
    style.save(fig, "figure11_frontier_with_cursor_cli")
    return frontiers()


# --------------------------------------------------------------------------------------------------- checks and text


def check_three_runs() -> dict:
    """Cursor CLI's three Opus 5.5 runs per TB-Science task, scored as a check against its one scored run per task.

    The three harnesses keep their one scored run per task; the comparisons take their own streams (THREE_RUN_STREAM).
    """
    c = data.cursor()
    three = task_cells(c[(c.benchmark == "science") & (c.model == "opus55")])[("science", "opus55", "cursor")]
    rates = {t: x.rate for t, x in three.items()}
    costs = {t: x.cost for t, x in three.items() if x.cost is not None}
    out = dict(runs=sum(x.runs for x in three.values()), success=100 * float(np.mean(list(rates.values()))),
               cost=float(np.mean(list(costs.values()))), comparisons={})
    for h in data.MAIN_HARNESSES:
        other = per_task()[("science", "opus55", h)]
        key = (THREE_RUN_STREAM, "opus55", "cursor", h)
        g = stats.success_gap(rates, {t: x.rate for t, x in other.items()}, key)
        r = stats.cost_ratio(costs, {t: x.cost for t, x in other.items() if x.cost is not None}, key)
        out["comparisons"][h] = dict(gap=100 * g.gap, gap_detectable=g.detectable, ratio=r.ratio,
                                     ratio_detectable=r.detectable)
    pts = points(per_task(), "science", data.MAIN_HARNESSES + ("cursor",))
    pts[("opus55", "cursor")] = (out["success"], out["cost"])
    out["on_frontier"] = ("opus55", "cursor") in frontier(pts)
    return out


def numbers() -> dict:
    """The numbers that Appendix B.1.13, Appendix A and Sections 3 and 4 state about Cursor CLI."""
    df = comparisons()
    f = log_facts()
    provider = df[df.h2 == df.model.map(data.PROVIDER)]
    scored = f[f.scored & f.has_log]
    gpt = scored[scored.model.isin(data.GPT) & scored.benchmark.isin(["tb4", "science"])]
    start_share = gpt.groupby(["benchmark", "model"]).subagents.apply(lambda s: 100 * (s > 0).mean())
    builds = f[f.scored].groupby(["benchmark", "model"]).build.value_counts().unstack(fill_value=0)
    most = scored.loc[scored.subagents.idxmax()]
    return dict(
        models={b: sorted({m for bb, m in cells() if bb == b}) for b in BENCHMARKS},
        comparisons=len(df),
        success_detectable=int(df.detectable.sum()),
        cost_detectable=int(df.cost_detectable.sum()),
        cost_holm=int(df.cost_holm.sum()),
        cursor_cheaper_detectable=int((df.cost_detectable & (df.ratio < 1)).sum()),
        largest_gaps=(df.loc[df.gap.idxmax(), ["benchmark", "model", "h2", "gap"]].tolist(),
                      df.loc[df.gap.idxmin(), ["benchmark", "model", "h2", "gap"]].tolist()),
        provider_comparisons=len(provider),
        provider_leads_detectably=int((provider.detectable & (provider.gap < 0)).sum()),
        ratio_range=(df.ratio.min(), df.ratio.max()),
        gpt_runs_starting_subagents_pct=(start_share.min(), start_share.max()),
        tb2_most_runs_with_subagents=int(scored[scored.benchmark == "tb2"].groupby("model").subagents
                                         .apply(lambda s: (s > 0).sum()).max()),
        most_subagents=dict(benchmark=most.benchmark, model=most.model, subagents=int(most.subagents),
                            models=len(most.subagent_models)),
        builds=sorted(f.build.dropna().unique()),
        check_only_builds=sorted(set(f[~f.scored].build) - set(f[f.scored].build)),
        two_build_pairs={k: sorted(v[v > 0].tolist()) for k, v in builds.iterrows() if (v > 0).sum() > 1},
        context_windows=context_windows(),
    )


def context_windows() -> dict:
    """Runs by model, benchmark and the context window in the model label that Cursor's service reports (None: the
    label names no window)."""
    f = log_facts().dropna(subset=["label"])
    windows = [next(iter(re.findall(r"\b(\d+[KM])\b", label)), None) for label in f.label]
    return Counter(zip(f.model, f.benchmark, windows))
