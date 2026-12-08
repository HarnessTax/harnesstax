"""The harness comparison: each model in Claude Code, Codex and Pi on the same tasks.

Section 3 (Table 1), Section 4 (RQ1: Figures 1, 2 and 4, Table 2), Section 5 (RQ2), and the full results of
Appendix B.1: Figure 9 and Tables 6 and 7 (B.1.1), Tables 11-13 (B.1.5), Table 16 (B.1.8) and Table 19 (B.1.11).

A comparison pairs two harnesses running the same model on one benchmark: 24 per benchmark (8 models x 3 pairs) on
SWE-bench Lite, TB2 and TB4, and 18 on TB-Science (6 models). Each task's success rate is the share of its runs that
pass (three runs on SWE-bench Lite and TB2, one on TB4 and TB-Science); its cost is the mean recorded cost of its runs.
Cost comparisons use the tasks where both runs have a recorded cost. Holm correction runs within each benchmark and
outcome. `stats.py` holds the tests. The task cells, comparisons, frontiers and spreads defined here are also the ones
that `comparison_statistics.py` and `cursor_cli.py` use.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from . import data, stats, style
from .style import num

BENCHES = tuple(data.BENCHMARKS)  # swe, tb2, tb4, science
CORE = ("swe", "tb2", "tb4")  # the paper's headline counts pool these three ("All three")
# The largest cost ratio between two nearly identical Codex setups run apart in time (unmodified Codex and the Lowfat
# variant; Appendix G.3). A cost gap whose 95% interval lies beyond it exceeds any drift between run periods.
DRIFT = 1.36
HARNESS_MARKER = {"cc": "s", "codex": "h", "pi": "o"}
PART_COLOR = {"prefix": "#2a4d8f", "context": "#dda45a", "output": "#4c9a8c"}
# The 11 tasks of our TB2 sample that Terminal-Bench 2.1 changed
TB21_CHANGED = ("adaptive-rejection-sampler", "build-pmars", "compile-compcert", "configure-git-webserver",
                "financial-document-processor", "fix-git", "make-doom-for-mips", "query-optimize", "sam-cell-seg",
                "torch-tensor-parallelism", "train-fasttext")


# ------------------------------------------------------------------------------------------------------- formatting


def usd(x: float) -> str:
    """Three decimals below $1, two above (the cost tables)."""
    return num(x, 3 if x < 1 else 2)


def bold(text: str, on: bool) -> str:
    return f"\\textbf{{{text}}}" if on else text


def two_lines(a: str, b: str) -> str:
    return f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}\\textbf{{{a}}}\\\\\\textbf{{{b}}}\\end{{tabular}}"


def tabular(columns: str, head: list[str], body: list[str]) -> str:
    return "\n".join([f"\\begin{{tabular}}{{{columns}}}", "\\toprule", *head, "\\midrule", *body,
                      "\\bottomrule", "\\end{tabular}"]) + "\n"


def harnesses(h1: str, h2: str) -> str:
    return f"{data.HARNESSES[h1]} vs.\\ {data.HARNESSES[h2]}"


# ------------------------------------------------------------------------------------------------------- task cells


@dataclass(frozen=True)
class Cell:
    """One task of one pair: passes, runs, and the mean recorded cost per run (None when no run has one; in the
    release, a task's runs either all have a recorded cost or none do)."""
    passes: int
    runs: int
    cost: float | None

    @property
    def rate(self) -> Fraction:
        return Fraction(self.passes, self.runs)


def scored_runs() -> pd.DataFrame:
    """The scored runs of the end-to-end study and of Cursor CLI."""
    c = data.cursor()
    return pd.concat([data.end_to_end(), c[c["scored"]].drop(columns="scored")])


def count_as_failed(runs: pd.DataFrame, column: str) -> pd.DataFrame:
    """The runs with the passes flagged in `column` (benchmark_material or outside_model_calls) scored 0."""
    flagged = runs[column].fillna("").ne("") & (runs["score"] == 1)
    return runs.assign(score=runs["score"].where(~flagged, 0))


def task_cells(runs: pd.DataFrame) -> dict[tuple, dict[str, Cell]]:
    """(benchmark, model, harness) -> task -> Cell, tasks in sorted order."""
    keys = ["benchmark", "model", "harness", "task"]
    cost = runs[data.has_cost(runs)].groupby(keys)["cost_usd"].mean()
    out: dict[tuple, dict[str, Cell]] = defaultdict(dict)
    for (b, m, h, t), g in runs.groupby(keys):
        out[(b, m, h)][t] = Cell(int(g["score"].sum()), len(g), cost.get((b, m, h, t)))
    return dict(out)


@cache
def per_task() -> dict[tuple, dict[str, Cell]]:
    """The task cells of every scored pair, Cursor CLI's included."""
    return task_cells(scored_runs())


def models_of(bench: str, harness: str = "cc") -> list[str]:
    """The models that `harness` runs on the benchmark, in the paper's order (TB-Science runs six)."""
    return [m for m in data.MODELS if (bench, m, harness) in per_task()]


def pair_point(tasks: dict[str, Cell], key: tuple) -> dict:
    """A pair's success rate (%) and mean cost per run (USD), with 95% task-bootstrap intervals from the stream
    ('cell', *key). The cost averages the tasks with a recorded cost. Where every task has one, cost and success share
    the bootstrap draws; otherwise the cost draws its own tasks next from the same stream."""
    names = sorted(tasks)
    x = np.array([float(tasks[t].rate) for t in names])
    c = np.array([tasks[t].cost for t in names if tasks[t].cost is not None])
    rng = stats.rng_for("cell", *key)
    draws = stats.bootstrap_rows(len(names), rng)
    cost_draws = draws if len(c) == len(names) else stats.bootstrap_rows(len(c), rng)
    success_lo, success_hi = 100 * np.percentile(x[draws].mean(1), [2.5, 97.5])
    cost_lo, cost_hi = np.percentile(c[cost_draws].mean(1), [2.5, 97.5])
    return dict(tasks=len(names), success=100 * x.mean(), success_lo=success_lo, success_hi=success_hi,
                cost=c.mean(), cost_lo=cost_lo, cost_hi=cost_hi, cost_tasks=len(c))


@cache
def pairs() -> pd.DataFrame:
    """Each end-to-end pair's success rate (%) and mean cost per run (USD) with 95% intervals (`pair_point`), its runs,
    and its success rate with the passes that fetched benchmark material counted as failed (Appendix B.1.2)."""
    e = data.end_to_end()
    keys = ["benchmark", "model", "harness"]
    runs = e.groupby(keys).size()
    flagged = e[e["benchmark_material"].fillna("").ne("") & e["score"].eq(1)].groupby(keys).size()
    rows = []
    for (b, m, h), tasks in per_task().items():
        if h not in data.MAIN_HARNESSES:
            continue
        rate = np.array([float(c.rate) for c in tasks.values()]).mean()
        rows.append(dict(benchmark=b, model=m, harness=h, runs=runs[(b, m, h)], **pair_point(tasks, (b, m, h)),
                         success_material=100 * (rate - flagged.get((b, m, h), 0) / runs[(b, m, h)])))
    return pd.DataFrame(rows).set_index(keys)


def points(cells: dict, bench: str, harnesses=data.MAIN_HARNESSES) -> dict[tuple, tuple[float, float]]:
    """{(model, harness): (success rate %, mean cost per run)} of a benchmark's pairs, from task cells."""
    out = {}
    for (b, m, h), tasks in cells.items():
        if b == bench and h in harnesses:
            rates = np.array([float(c.rate) for c in tasks.values()])
            costs = np.array([c.cost for c in tasks.values() if c.cost is not None])
            out[(m, h)] = (100 * rates.mean(), costs.mean())
    return out


def frontier(pts: dict) -> list:
    """The observed cost-success frontier of {key: (success, cost)}, from the cheapest point: the points that no other
    point matches in success at no higher cost."""
    best, out = -1.0, []
    for key, (success, _) in sorted(pts.items(), key=lambda kv: (kv[1][1], -kv[1][0])):
        if success > best + 1e-9:
            out.append(key)
            best = success
    return out


# ------------------------------------------------------------------------------------------------------- comparisons


@cache
def cost_comparison(bench: str, model: str, h1: str, h2: str) -> stats.CostRatio:
    """The cost comparison of two pairs. Costs do not change when passes count as failed, so it is computed once."""
    a, b = per_task()[(bench, model, h1)], per_task()[(bench, model, h2)]
    return stats.cost_ratio({t: c.cost for t, c in a.items() if c.cost is not None},
                            {t: c.cost for t, c in b.items() if c.cost is not None}, (bench, model, h1, h2))


def comparison_table(cells: dict, keys: list[tuple]) -> pd.DataFrame:
    """The comparisons `keys` (benchmark, model, first harness, second harness): success gap and cost ratio (first over
    second harness), with 95% paired task-bootstrap intervals, exact sign-flip tests and Holm correction within each
    benchmark and outcome. Rates in %. The `tax` columns turn each cost ratio into the more expensive harness's over the
    cheaper one's."""
    rows = []
    for b, m, h1, h2 in keys:
        s = stats.success_gap({t: c.rate for t, c in cells[(b, m, h1)].items()},
                              {t: c.rate for t, c in cells[(b, m, h2)].items()}, (b, m, h1, h2))
        c = cost_comparison(b, m, h1, h2)
        rows.append(dict(
            benchmark=b, model=m, h1=h1, h2=h2, tasks=s.tasks, rate1=100 * s.a, rate2=100 * s.b,
            gap=100 * s.gap, lo95=100 * s.ci95[0], hi95=100 * s.ci95[1], lo90=100 * s.ci90[0],
            hi90=100 * s.ci90[1], se=100 * s.se, p=s.p, tasks_differ=s.tasks_differ, detectable=s.detectable,
            similar=s.similar(0.10), similar5=s.similar(0.05), floor_ceiling=s.floor_or_ceiling,
            cost_tasks=c.tasks, ratio=c.ratio, cost_lo=c.ci95[0], cost_hi=c.ci95[1], cost_p=c.p,
            cost_detectable=c.detectable))
    df = pd.DataFrame(rows)
    for col in ("p", "cost_p"):
        df[col + "_holm"] = df.groupby("benchmark")[col].transform(lambda p: stats.holm(list(p)))
    df["holm"] = df["p_holm"] < stats.ALPHA
    df["cost_holm"] = df["cost_p_holm"] < stats.ALPHA
    first = df["ratio"] >= 1
    df["tax"] = np.where(first, df["ratio"], 1 / df["ratio"])
    df["dear"] = np.where(first, df["h1"], df["h2"])
    df["cheap"] = np.where(first, df["h2"], df["h1"])
    df["tax_lo"] = np.where(first, df["cost_lo"], 1 / df["cost_hi"])
    df["tax_hi"] = np.where(first, df["cost_hi"], 1 / df["cost_lo"])
    return df


def comparisons(cells: dict | None = None) -> pd.DataFrame:
    """Every comparison of two harnesses running the same model (`comparison_table`), on the scored runs' task cells
    or on `cells` (the same runs with some passes counted as failed)."""
    if cells is None:
        return _scored_comparisons()
    keys = [(b, m, h1, h2) for b in BENCHES for m in models_of(b) for h1, h2 in data.PAIRS]
    return comparison_table(cells, keys)


@cache
def _scored_comparisons() -> pd.DataFrame:
    return comparisons(per_task())


def comparison(bench: str, model: str, h1: str, h2: str, df: pd.DataFrame | None = None) -> pd.Series:
    """One comparison, turned so that `h1` is the first harness (gap h1 - h2, ratio h1 / h2)."""
    df = comparisons() if df is None else df
    sel = df[(df.benchmark == bench) & (df.model == model)]
    row = sel[(sel.h1 == h1) & (sel.h2 == h2)]
    if len(row):
        return row.iloc[0]
    r = sel[(sel.h1 == h2) & (sel.h2 == h1)].iloc[0].copy()
    r["h1"], r["h2"], r["rate1"], r["rate2"] = h1, h2, r["rate2"], r["rate1"]
    r["gap"], r["lo95"], r["hi95"], r["lo90"], r["hi90"] = -r["gap"], -r["hi95"], -r["lo95"], -r["hi90"], -r["lo90"]
    r["ratio"], r["cost_lo"], r["cost_hi"] = 1 / r["ratio"], 1 / r["cost_hi"], 1 / r["cost_lo"]
    return r


def similar_within(df: pd.DataFrame, margin: float, interval: str = "90") -> pd.Series:
    """Success rates similar at a margin (%): the interval of the gap lies strictly inside +-margin."""
    return (df["lo" + interval] > -margin + 1e-7) & (df["hi" + interval] < margin - 1e-7)


def is_native(harness: str, model: str) -> bool:
    """The harness calls the model in its provider's API format: Pi always, Claude Code with Claude models, Codex with
    GPT-5.6."""
    return harness == "pi" or data.PROVIDER.get(model) == harness


def similar_comparisons(df: pd.DataFrame | None = None, benches=CORE, native_only: bool = False) -> pd.DataFrame:
    """The comparisons on `benches` whose success rates are similar; their `tax` is the harness tax. With
    `native_only`, only those where both harnesses call the model in its provider's API format."""
    df = comparisons() if df is None else df
    keep = df.benchmark.isin(benches) & df.similar
    if native_only:
        keep &= np.array([is_native(a, m) and is_native(b, m) for a, b, m in zip(df.h1, df.h2, df.model)])
    return df[keep]


# ------------------------------------------------------------------------------------------------- counts and tests


def counts(df: pd.DataFrame) -> dict:
    """The outcomes of a set of comparisons (one column of Table 11, tab:repro-contrasts)."""
    off = df[~df["floor_ceiling"]]
    m = len(df)
    z80 = statistics.NormalDist().inv_cdf(0.80)
    return dict(
        comparisons=m, differ=int(df.detectable.sum()), differ_holm=int(df.holm.sum()),
        similar=int(df.similar.sum()), inconclusive=int((~df.detectable & ~df.similar).sum()),
        similar5=int(df.similar5.sum()), inconclusive5=int((~df.detectable & ~df.similar5).sum()),
        off=len(off), off_differ=int(off.detectable.sum()), off_similar=int(off.similar.sum()),
        off_similar5=int(off.similar5.sum()),
        # smallest success gap detected with 80% power, by the normal approximation, before and after Holm
        mde=(statistics.NormalDist().inv_cdf(0.975) + z80) * df.se.median(),
        mde_holm=(statistics.NormalDist().inv_cdf(1 - 0.025 / m) + z80) * df.se.median(),
        cost_differ=int(df.cost_detectable.sum()), cost_holm=int(df.cost_holm.sum()))


def scopes() -> dict[str, pd.DataFrame]:
    df = comparisons()
    return {"swe": df[df.benchmark == "swe"], "tb2": df[df.benchmark == "tb2"], "tb4": df[df.benchmark == "tb4"],
            "core": df[df.benchmark.isin(CORE)], "science": df[df.benchmark == "science"]}


def harness_tax() -> dict:
    """The harness tax: the cost ratio of comparisons whose success rates are similar (SWE-bench Lite, TB2, TB4), with
    the numbers that Appendix B.1.4 gives about it."""
    core = comparisons()[comparisons().benchmark.isin(CORE)]
    tax = similar_comparisons()
    top = tax.loc[tax.tax.idxmax()]
    off = tax[~tax.floor_ceiling]
    top_off = off.loc[off.tax.idxmax()]
    beyond = lambda d: int((d.tax_lo > DRIFT + stats.EPS).sum())  # noqa: E731  (the whole interval beyond DRIFT)
    return dict(
        comparisons=len(tax), median=tax.tax.median(), gmean=float(np.exp(np.log(tax.tax).mean())),
        max=top.tax, max_ci=(top.tax_lo, top.tax_hi), max_at=(top.benchmark, top.model, top.dear, top.cheap),
        max_off=top_off.tax, max_off_ci=(top_off.tax_lo, top_off.tax_hi),
        max_off_at=(top_off.benchmark, top_off.model, top_off.dear, top_off.cheap),
        max_gap=tax.gap.abs().max(), dear=tax.dear.value_counts().to_dict(),
        detectable=int(tax.cost_detectable.sum()), holm=int(tax.cost_holm.sum()), beyond_drift=beyond(tax),
        beyond_drift_all=beyond(core))


def provider_harness(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """RQ2 (Section 5): each Claude and GPT-5.6 model in its provider's harness against the best alternative (the
    other harness with the higher success rate), and against Pi on cost."""
    rows = []
    for b in BENCHES:
        for m in models_of(b):
            own = data.PROVIDER.get(m)
            if own is None:
                continue
            others = [h for h in data.MAIN_HARNESSES if h != own]
            rate = {h: comparison(b, m, h, own, df).rate1 for h in others}
            best = max(others, key=lambda h: rate[h])  # a tie goes to the first in the paper's harness order
            alt = comparison(b, m, best, own, df)
            pi = comparison(b, m, own, "pi", df)
            rows.append(dict(benchmark=b, model=m, own=own, best=best, gap=alt.gap,
                             alt_leads=alt.detectable and alt.gap > 0, own_leads=alt.detectable and alt.gap < 0,
                             alt_leads_holm=alt.holm and alt.gap > 0, similar=alt.similar,
                             tasks_differ=alt.tasks_differ,
                             vs_pi=pi.ratio, vs_pi_detectable=pi.cost_detectable,
                             vs_pi_holm=pi.cost_holm))
    return pd.DataFrame(rows)


def task_all_or_none(bench: str = "tb2") -> pd.DataFrame:
    """Cases where a model passes a task in all three runs with one harness and in none with another (TB2)."""
    rows = []
    for m in models_of(bench):
        for h1, h2 in data.PAIRS:
            s1, s2 = per_task()[(bench, m, h1)], per_task()[(bench, m, h2)]
            for t in sorted(set(s1) & set(s2)):
                if {s1[t].rate, s2[t].rate} == {0, 1}:
                    one = s1[t].rate == 1
                    rows.append(dict(model=m, task=t, passes=h1 if one else h2, fails=h2 if one else h1))
    return pd.DataFrame(rows)


def interval_widths() -> dict:
    """Median half-widths (%) of the paired gap intervals and of the single-pair intervals, per benchmark."""
    df, c = comparisons(), pairs()
    out = {}
    for b in BENCHES:
        g = df[df.benchmark == b]
        out[b] = dict(gap95=((g.hi95 - g.lo95) / 2).median(), gap90=((g.hi90 - g.lo90) / 2).median(),
                      cell95=((c.loc[b].success_hi - c.loc[b].success_lo) / 2).median())
    return out


# -------------------------------------------------------------------------------------- harness vs. model spread


def at_floor_or_ceiling(a: float, b: float) -> bool:
    return (a < 0.10 and b < 0.10) or (a > 0.90 and b > 0.90)


def _effect_gaps(bench: str, off_floor_ceiling: bool, draws: int = 2000) -> dict[str, tuple]:
    """The gaps between pairs that differ only in harness (or only in model), with their bootstrap replicates.

    Success in percent; cost as the difference of log mean costs, over the pairs with a recorded cost on every task (on
    TB-Science, over the tasks where every pair has one, with their own task draws). With `off_floor_ceiling`, the
    comparisons whose two pairs both succeed below 10% or above 90% are left out.
    """
    cells = per_task()
    keys = [k for k in cells if k[0] == bench and k[2] in data.MAIN_HARNESSES]
    tasks = sorted(set.intersection(*(set(cells[k]) for k in keys)))
    cost_tasks = tasks
    if bench == "science":
        cost_tasks = [t for t in tasks if all(cells[k][t].cost is not None for k in keys)]
    succ = {k: np.array([float(cells[k][t].rate) for t in tasks]) for k in keys}
    cost = {k: np.array([cells[k][t].cost for t in cost_tasks]) for k in keys
            if all(cells[k][t].cost is not None for t in cost_tasks)}
    models = sorted({k[1] for k in keys})
    harness_pairs = [((bench, m, a), (bench, m, b)) for m in models for a, b in data.PAIRS]
    model_pairs = [((bench, a, h), (bench, b, h)) for h in data.MAIN_HARNESSES
                   for a, b in itertools.combinations(models, 2)]
    if off_floor_ceiling:
        harness_pairs = [p for p in harness_pairs if not at_floor_or_ceiling(succ[p[0]].mean(), succ[p[1]].mean())]
        model_pairs = [p for p in model_pairs if not at_floor_or_ceiling(succ[p[0]].mean(), succ[p[1]].mean())]
    idx = stats.bootstrap_rows(len(tasks), stats.rng_for("decomp", bench), draws)
    idx_cost = idx
    if len(cost_tasks) != len(tasks):
        idx_cost = stats.bootstrap_rows(len(cost_tasks), stats.rng_for("decomp_cost", bench), draws)

    def gaps(pairs_, arr, f, rows):
        return ([f(arr[a].mean(), arr[b].mean()) for a, b in pairs_],
                [f(arr[a][rows].mean(1), arr[b][rows].mean(1)) for a, b in pairs_])

    pct = lambda x, y: 100 * (x - y)  # noqa: E731
    logdiff = lambda x, y: np.log(x) - np.log(y)  # noqa: E731
    priced = lambda pairs_: [p for p in pairs_ if p[0] in cost and p[1] in cost]  # noqa: E731
    return dict(success_harness=gaps(harness_pairs, succ, pct, idx), success_model=gaps(model_pairs, succ, pct, idx),
                cost_harness=gaps(priced(harness_pairs), cost, logdiff, idx_cost),
                cost_model=gaps(priced(model_pairs), cost, logdiff, idx_cost))


def _spread(gaps: list, replicates: list) -> dict:
    """Noise-corrected SD of the effects behind pair gaps D with bootstrap variance v: E[D^2] = Delta^2 + v, and the
    difference of two effects with SD sigma has variance 2 sigma^2. Each bootstrap draw subtracts 2 mean(v), since the
    resampled gaps carry the sampling variance twice."""
    d, db = np.array(gaps), np.array(replicates)
    v = db.var(axis=1, ddof=1)
    sigma = math.sqrt(max(0.0, float((d ** 2).mean() - v.mean())) / 2)
    reps = np.sqrt(np.clip(((db ** 2).mean(0) - 2 * v.mean()) / 2, 0, None))
    return dict(pairs=len(d), sigma=sigma, ci95=tuple(np.percentile(reps, [2.5, 97.5])))


@cache
def effects(benches: tuple, off_floor_ceiling: bool = False) -> dict[str, dict]:
    """Harness and model spreads (noise-corrected SDs) of success rate (points) and log cost, pooling the pair gaps of
    `benches` (each benchmark with its own task draws, 2,000 per benchmark)."""
    acc = defaultdict(lambda: ([], []))
    for bench in benches:
        for name, (d, db) in _effect_gaps(bench, off_floor_ceiling).items():
            acc[name][0].extend(d)
            acc[name][1].extend(db)
    return {name: _spread(*v) for name, v in acc.items()}


# --------------------------------------------------------------------------------------------------------- tables


STUDY = {  # the requested reasoning effort and how the tasks were chosen (the paper's Study Design)
    "swe": ("high", "sampled"), "tb2": ("high", "sampled"), "tb4": ("max", "all CPU"), "science": ("max", "all")}


def table_study() -> pd.DataFrame:
    """Table 1 (tab:sec3-study): tasks, scored runs per task, models, effort and task selection on each benchmark."""
    e = data.end_to_end()
    rows = []
    for b in BENCHES:
        g = e[e.benchmark == b]
        n_pairs = g.groupby(["model", "harness"]).ngroups
        rows.append(dict(benchmark=b, tasks=g.task.nunique(), runs_per_task=len(g) // (g.task.nunique() * n_pairs),
                         models=g.model.nunique(), effort=STUDY[b][0], selection=STUDY[b][1]))
    df = pd.DataFrame(rows)
    body = [f"{data.BENCHMARKS[r.benchmark]} & ${r.tasks}\\times{r.runs_per_task}$ & {r.models} & {r.effort} & "
            f"{r.selection} \\\\" for r in df.itertuples()]
    style.write_table("table01_run_settings", tabular("@{}l c c c l@{}", [
        "\\textbf{Benchmark} & \\textbf{Runs} & \\textbf{Models} & \\textbf{Effort} & \\textbf{Tasks} \\\\"], body))
    return df


EXAMPLES = [("swe", "luna", "cc", "pi"), ("swe", "fable", "cc", "pi"), ("tb2", "opus48", "codex", "pi"),
            ("tb2", "sol", "codex", "pi"), ("tb2", "opus55", "cc", "codex"), ("tb4", "opus48", "codex", "pi"),
            ("science", "opus55", "cc", "pi")]


def table_examples() -> pd.DataFrame:
    """Table 2 (tab:sec3-examples): selected comparisons, where harnesses reach similar success rates at very different
    costs."""
    df = pd.DataFrame([comparison(*k) for k in EXAMPLES])
    body, last = [], None
    for r in df.itertuples():
        if r.benchmark != last:
            body += (["\\addlinespace[1pt]"] if last else []) + [
                f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{data.BENCHMARKS[r.benchmark]}}}}} \\\\"]
            last = r.benchmark
        ratio = bold(num(r.ratio, 1) + "$\\times$", r.cost_detectable)
        gap = bold(num(r.gap, 1, True), r.detectable)
        body.append(f"{data.full_name(r.model)} & {harnesses(r.h1, r.h2)} & {ratio} & {gap} \\\\")
    style.write_table("table02_selected_comparisons", tabular("@{}l l r r@{}", [
        " & & \\textbf{Cost} & \\textbf{Success} \\\\",
        "\\textbf{Model} & \\textbf{Harnesses} & \\textbf{ratio} & \\textbf{gap (\\%)} \\\\"], body))
    return df


def _pair_table(name: str, cell) -> list[str]:
    """Rows of a table with one line per model and one column per harness, in a block per benchmark."""
    body = []
    for i, b in enumerate(BENCHES):
        first = pairs().loc[(b, "fable", "cc")]
        tasks, runs = int(first.tasks), int(first.runs // first.tasks)
        body += (["\\midrule"] if i else []) + [
            f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{data.BENCHMARKS[b]} ({tasks} tasks $\\times$ {runs})}}}} \\\\"]
        body += [f"{data.full_name(m)} & " + " & ".join(cell(pairs().loc[(b, m, h)], b) for h in data.MAIN_HARNESSES)
                 + " \\\\" for m in models_of(b)]
    head = ["\\textbf{Model} & \\textbf{Claude Code} & \\textbf{Codex} & \\textbf{Pi} \\\\"]
    style.write_table(name, tabular("@{}l l l l@{}", head, body))
    return body


def table_success() -> pd.DataFrame:
    """Table 6 (tab:repro-results): every pair's success rate with its 95% interval; in brackets, on TB-Science, the
    rate with the passes that fetched benchmark material counted as failed."""
    def cell(r, b):
        changed = b == "science" and abs(r.success_material - r.success) > 1e-9
        bracket = f" [{num(r.success_material, 1)}]" if changed else ""
        return f"{num(r.success, 1)} ({num(r.success_lo, 1)}--{num(r.success_hi, 1)}){bracket}"
    _pair_table("table06_success_rates", cell)
    return pairs()


def table_costs() -> pd.DataFrame:
    """Table 7 (tab:repro-costs): every pair's mean cost per run (USD) with its 95% interval."""
    _pair_table("table07_costs", lambda r, b: f"{usd(r.cost)} ({usd(r.cost_lo)}--{usd(r.cost_hi)})")
    return pairs()


CONTRAST_ROWS = [
    ("Comparisons", "comparisons"), ("Success rates differ", "differ"), ("\\quad after Holm correction", "differ_holm"),
    ("Success rates equivalent within $\\pm$10\\%", "similar"),
    ("Neither different nor equivalent within $\\pm$10\\%", "inconclusive"),
    ("Success rates equivalent within $\\pm$5\\%", "similar5"),
    ("Neither different nor equivalent within $\\pm$5\\%", "inconclusive5"), None,
    ("Comparisons off the floor and ceiling", "off"), ("\\quad success rates differ", "off_differ"),
    ("\\quad success rates equivalent within $\\pm$10\\%", "off_similar"),
    ("\\quad success rates equivalent within $\\pm$5\\%", "off_similar5"), None,
    ("Smallest gap found with 80\\% power, normal approximation (\\%)", "mde"),
    ("\\quad after Holm correction", "mde_holm"), None,
    ("Costs differ", "cost_differ"), ("\\quad after Holm correction", "cost_holm")]


def table_contrasts() -> pd.DataFrame:
    """Table 11 (tab:repro-contrasts): the comparisons counted by outcome on each benchmark and pooled over the first
    three."""
    cols = {k: counts(v) for k, v in scopes().items()}

    def value(scope, key):
        if key == "mde_holm" and scope == "core":
            return "--"  # Holm runs within each benchmark
        v = cols[scope][key]
        return f"{v:.0f}" if key.startswith("mde") else str(v)
    body = ["\\midrule" if row is None else f"{row[0]} & " + " & ".join(value(s, row[1]) for s in cols) + " \\\\"
            for row in CONTRAST_ROWS]
    head = ["\\textbf{Comparisons of two harnesses} & " + two_lines("SWE-bench", "Lite") + " & \\textbf{TB2} & "
            "\\textbf{TB4} & " + two_lines("All", "three") + " & " + two_lines("TB-", "Science") + " \\\\"]
    style.write_table("table11_comparison_outcomes", tabular("@{}l r r r r r@{}", head, body))
    return pd.DataFrame(cols)


def table_detectable() -> pd.DataFrame:
    """Table 12 (tab:repro-detectable): every statistically detectable success gap, plus TB-Science's comparisons with
    Opus 5.5. Rows follow the models' short names within each benchmark, as the paper prints them."""
    df = comparisons()
    df = df[df.detectable | ((df.benchmark == "science") & (df.model == "opus55"))]
    df = df.assign(order=df.benchmark.map(BENCHES.index)).sort_values(["order", "model"], kind="stable")
    rows = [comparison(r.benchmark, r.model, r.h1, r.h2) if r.gap >= 0 else comparison(r.benchmark, r.model, r.h2, r.h1)
            for r in df.itertuples()]
    body = []
    for r in rows:
        gap = f"{num(r.gap, 1, True)} [{num(r.lo95, 1, True)}, {num(r.hi95, 1, True)}]"
        if not r.detectable:
            gap = f"\\begin{{tabular}}[t]{{@{{}}l@{{}}}}{gap}\\\\not statistically detectable\\end{{tabular}}"
        floor = " (floor)" if r.floor_ceiling else ""
        body.append(f"{data.BENCHMARKS[r.benchmark]} & {data.full_name(r.model)}{floor} & {harnesses(r.h1, r.h2)} & "
                    f"{num(r.rate1, 1)} vs.\\ {num(r.rate2, 1)} & {gap} & {r.p_holm:.2f} \\\\")
    head = ["\\textbf{Benchmark} & \\textbf{Model} & \\textbf{Harnesses} & \\textbf{Success rates (\\%)} & "
            + two_lines("Gap (\\%)", "[95\\% interval]") + " & " + two_lines("$p$ after", "Holm") + " \\\\"]
    style.write_table("table12_detectable_gaps", tabular("@{}l l l l l r@{}", head, body))
    return pd.DataFrame(rows)


def table_all_comparisons() -> pd.DataFrame:
    """Table 13 (tab:repro-all-comparisons): every comparison's cost ratio and success gap (bold: statistically
    detectable)."""
    df = comparisons().set_index(["benchmark", "model", "h1", "h2"])
    body = []
    for i, m in enumerate(data.MODELS):
        body += ["\\addlinespace[2pt]"] if i else []
        for j, (h1, h2) in enumerate(data.PAIRS):
            row = []
            for b in BENCHES:
                if (b, m, h1, h2) not in df.index:
                    row += ["--", "--"]
                    continue
                r = df.loc[(b, m, h1, h2)]
                row += [bold(num(r.ratio, 2) + "$\\times$", r.cost_detectable), bold(num(r.gap, 1, True), r.detectable)]
            body.append(f"{data.full_name(m) if j == 0 else ''} & {harnesses(h1, h2)} & " + " & ".join(row) + " \\\\")
    head = [" & & " + " & ".join(f"\\multicolumn{{2}}{{c{'@{}' if b == 'science' else ''}}}{{\\textbf{{{name}}}}}"
                                 for b, name in data.BENCHMARKS.items()) + " \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}",
            "\\textbf{Model} & \\textbf{Harnesses} & " + " & ".join(["\\textbf{Cost} & \\textbf{Success}"] * 4)
            + " \\\\"]
    style.write_table("table13_all_comparisons", tabular("@{}l l rr rr rr rr@{}", head, body))
    return df.reset_index()


def _equivalent_after_holm(df: pd.DataFrame, margin: float = 0.10) -> pd.Series:
    """Similar at +-margin after Holm correction of the two one-sided tests' p within each benchmark."""
    p = {}
    for r in df.itertuples():
        a, b = per_task()[(r.benchmark, r.model, r.h1)], per_task()[(r.benchmark, r.model, r.h2)]
        tasks = sorted(set(a) & set(b))
        d = np.array([float(a[t].rate) for t in tasks]) - np.array([float(b[t].rate) for t in tasks])
        draws = d[stats.bootstrap_rows(len(d), stats.rng_for("success", r.benchmark, r.model, r.h1, r.h2))].mean(1)
        p[r.Index] = max(np.mean(draws <= -margin + stats.EPS), np.mean(draws >= margin - stats.EPS))
    p = pd.Series(p)
    adjusted = p.groupby(df.benchmark).transform(lambda x: pd.Series(stats.holm(list(x)), index=x.index))
    return adjusted < stats.ALPHA


def margin_rules() -> dict[str, pd.Series]:
    """Rules for similar success rates, stricter and looser than the paper's (Table 16, tab:repro-margins)."""
    df = comparisons()[comparisons().benchmark.isin(CORE)]
    return {
        "90\\% interval within $\\pm$10\\% (main text)": df.similar,
        "90\\% interval within $\\pm$7.5\\%": similar_within(df, 7.5),
        "90\\% interval within $\\pm$5\\%": df.similar5,
        "95\\% interval within $\\pm$10\\%": similar_within(df, 10, "95"),
        "$\\pm$10\\%, after Holm correction": _equivalent_after_holm(df),
        "$\\pm$10\\%, off the floor and ceiling": df.similar & ~df.floor_ceiling,
        "Gap not statistically detectable": ~df.detectable,
        "Every comparison with costs": pd.Series(True, index=df.index),
    }


def table_margins() -> pd.DataFrame:
    """Table 16 (tab:repro-margins): the harness tax under each rule for similar success rates."""
    df = comparisons()[comparisons().benchmark.isin(CORE)]
    rows = []
    for rule, keep in margin_rules().items():
        sel = df[keep]
        rows.append(dict(rule=rule, comparisons=len(sel), **{b: int((sel.benchmark == b).sum()) for b in CORE},
                         largest_gap=sel.gap.abs().max(), median=sel.tax.median(), largest=sel.tax.max(),
                         detectable=int(sel.cost_detectable.sum()),
                         largest_ci95=max(sel.hi95.max(), -sel.lo95.min())))
    out = pd.DataFrame(rows)
    body = [f"{r.rule} & {r.comparisons} & ({r.swe} / {r.tb2} / {r.tb4}) & {num(r.largest_gap, 1)} & "
            f"{num(r.median, 2)}$\\times$ & {num(r.largest, 2)}$\\times$ & {r.detectable} \\\\"
            for r in out.itertuples()]
    head = [" & & & \\textbf{Largest} & \\multicolumn{2}{c}{\\textbf{Harness tax}} & \\textbf{Cost} \\\\",
            "\\cmidrule(lr){5-6}",
            "\\textbf{Rule} & \\multicolumn{2}{c}{\\textbf{Comparisons}} & \\textbf{gap} & \\textbf{median} & "
            "\\textbf{largest} & \\textbf{detectable} \\\\"]
    style.write_table("table16_similarity_rules", tabular("@{}l r c r r r r@{}", head, body))
    return out


# Published success rates (%): the leaderboards for the same model in its listed harness at max effort, and the
# published TB2.0 values in Claude Code (sources in the caption of the paper's Table 19, tab:repro-published).
PUBLISHED = {
    "tb4": [("opus55", "cc", 64.8, "$^{a}$"), ("fable", "cc", 44.5, ""), ("sol", "codex", 37.3, ""),
            ("opus48", "cc", 23.6, ""), ("luna", "codex", 17.3, "")],
    "science": [("opus55", "cc", 63.3, ""), ("sol", "codex", 22.4, ""), ("fable", "cc", 21.4, ""),
                ("opus48", "cc", 10.5, ""), ("kimi", "cc", 7.1, ""), ("luna", "codex", 3.3, "")],
    "tb2": [("sonnet", "cc", 51.9, "$^{c}$"), ("haiku", "cc", 27.5, "$^{d}$")],
}
SCIENCE_TOP, SWE_TOP = 68.1, 60.3  # the top leaderboard entries: GPT-6 Astra in Codex, and a repair system
PUBLISHED_HEAD = {
    "tb4": "TB4: leaderboard 66 tasks $\\times$ 5 runs; ours 63 $\\times$ 1",
    "science": "TB-Science: leaderboard 70 tasks $\\times$ 3 runs; ours 70 $\\times$ 1",
    "tb2": "TB2: published on all 89 tasks; ours on 30 tasks $\\times$ 3 runs",
    "swe": "SWE-bench Lite: leaderboard 300 tasks; ours 30 tasks $\\times$ 3 runs"}


def table_published() -> pd.DataFrame:
    """Table 19 (tab:repro-published): our success rates next to published ones (bold: our pair in the published
    harness)."""
    c = pairs()
    rows, body = [], []
    for i, b in enumerate(("tb4", "science", "tb2", "swe")):
        body += (["\\midrule"] if i else []) + [f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{PUBLISHED_HEAD[b]}}}}} \\\\"]
        if b == "science":
            body.append(f"Top entry$^{{b}}$ & {num(SCIENCE_TOP, 1)} (Codex) & -- & -- & -- \\\\")
        if b == "swe":
            s = c.loc["swe"].success
            body.append(f"Top entry$^{{e}}$ & {num(SWE_TOP, 1)} & \\multicolumn{{3}}{{c}}{{{num(s.min(), 1)}--"
                        f"{num(s.max(), 1)} (all {len(s)} pairs)}} \\\\")
            continue
        for m, h, value, note in PUBLISHED[b]:
            ours = []
            for hh in data.MAIN_HARNESSES:
                r = c.loc[(b, m, hh)]
                text = num(r.success, 1)
                if b == "science" and abs(r.success_material - r.success) > 1e-9:
                    text += f" [{num(r.success_material, 1)}]"
                ours.append(bold(text, hh == h))
            r = c.loc[(b, m, h)]
            rows.append(dict(benchmark=b, model=m, harness=h, published=value, ours=r.success,
                             inside=r.success_lo <= value <= r.success_hi))
            body.append(f"{data.full_name(m)}{note} & {num(value, 1)} ({data.HARNESSES[h]}) & " + " & ".join(ours)
                        + " \\\\")
    head = ["\\textbf{Model} & \\textbf{Published} & \\textbf{Claude Code} & \\textbf{Codex} & \\textbf{Pi} \\\\"]
    style.write_table("table19_published_scores", tabular("@{}l l r r r@{}", head, body))
    return pd.DataFrame(rows)


def published_checks() -> dict:
    """The facts that Appendix B.1.11 states next to Table 19: Opus 5.5's TB4 runs that a refusal ends, and TB2's tasks
    that TB2.1 changed. The Codex runs that pass after a retried refusal come from `codex_passes_after_refusal`."""
    e = data.end_to_end()
    opus = e[(e.benchmark == "tb4") & (e.model == "opus55") & (e.ending == "refusal")]
    tb2 = e[e.benchmark == "tb2"]
    changed = tb2.task.isin(TB21_CHANGED)
    return dict(refusals=opus.groupby("harness").size().to_dict(), refusals_passed=int(opus.score.sum()),
                tb21_tasks=int(tb2[changed].task.nunique()),
                tb21_changed=100 * tb2[changed].score.mean(), tb21_other=100 * tb2[~changed].score.mean())


def refused_requests_retried(run_key: str) -> int:
    """How often a Codex run's main log records a refused request. Codex treats the refusal, which the API gateway
    returns as an incomplete response with reason content_filter, like any dropped response and retries it up to five
    times. Table 3 counts the refusals of every harness; this is Codex's own record of them."""
    log = data.archive_files(run_key, ("agent/codex.txt",)).get("agent/codex.txt", b"")
    count = 0
    for line in log.splitlines():
        if b"content_filter" not in line or not line.startswith(b"{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        count += event.get("type") == "error" and "content_filter" in str(event.get("message"))
    return count


@cache
def codex_passes_after_refusal(bench: str, model: str) -> tuple[str, ...]:
    """The tasks whose Codex run passes after Codex retried a refused request (Figure 1's light purple, and
    Appendix B.1.11's "3 more Codex runs" with Opus 5.5 on TB4)."""
    e = data.end_to_end()
    runs = e[(e.benchmark == bench) & (e.model == model) & (e.harness == "codex") & (e.score == 1)]
    return tuple(sorted(r.task for r in runs.itertuples() if refused_requests_retried(r.run_key)))


# -------------------------------------------------------------------------------------------- the text's numbers


def text_numbers() -> dict:
    """Numbers that the Introduction, Section 4 (RQ1) and Section 5 (RQ2) state about the comparisons, with those of
    Appendix B.1.4."""
    df, tax = comparisons(), harness_tax()
    core, long_ = df[df.benchmark.isin(CORE)], df[df.benchmark.isin(("tb4", "science"))]
    prov = provider_harness()
    prov_core, prov_sci = prov[prov.benchmark.isin(CORE)], prov[prov.benchmark == "science"]
    flips = task_all_or_none()
    rates = {b: pairs().loc[b].success.unstack() for b in ("tb4", "science")}
    pi = frontier_membership()
    return dict(
        cost_differ=int(core.cost_detectable.sum()), cost_holm=int(core.cost_holm.sum()),
        success_differ=int(core.detectable.sum()), success_holm=int(core.holm.sum()), comparisons=len(core),
        similar=tax["comparisons"], similar_max_gap=tax["max_gap"], tax_median=tax["median"], tax_max=tax["max"],
        off_floor_similar=int((core.similar & ~core.floor_ceiling).sum()),
        long_differ=int(long_.detectable.sum()), long_comparisons=len(long_), long_holm=int(long_.holm.sum()),
        tb4_detectable_gaps=sorted(round(abs(g), 1) for g in df[(df.benchmark == "tb4") & df.detectable].gap),
        all_or_none=len(flips), all_or_none_top=flips.task.value_counts().head(1).to_dict(),
        pi_vs_others={b: {h: (rates[b].pi - rates[b][h]).mean() for h in ("cc", "codex")} for b in ("tb4", "science")},
        pi_dearer_than_cc=sorted((r.benchmark, r.model) for r in df.itertuples()
                                 if (r.h1, r.h2) == ("cc", "pi") and r.ratio < 1 and r.cost_detectable),
        provider_comparisons=len(prov_core), provider_leads=int(prov_core.own_leads.sum()),
        alternative_leads=int(prov_core.alt_leads.sum()), provider_similar=int(prov_core.similar.sum()),
        provider_dearer_than_pi=int((prov_core.vs_pi > 1).sum()),
        provider_dearer_detectable=int(((prov_core.vs_pi > 1) & prov_core.vs_pi_detectable).sum()),
        provider_dearer_holm=int(((prov_core.vs_pi > 1) & prov_core.vs_pi_holm).sum()),
        provider_cheaper_detectable=prov_core[(prov_core.vs_pi < 1) & prov_core.vs_pi_detectable][
            ["benchmark", "model", "vs_pi", "vs_pi_holm"]].to_dict("records"),
        science_provider_comparisons=len(prov_sci), science_provider_leads=int(prov_sci.own_leads.sum()),
        science_alternative_leads=int(prov_sci.alt_leads.sum()),
        science_alternative_leads_holm=int(prov_sci.alt_leads_holm.sum()),
        opus55_tb2_tasks_differ=int(comparison("tb2", "opus55", "codex", "cc").tasks_differ),
        pi_frontier=pi)


def frontier_membership() -> dict:
    """{benchmark: models with which Pi is on the frontier}, and TB-Science's whole frontier."""
    fronts = {b: frontier(points(per_task(), b)) for b in BENCHES}
    out = {b: sorted(m for m, h in fronts[b] if h == "pi") for b in BENCHES}
    out["science_frontier"] = sorted(fronts["science"])
    return out


# -------------------------------------------------------------------------------------------------------- figures


def _turns_and_parts() -> pd.DataFrame:
    """Claude Fable 5 on TB4: each harness's main-agent turns per run and its cost per run split into the prefix
    (instructions, tool definitions and task), the accumulated context (tool outputs and earlier responses) and the
    output, from the per-call records. Prompt text that the records do not split by part (`scaffold`) counts with
    the prefix, as in the paper's figure."""
    prefix = ("system", "harness_ctx", "scaffold", "tool_defs", "task")
    context = ("tool_output", "asst_text", "asst_tool_call", "asst_reasoning", "compaction_input")
    runs = []
    for run in data.percall_calls("tb4"):
        if run["model"] != "fable" or run["harness"] not in data.MAIN_HARNESSES:
            continue
        calls = run["calls"]
        runs.append(dict(harness=run["harness"], task=run["task"], turns=sum(c["role"] == "main" for c in calls),
                         prefix=sum(c["cost"][k] for c in calls for k in prefix),
                         context=sum(c["cost"][k] for c in calls for k in context),
                         output=sum(c["out_cost"] for c in calls)))
    return pd.DataFrame(runs)


RETRIED_TINT = 0.55  # Figure 1: Codex's passes after a retried refusal, in its purple mixed with this share of white


def figure_teaser() -> dict:
    """Figure 1 (fig:teaser): success rate, main-agent turns and cost per run of Claude Fable 5 in the three harnesses
    on TB4. Claude Code takes 1.3x Pi's turns and costs 2.1x as much, with no detectable success-rate gap. The light
    end of Codex's success bar is its passes after it retried a refused request."""
    runs = _turns_and_parts()
    order = list(data.MAIN_HARNESSES)
    c = pairs().loc["tb4"].xs("fable", level="model").loc[order]
    turns = runs.groupby("harness").turns.mean().loc[order]
    turns_ci = {}
    for h in order:
        x = runs[runs.harness == h].sort_values("task").turns.to_numpy(float)
        draws = x[stats.bootstrap_rows(len(x), stats.rng_for("turns", "tb4", "fable", h))].mean(1)
        turns_ci[h] = np.percentile(draws, [2.5, 97.5])
    parts = runs.groupby("harness")[["prefix", "context", "output"]].mean().loc[order]
    retried = codex_passes_after_refusal("tb4", "fable")
    solid = c.success - pd.Series({"codex": 100 * len(retried) / c.tasks["codex"]}).reindex(order, fill_value=0)
    out = dict(success=c.success.to_dict(), turns=turns.to_dict(), cost=c.cost.to_dict(), parts=parts,
               turns_ratio=turns["cc"] / turns["pi"], cost_ratio=c.cost["cc"] / c.cost["pi"],
               gap=comparison("tb4", "fable", "cc", "pi"), codex_passes_after_refusal=retried,
               success_without_them=solid.to_dict())

    fig, axes = plt.subplots(1, 3, figsize=(style.COLUMN, 1.05), gridspec_kw=dict(width_ratios=[1, 0.8, 1.3],
                                                                                    wspace=0.12))
    y = np.arange(3)
    ink = dict(color="#bdbdbd", lw=0.5)
    panels = [("Success rate", c.success, (c.success_lo, c.success_hi), lambda v: f"{v:.1f}%"),
              ("Turns", turns, zip(*(turns_ci[h] for h in order)), lambda v: f"{v:.0f}"),
              ("Cost per run", c.cost, (c.cost_lo, c.cost_hi), lambda v: f"${v:.2f}")]
    for ax, (title, values, (lo, hi), fmt) in zip(axes, panels):
        lo, hi = list(lo), list(hi)
        if title == "Cost per run":
            left = np.zeros(3)
            for part, label in (("prefix", "Prefix"), ("context", "Accumulated context"), ("output", "Output")):
                ax.barh(y, parts[part], left=left, height=0.62, color=PART_COLOR[part], label=label, zorder=3)
                left += parts[part].to_numpy()
        else:
            colors = [style.HARNESS_COLOR[h] for h in order]
            if title == "Success rate":  # the full rate in a light tint, the passes before any retried refusal on top
                ax.barh(y, values, height=0.62, color=[style.tint(x, RETRIED_TINT) for x in colors], zorder=3)
            ax.barh(y, solid if title == "Success rate" else values, height=0.62, color=colors, zorder=3)
        for k, v in enumerate(values):
            ax.text(v + 0.02 * max(hi), k, fmt(v), va="center", fontsize=6.5, color=style.INK)
            ax.plot([lo[k], hi[k]], [k + 0.42] * 2, zorder=2, **ink)
        ax.set_xlim(0, 1.35 * max(hi))
        ax.set_ylim(2.6, -0.6)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_yticks(y, [data.HARNESSES[h] for h in order] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0)
        style.grid(ax, "x")
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    axes[2].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}"))
    for ax, ratio in ((axes[1], out["turns_ratio"]), (axes[2], out["cost_ratio"])):
        ax.text(1.0, 1.02, f"{ratio:.1f}×", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                fontweight="bold", color="#b0126f")
    axes[0].text(-0.75, 1.02, data.MODELS["fable"], transform=axes[0].transAxes, fontsize=7.5, fontweight="bold",
                 va="bottom")
    fig.legend(*axes[2].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=3,
               fontsize=6.5, handlelength=1.0, columnspacing=0.9)
    style.save(fig, "figure01_fable5_tb4")
    return out


PANEL_LIMITS = {"swe": ((0.022, 2.4), (41, 110)), "tb2": ((0.028, 2.4), (26, 92)), "tb4": ((0.3, 50), (-6, 66)),
                "science": ((0.45, 80), (-6, 80))}
PANEL_TICKS = {"swe": (0.03, 0.1, 0.3, 1), "tb2": (0.03, 0.1, 0.3, 1), "tb4": (0.3, 1, 3, 10, 30),
               "science": (1, 3, 10, 30)}


def _bracket(ax, a, b, text, horizontal=True):
    """A double arrow between two points with a label (Figure 2's callouts)."""
    ax.annotate("", xy=a, xytext=b, arrowprops=dict(arrowstyle="<->", lw=0.65, color=style.INK, shrinkA=0, shrinkB=0),
                zorder=5)
    if horizontal:
        ax.text(math.sqrt(a[0] * b[0]), a[1], text, ha="center", va="bottom" if a[1] > 50 else "top",
                fontsize=7, fontweight="bold", color=style.INK)


def figure_pareto() -> dict:
    """Figure 2 (fig:sec3-pareto): success rate and cost per run of every pair on the four benchmarks, with the
    observed cost-success frontier. For a fixed model, harnesses often reach similar success rates at very different
    costs."""
    c = pairs()
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE, 3.9), gridspec_kw=dict(hspace=0.32, wspace=0.12))
    out = {}
    for ax, (i, b) in zip(axes.flat, enumerate(BENCHES)):
        pts = c.loc[b]
        (xlim, ylim), fr = PANEL_LIMITS[b], frontier(points(per_task(), b))
        out[b] = fr
        for (m, h), r in pts.iterrows():
            whisker = style.tint(style.MODEL_COLOR[m], 0.75)
            ax.plot([r.cost_lo, r.cost_hi], [r.success] * 2, color=whisker, lw=0.5, zorder=1)
            ax.plot([r.cost] * 2, [r.success_lo, r.success_hi], color=whisker, lw=0.5, zorder=1)
        xs, ys = [], []
        for j, k in enumerate(fr):
            xs += [pts.loc[k].cost, pts.loc[fr[j + 1]].cost if j + 1 < len(fr) else xlim[1]]
            ys += [pts.loc[k].success] * 2
        ax.plot(xs, ys, color=style.INK, lw=1.15, zorder=2)
        for (m, h), r in pts.sort_values("cost").iterrows():
            ax.scatter(r.cost, r.success, s=34, marker=HARNESS_MARKER[h], color=style.MODEL_COLOR[m],
                       edgecolors="white", linewidths=0.6, zorder=4 if (m, h) in fr else 3)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(PANEL_TICKS[b]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.set_title(f"({'abcd'[i]}) {data.BENCHMARKS[b]}", loc="left")
        style.grid(ax)
    swe, sci = c.loc["swe"], c.loc["science"]
    for m, dy in (("fable", 4.5), ("luna", -4.5)):
        a, b = swe.loc[(m, "pi")], swe.loc[(m, "cc")]
        name = data.MODELS[m] if m in data.CLAUDE else data.full_name(m)
        _bracket(axes[0, 0], (a.cost, a.success + dy), (b.cost, a.success + dy), f"{name}: {b.cost / a.cost:.1f}× cost")
    a, b = sci.loc[("opus55", "cc")], sci.loc[("opus55", "pi")]
    x = a.cost * 0.82
    _bracket(axes[1, 1], (x, a.success), (x, b.success), "", horizontal=False)
    for r in (a, b):
        axes[1, 1].text(x * 0.96, r.success, f"{r.success:.1f}%", ha="right", va="center", fontsize=6.6)
    axes[1, 1].text(a.cost, a.success + 5, data.MODELS["opus55"], ha="center", fontsize=7, fontweight="bold")
    fig.supxlabel("Cost per run (USD, log scale)", fontsize=7.5, y=0.0)
    fig.supylabel("Task success (%)", fontsize=7.5, x=0.06)
    models = [Line2D([], [], ls="", marker="o", color=style.MODEL_COLOR[m],
                     label=data.full_name(m) if m in data.GPT else data.MODELS[m]) for m in data.MODELS]
    shapes = [Line2D([], [], ls="", marker=HARNESS_MARKER[h], color="#4d4d4d",
                     label=data.HARNESSES[h]) for h in data.MAIN_HARNESSES]
    shapes.append(Line2D([], [], color=style.INK, lw=1.15, label="Observed cost–success frontier"))
    fig.legend(handles=models, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=8, handletextpad=0.2,
               columnspacing=1.0)
    fig.legend(handles=shapes, loc="lower center", bbox_to_anchor=(0.5, 0.945), ncol=4, handletextpad=0.3)
    style.save(fig, "figure02_cost_success_frontier")
    return out


def figure_per_model() -> pd.DataFrame:
    """Figure 9 (fig:repro-per-model): each model's cost per run and success rate in the three harnesses on all four
    benchmarks. For most models, the harnesses differ much more in cost than in success rate."""
    c = pairs()
    fig = plt.figure(figsize=(style.PAGE, 6.0))
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.36, 1, 1], wspace=0.13, hspace=0.3)
    bar = 0.27
    names = [("Claude\n" if m in data.CLAUDE else "GPT-5.6\n" if m in data.GPT else "")
             + data.MODELS[m].replace("GPT-5.6 ", "") for m in data.MODELS]
    for k, b in enumerate(BENCHES):
        row, col = divmod(k, 2)
        ax_c, ax_s = fig.add_subplot(grid[row, 3 * col]), fig.add_subplot(grid[row, 3 * col + 1])
        cmax = 1.25 * c.loc[b].cost.max()
        for ax, xmax in ((ax_c, cmax), (ax_s, 125)):
            ax.set_ylim(len(data.MODELS) - 0.5, -0.62)
            ax.set_xlim(0, xmax)
            style.grid(ax, "x")
            for i in range(1, len(data.MODELS)):
                ax.axhline(i - 0.5, color="#dcdcdc", lw=0.45, zorder=1)
        ax_c.set_yticks(range(len(names)), names, linespacing=1.05)
        ax_s.set_yticks(range(len(names)), [])
        ax_s.set_xticks([0, 25, 50, 75, 100])
        ax_c.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax_c.set_title("Cost per run (USD)", loc="left", fontsize=7, fontweight="normal")
        ax_s.set_title("Success rate (%)", loc="left", fontsize=7, fontweight="normal")
        first = c.loc[(b, "fable", "cc")]
        tasks, runs = int(first.tasks), int(first.runs // first.tasks)
        ax_c.text(-0.35, 1.09, f"({'abcd'[k]}) {data.BENCHMARKS[b]}: {tasks} tasks × {runs} run{'s' * (runs > 1)}",
                  transform=ax_c.transAxes, fontsize=7.8)
        for i, m in enumerate(data.MODELS):
            if (b, m, "cc") not in c.index:
                for ax in (ax_c, ax_s):
                    ax.text(0.03 * ax.get_xlim()[1], i, "not run", fontsize=6.4, color="#727272", va="center")
                continue
            for j, h in enumerate(data.MAIN_HARNESSES):
                r, yy = c.loc[(b, m, h)], i + (j - 1) * bar
                for ax, v, text, xmax in ((ax_c, r.cost, _short_usd(r.cost), cmax),
                                          (ax_s, r.success, f"{r.success:.1f}", 125)):
                    ax.barh(yy, v, height=bar * 0.86, color=style.HARNESS_COLOR[h], lw=0, zorder=3)
                    ax.text(v + 0.012 * xmax, yy, text, fontsize=6, va="center", color=style.TEXT, zorder=4)
    handles = [Patch(color=style.HARNESS_COLOR[h], label=data.HARNESSES[h] + (" CLI" if h == "codex" else ""))
               for h in data.MAIN_HARNESSES]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.995))
    style.save(fig, "figure09_cost_success_per_model")
    return c


def _short_usd(x: float) -> str:
    """The per-model figure's cost labels: three significant digits at most."""
    return f"{x:.3f}" if x < 0.1 else f"{x:.2f}" if x < 10 else f"{x:.1f}"


def figure_effects() -> dict:
    """Figure 4 (fig:sec3-effects): the spread of success rate and cost across harnesses (fixed model) and across
    models (fixed harness), as noise-corrected SDs. Harnesses change success rate far less than models do."""
    s = {b: effects((b,)) for b in BENCHES}
    s["pooled"] = effects(CORE)
    rows = [("pooled", "Pooled"), ("swe", "SWE-bench Lite"), ("tb2", "TB2"), ("tb4", "TB4"), ("science", "TB-Science")]
    fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(style.COLUMN, 2.1), sharey=True, gridspec_kw=dict(wspace=0.1))
    colors = {"harness": "#1f1f1f", "model": "#6f8fbf"}
    for i, (key, _) in enumerate(rows):
        for dy, who in ((-0.19, "harness"), (0.19, "model")):
            weight = "bold" if key == "pooled" else "normal"
            v = s[key][f"success_{who}"]["sigma"]
            ax_s.barh(i + dy, v, height=0.36, color=colors[who], zorder=3)
            ax_s.text(v + 0.6, i + dy, f"{v:.1f}", va="center", fontsize=7, fontweight=weight)
            f = math.exp(s[key][f"cost_{who}"]["sigma"])
            ax_c.barh(i + dy, f - 1, left=1, height=0.36, color=colors[who], zorder=3)
            ax_c.text(f * 1.04, i + dy, f"{f:.1f}×", va="center", fontsize=7, fontweight=weight)
    ax_s.axhspan(-0.5, 0.5, color="#f8e3a3", zorder=0)
    ax_c.axhspan(-0.5, 0.5, color="#f8e3a3", zorder=0)
    ratio = s["pooled"]["success_model"]["sigma"] / s["pooled"]["success_harness"]["sigma"]
    ax_s.text(0.97, 0.9, f"{ratio:.1f}×", transform=ax_s.transAxes, ha="right", fontsize=9, fontweight="bold")
    ax_s.set_yticks(range(len(rows)), [label for _, label in rows])
    ax_s.set_ylim(len(rows) - 0.5, -0.5)
    ax_s.set_xlim(0, 29)
    ax_s.set_xticks([0, 10, 20])
    ax_s.set_xlabel("SD (%)")
    ax_s.set_title("(a) Success rate", loc="left")
    ax_c.set_xscale("log")
    ax_c.set_xlim(1, 6)
    ax_c.xaxis.set_major_locator(FixedLocator([1, 2, 3, 4]))
    ax_c.xaxis.set_minor_locator(NullLocator())
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_c.set_xlabel("SD as a factor")
    ax_c.set_title("(b) Cost", loc="left")
    for ax in (ax_s, ax_c):
        style.grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=colors["harness"], label="Changing the harness"),
                        Patch(color=colors["model"], label="Changing the model")],
               loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    style.save(fig, "figure04_harness_vs_model_spread")
    return s
