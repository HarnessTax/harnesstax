"""Appendices B.1 and G.3: the statistics behind the harness comparison of Sections 4 and 5.

- Table 10 (App. B.1.5): tests of the two-harness comparisons per benchmark, and the smallest detectable gap.
- Table 14 (App. B.1.6): each pair of harnesses pooled over models, with a conditional logistic regression check.
- Table 15 (App. B.1.7): how much success and cost vary across harnesses, against how much they vary across models.
- Table 17 (App. B.1.9): the harness tax when both harnesses call the model in its provider's own API format.
- Table 18 (App. B.1.10): how often each pair stays on the cost-success frontier when the tasks are redrawn.
- Table 8 (App. B.1.2): success rates with the passes that fetched benchmark material counted as failed.
- Figure 10 and Table 20 (App. B.1.12): whether harnesses pass different tasks, beyond run-to-run noise.
- App. G.3: false positives of the tests on same-pair splits of the three runs per task.

The comparisons, task cells, frontiers and spreads are those of Sections 4 and 5 (`harness_comparison.py`).
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import numpy as np
import pandas as pd

from . import cursor_cli, data, stats, style
from .harness_comparison import (BENCHES, CORE, TB21_CHANGED, comparisons, count_as_failed, counts, effects, frontier,
                       interval_widths, is_native, models_of, per_task, points, provider_harness, scored_runs,
                       similar_comparisons, task_cells, two_lines)
from .style import num

ALL_HARNESSES = data.MAIN_HARNESSES + ("cursor",)
SPLITS = ((1, 2), (1, 3), (2, 3))  # two of a task's three runs against each other

# Random streams. The pooled tests and the task-difference tests seed their streams with numbers of their own. The
# stream names below are those of the paper's own analysis code, kept because a stream's draws depend on its name: read
# them as labels, not as descriptions.
POOLED_SEED = 20261027
TASK_TEST_SEED = 20261028
TASK_TEST_STREAMS = {  # row of Table 20 -> its stream name
    "swe": "swe/all",
    "tb2": "tb2/all",
    "tb2 gpt": "bc/all_runs/harness_3",
    "codex sets": "bc/all_runs/batches_4_codex",
    "tb2 without pypi-server": "rob/tb2/without_pypi_server",
    "tb2 without turn cap": "rob/tb2/turn_capped_runs_dropped",
    "tb2 unchanged in TB2.1": "rob/tb2/unchanged_in_tb21",
    "tb2 claude": "rob/tb2/claude_models_only",
    "tb2 gpt and kimi": "rob/tb2/gpt_and_kimi_only",
    "tb2 native": "rob/tb2/native_protocol_pairs",
    "tb2 opus55": "rob/tb2/opus55_same_day",
    "swe without scikit-learn-13241": "rob/swe/without_sklearn_13241",
    "swe without opus55 and kimi": "rob/swe/same_day_one_gateway",
    "swe claude": "rob/swe/claude_models_only",
    "swe gpt and kimi": "rob/swe/gpt_and_kimi_only",
    "swe native": "rob/swe/native_protocol_pairs",
}
LEAVE_ONE_OUT_STREAM = "{bench}/loo/{model}"  # Table 20, leaving out one model
SPLIT_TEST_STREAM = "aa/{bench}/{split}"  # the task-difference test on same-pair splits (App. G.3)


def split_stream(bench: str, model: str, harness: str, r1: int, r2: int) -> np.random.Generator:
    """The stream of App. G.3's tests on two runs of one pair ("aa" and "ALL" are parts of its name)."""
    return stats.rng_for("aa", bench, model, harness, "ALL", r1, r2)


def p_text(p: float) -> str:
    return "$<$0.001" if p < 0.001 else num(p, 3)


# ---------------------------------------------------------------------------------------------------------- Table 10


def tests_by_benchmark() -> pd.DataFrame:
    """Per benchmark: statistically detectable gaps before and after Holm, similar success rates, the smallest gap
    detected with 80% power (pointwise and under Holm), and the cost ratios (more expensive over cheaper harness)."""
    rows = []
    for bench in BENCHES:
        df = comparisons()[comparisons().benchmark == bench]
        n = counts(df)
        rows.append(dict(
            benchmark=bench, comparisons=n["comparisons"], success_detectable=n["differ"],
            success_holm=n["differ_holm"], similar=n["similar"], smallest_gap=n["mde"],
            smallest_gap_holm=n["mde_holm"], cost_detectable=n["cost_differ"], cost_holm=n["cost_holm"],
            ratio_median=df.tax.median(), ratio_min=df.tax.min(), ratio_max=df.tax.max()))
    return pd.DataFrame(rows).set_index("benchmark")


def table_tests() -> pd.DataFrame:
    """Table 10 (tab:repro-tests): tests of the two-harness comparisons per benchmark."""
    df = tests_by_benchmark()
    lines = [r"\begin{tabular}{@{}l r c r r c c@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{\textbf{Success rates}} & \multicolumn{2}{c@{}}{\textbf{Costs}} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
             rf"\textbf{{Benchmark}} & \textbf{{Comparisons}} & {two_lines('Differ /', 'after Holm')} & "
             rf"\textbf{{Equivalent}} & {two_lines('Smallest gap', 'found')} & {two_lines('Differ /', 'after Holm')} & "
             rf"{two_lines('Ratio: median', '(range)')} \\",
             r"\midrule"]
    for r in df.itertuples():
        lines.append(f"{data.BENCHMARKS[r.Index]} & {r.comparisons} & {r.success_detectable}/{r.success_holm} & "
                     f"{r.similar} & {num(r.smallest_gap, 1)}\\% & {r.cost_detectable}/{r.cost_holm} & "
                     f"{num(r.ratio_median, 2)} ({num(r.ratio_min, 1)}--{num(r.ratio_max, 1)}) \\\\")
    style.write_table("table10_tests_per_benchmark", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return df


# ---------------------------------------------------------------------------------------------------------- Table 14


def pooled_tests(cells: dict, cost: bool = True) -> dict[str, list[dict]]:
    """Each pair of harnesses pooled over the models both ran (App. G.3, pooled tests).

    Success: Pi's success rate minus the other harness's, averaged over models; exact sign-flip test that swaps the two
    harnesses on a task for every model at once. Cost: the geometric mean over models of the ratio of mean costs per
    run, on the tasks where both runs have a recorded cost; sign-flip test over 1,000,000 random patterns. Intervals:
    10,000 task-bootstrap draws, every model sharing each draw. Holm: across the eight success tests, across the two on
    TB4, and across the twelve cost tests.
    """
    benches = ("tb4", "swe", "tb2", "science")  # TB4 first: the question asked
    success, costs = [], []
    for bench in benches:
        tasks = sorted(set().union(*(cells[k] for k in cells if k[0] == bench and k[2] in data.MAIN_HARNESSES)))
        idx = stats.bootstrap_rows(len(tasks), stats.rng_for("pooled-bootstrap", bench, seed=POOLED_SEED))
        weights = np.zeros((stats.DRAWS, len(tasks)))
        np.add.at(weights, (np.arange(stats.DRAWS)[:, None], idx), 1.0)
        for other in ("cc", "codex"):
            success.append(_pooled_success(cells, bench, other, tasks, weights))
        if cost:
            costs += [_pooled_cost(cells, bench, a, b, tasks, weights)
                      for a, b in (("cc", "pi"), ("codex", "pi"), ("cc", "codex"))]
    for r, p in zip(success, stats.holm([r["p"] for r in success])):
        r["p_holm"] = p
    tb4 = [r for r in success if r["benchmark"] == "tb4"]
    for r, p in zip(tb4, stats.holm([r["p"] for r in tb4])):
        r["p_holm_tb4"] = p
    for r, p in zip(costs, stats.holm([r["p"] for r in costs])):
        r["p_holm"] = p
    return dict(success=success, cost=costs)


@cache
def scored_pooled() -> dict[str, list[dict]]:
    return pooled_tests(per_task())


def _pooled_success(cells, bench, other, tasks, weights) -> dict:
    models = [m for m in models_of(bench, "pi") if (bench, m, other) in cells]
    pos = {t: j for j, t in enumerate(tasks)}
    diff, shared = np.zeros((len(models), len(tasks))), np.zeros((len(models), len(tasks)))
    contribution = defaultdict(Fraction)
    for i, m in enumerate(models):
        pi, oth = cells[(bench, m, "pi")], cells[(bench, m, other)]
        common = sorted(set(pi) & set(oth))
        for t in common:
            diff[i, pos[t]] = float(pi[t].rate - oth[t].rate)
            shared[i, pos[t]] = 1.0
            contribution[t] += (pi[t].rate - oth[t].rate) / (len(models) * len(common))
    boot = ((weights @ diff.T) / (weights @ shared.T)).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(benchmark=bench, contrast=f"pi-{other}", models=len(models),
                estimate=100 * float(np.mean(diff.sum(1) / shared.sum(1))), ci95=(100 * lo, 100 * hi),
                p=stats.signflip_exact(list(contribution.values())))


def _pooled_cost(cells, bench, a, b, tasks, weights, patterns=1_000_000, chunk=50_000) -> dict:
    pos = {t: j for j, t in enumerate(tasks)}
    rows_a, rows_b = [], []
    for m in [m for m in models_of(bench, a) if (bench, m, b) in cells]:
        ta, tb = cells[(bench, m, a)], cells[(bench, m, b)]
        ca, cb = np.zeros(len(tasks)), np.zeros(len(tasks))
        for t in sorted(set(ta) & set(tb)):
            if ta[t].cost is not None and tb[t].cost is not None:
                ca[pos[t]], cb[pos[t]] = ta[t].cost, tb[t].cost
        rows_a.append(ca)
        rows_b.append(cb)
    ca, cb = np.array(rows_a), np.array(rows_b)
    point = float(np.mean(np.log(ca.sum(1) / cb.sum(1))))
    boot = np.exp(np.log((weights @ ca.T) / (weights @ cb.T)).mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # The geometric mean is not a sum over tasks, so the sign-flip test samples patterns (keep or swap each task).
    rng, hits, done = stats.rng_for("pooled-signflip", bench, seed=POOLED_SEED), 0, 0
    while done < patterns:
        keep = (rng.choice([-1.0, 1.0], size=(min(chunk, patterns - done), len(tasks))) > 0).astype(float)
        num_ = keep @ ca.T + (1 - keep) @ cb.T
        den = keep @ cb.T + (1 - keep) @ ca.T
        hits += int(np.sum(np.abs(np.log(num_ / den).mean(1)) >= abs(point) - 1e-12))
        done += len(keep)
    return dict(benchmark=bench, contrast=f"{a}/{b}", models=len(ca), estimate=math.exp(point), ci95=(lo, hi),
                p=(1 + hits) / (patterns + 1))


def conditional_logit(df: pd.DataFrame, bench: str) -> dict[str, dict]:
    """Run-level success on harness (Pi the reference), one stratum per task and model, which absorbs every task, model
    and task-model effect; standard errors clustered by task. Returns Pi's odds ratio against each other harness."""
    from statsmodels.discrete.conditional_models import ConditionalLogit

    d = df[(df["benchmark"] == bench) & df["harness"].isin(data.MAIN_HARNESSES)]
    d = d.sort_values(["model", "harness", "task", "replicate_or_slot"])
    y = d["score"].to_numpy()
    x = np.column_stack([d["harness"].eq("cc"), d["harness"].eq("codex")]).astype(float)
    groups = (d["task"] + "|" + d["model"]).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # strata without variation carry no information and are dropped
        model = ConditionalLogit(y, x, groups=groups)
        beta = np.asarray(model.fit(disp=0).params)
    first = dict.fromkeys(groups)  # statsmodels keeps the strata with variation, in order of first appearance
    kept = [g for g in first if np.std(y[groups == g]) > 0]
    by_task = defaultdict(lambda: np.zeros(2))
    for k, g in enumerate(kept):
        by_task[g.split("|")[0]] += model.score_grp(k, beta)
    bread = np.linalg.inv(-model.hessian(beta))
    meat = sum(np.outer(v, v) for v in by_task.values())
    se = np.sqrt(np.diag(bread @ meat @ bread))
    out = {}
    for j, h in enumerate(("cc", "codex")):
        z = beta[j] / se[j]
        out[h] = dict(odds_ratio=math.exp(-beta[j]), ci95=(math.exp(-beta[j] - 1.96 * se[j]),
                                                           math.exp(-beta[j] + 1.96 * se[j])),
                      p=math.erfc(abs(z) / math.sqrt(2)))
    return out


def table_pooled() -> dict:
    """Table 14 (tab:repro-pooled): pooled tests per benchmark, averaging each pair of harnesses across the models
    both ran."""
    res = dict(scored_pooled())
    logit = {b: conditional_logit(data.end_to_end(), b) for b in BENCHES}
    res["logit"] = logit
    names = {"pi-cc": r"Pi $-$ Claude Code", "pi-codex": r"Pi $-$ Codex", "cc/pi": "Claude Code / Pi",
             "codex/pi": "Codex / Pi", "cc/codex": "Claude Code / Codex"}
    lines = [r"\begin{tabular}{@{}l l r r l r r l@{}}", r"\toprule",
             r"\textbf{Benchmark} & \textbf{Harnesses} & \textbf{Models} & \textbf{Average} & \textbf{95\% interval} & "
             r"\textbf{$p$} & \textbf{$p$ after Holm} & \textbf{Odds ratio [95\% interval]} \\", r"\midrule",
             r"\multicolumn{8}{@{}l}{\emph{Success rate: Pi's minus the other harness's, averaged over models (\%)}} "
             r"\\"]
    for r in res["success"]:
        g = logit[r["benchmark"]][r["contrast"].split("-")[1]]
        lines.append(f"{data.BENCHMARKS[r['benchmark']]} & {names[r['contrast']]} & {r['models']} & "
                     f"{num(r['estimate'], 1, True)} & [{num(r['ci95'][0], 1, True)}, {num(r['ci95'][1], 1, True)}] & "
                     f"{p_text(r['p'])} & {p_text(r['p_holm'])} & {num(g['odds_ratio'], 2)} "
                     f"[{num(g['ci95'][0], 2)}, {num(g['ci95'][1], 2)}] \\\\")
    lines += [r"\midrule",
              r"\multicolumn{8}{@{}l}{\emph{Cost: ratio of mean cost per run, geometric mean over models}} \\"]
    for r in res["cost"]:
        lines.append(f"{data.BENCHMARKS[r['benchmark']]} & {names[r['contrast']]} & {r['models']} & "
                     f"{num(r['estimate'], 2)} & [{num(r['ci95'][0], 2)}, {num(r['ci95'][1], 2)}] & {p_text(r['p'])} & "
                     f"{p_text(r['p_holm'])} & \\\\")
    style.write_table("table14_pooled_over_models", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return res


# ---------------------------------------------------------------------------------------------------------- Table 15


def table_effects() -> dict[tuple, dict]:
    """Table 15 (tab:repro-effects): noise-corrected SD of success rate and log cost across harnesses (one model) and
    across models (one harness). Returns the spreads by (benchmarks, off the floor and ceiling)."""
    off = r"\quad off the floor and ceiling"
    rows = [("SWE-bench Lite", ("swe",), False), ("TB2", ("tb2",), False),
            ("SWE-bench Lite and TB2", ("swe", "tb2"), False), (off, ("swe", "tb2"), True), None,
            ("TB4", ("tb4",), False), (off, ("tb4",), True), None,
            (r"\textit{Pooled}", CORE, False), (off, CORE, True), None,
            ("TB-Science", ("science",), False)]
    lines = [r"\begin{tabular}{@{}l c c c c c c@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{Success rate: SD (\%)}} & "
             r"\multicolumn{3}{c@{}}{\textbf{Cost: SD of log cost}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"\textbf{Benchmark} & \textbf{Across harnesses} & \textbf{Across models} & \textbf{Ratio} & "
             r"\textbf{Across harnesses} & \textbf{Across models} & \textbf{Ratio} \\", r"\midrule"]
    res = {}
    for row in rows:
        if row is None:
            lines.append(r"\addlinespace")
            continue
        label, benches, off_floor_ceiling = row
        e = res[(benches, off_floor_ceiling)] = effects(benches, off_floor_ceiling)
        sh, sm, ch, cm = e["success_harness"], e["success_model"], e["cost_harness"], e["cost_model"]
        lines.append(f"{label} & {sh['sigma']:.1f} [{sh['ci95'][0]:.1f}, {sh['ci95'][1]:.1f}] & {sm['sigma']:.1f} "
                     f"[{sm['ci95'][0]:.1f}, {sm['ci95'][1]:.1f}] & {sh['sigma'] / sm['sigma']:.2f} & "
                     f"{ch['sigma']:.2f} [{ch['ci95'][0]:.2f}, {ch['ci95'][1]:.2f}] & {cm['sigma']:.2f} "
                     f"[{cm['ci95'][0]:.2f}, {cm['ci95'][1]:.2f}] & {ch['sigma'] / cm['sigma']:.2f} \\\\")
    style.write_table("table15_harness_vs_model_spread", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    return res


# ---------------------------------------------------------------------------------------------------------- Table 17


def same_pair_null() -> np.ndarray:
    """The harness tax between two runs of one pair: for each SWE-bench Lite and TB2 pair and each two of its three runs
    per task, the ratio of mean costs, more expensive over cheaper (144 splits)."""
    e = data.end_to_end()
    out = []
    for bench in ("swe", "tb2"):
        d = e[(e["benchmark"] == bench) & data.has_cost(e)]
        by_pair = defaultdict(lambda: defaultdict(dict))  # (model, harness) -> task -> run number -> cost
        for r in d.itertuples():
            by_pair[(r.model, r.harness)][r.task][int(r.replicate_or_slot)] = r.cost_usd
        for by_task in by_pair.values():
            for r1, r2 in SPLITS:
                tasks = [t for t, v in by_task.items() if r1 in v and r2 in v]
                c1, c2 = np.mean([by_task[t][r1] for t in tasks]), np.mean([by_task[t][r2] for t in tasks])
                out.append(max(c1 / c2, c2 / c1))
    return np.array(out)


def native_tax() -> dict:
    """The comparisons where both harnesses call the model in its provider's API format, their harness tax, and the
    same-pair null (whose log ratios, divided by sqrt(3), scale it to three runs per task)."""
    df = comparisons()
    rows = df[[is_native(a, m) and is_native(b, m) for a, b, m in zip(df.h1, df.h2, df.model)]]
    similar = list(rows[rows.similar].tax)
    core = list(rows[rows.similar & (rows.benchmark != "science")].tax)
    null = same_pair_null()
    p95, p95_scaled = np.percentile(null, 95), math.exp(np.percentile(np.log(null), 95) / math.sqrt(3))
    resampled = np.median(stats.rng_for("tax-null").choice(null, size=(100_000, len(similar)), replace=True), axis=1)
    return dict(rows=rows, median=float(np.median(similar)), similar=len(similar), range=(min(similar), max(similar)),
                core_median=float(np.median(core)), core_similar=len(core),
                null_splits=len(null), null_median=float(np.median(null)), null_p95=float(p95),
                null_median_scaled=math.exp(np.median(np.log(null)) / math.sqrt(3)), null_p95_scaled=p95_scaled,
                above_p95=sum(t > p95 for t in similar), above_p95_scaled=sum(t > p95_scaled for t in similar),
                resampled_medians_reaching=int((resampled >= np.median(similar)).sum()))


def table_native_tax() -> dict:
    """Table 17 (tab:repro-r5-tax): the harness tax when both harnesses call the model in its provider's own API
    format."""
    res = native_tax()
    lines = [r"\begin{tabular}{@{}l l l c c l@{}}", r"\toprule",
             r"\textbf{Benchmark} & \textbf{Model} & \textbf{More expensive / cheaper} & \textbf{Success (\%)} & "
             r"\textbf{Equivalent} & \textbf{Cost ratio [95\%]} \\", r"\midrule"]
    for r in res["rows"].itertuples():
        rate_dear, rate_cheap = (r.rate1, r.rate2) if r.ratio >= 1 else (r.rate2, r.rate1)
        lines.append(f"{data.BENCHMARKS[r.benchmark]} & {data.full_name(r.model)} & {data.HARNESSES[r.dear]} / "
                     f"{data.HARNESSES[r.cheap]} & {rate_dear:.1f} / {rate_cheap:.1f} & "
                     f"{'yes' if r.similar else 'no'} & {r.tax:.2f}$\\times$ [{r.tax_lo:.2f}, {r.tax_hi:.2f}] \\\\")
    lines += [r"\midrule",
              rf"\multicolumn{{5}}{{@{{}}l}}{{Median over the {res['similar']} comparisons with equivalent success}} & "
              rf"{res['median']:.2f}$\times$ \\",
              rf"\multicolumn{{5}}{{@{{}}l}}{{Same-pair null, two runs of one pair ({res['null_splits']} splits): "
              rf"median; 95th percentile}} & {res['null_median']:.2f}$\times$; {res['null_p95']:.2f}$\times$ \\",
              r"\multicolumn{5}{@{}l}{Same-pair null scaled to three runs per task: median; 95th percentile} & "
              rf"{res['null_median_scaled']:.2f}$\times$; {res['null_p95_scaled']:.2f}$\times$ \\",
              r"\bottomrule", r"\end{tabular}"]
    style.write_table("table17_native_api_formats", "\n".join(lines) + "\n")
    return res


# ---------------------------------------------------------------------------------------------------------- Table 18


def frontier_mask(s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(draws x pairs) True where no other pair costs no more, succeeds at least as often, and is better in one."""
    si, ci, sj, cj = s[:, :, None], c[:, :, None], s[:, None, :], c[:, None, :]
    dominated = (cj <= ci + 1e-12) & (sj >= si - 1e-12) & ((cj < ci - 1e-12) | (sj > si + 1e-12))
    return ~dominated.any(axis=2)


def frontier_shares(bench: str, draws: int = stats.DRAWS) -> dict:
    """How often each pair lies on the frontier when the tasks are redrawn (one draw shared by every pair), and whether
    it lies on the observed frontier. Success averages every task; cost averages the tasks whose run has a recorded
    cost, as the plotted points do."""
    cells = per_task()
    keys = sorted(k for k in cells if k[0] == bench and k[2] in data.MAIN_HARNESSES)
    tasks = sorted(set.intersection(*(set(cells[k]) for k in keys)))
    succ = np.array([[float(cells[k][t].rate) for t in tasks] for k in keys])
    priced = np.array([[cells[k][t].cost is not None for t in tasks] for k in keys])
    cost = np.array([[cells[k][t].cost or 0.0 for t in tasks] for k in keys])
    idx = stats.bootstrap_rows(len(tasks), stats.rng_for("frontier", bench), draws)
    w = np.zeros((draws, len(tasks)))
    np.add.at(w, (np.arange(draws)[:, None], idx), 1.0)
    on = frontier_mask((w @ succ.T) / len(tasks), (w @ (cost * priced).T) / (w @ priced.T))
    observed = set(frontier(points(cells, bench)))
    out = dict(pairs={(m, h): dict(rate=float(on[:, i].mean()), observed=(m, h) in observed)
                      for i, (_, m, h) in enumerate(keys)})
    for h in data.MAIN_HARNESSES:
        cols = [i for i, k in enumerate(keys) if k[2] == h]
        not_luna = [i for i in cols if keys[i][1] != "luna"]
        out[h] = dict(any_but_luna=float(on[:, not_luna].any(1).mean()), mean_pairs=float(on[:, cols].sum(1).mean()))
    return out


def table_frontier() -> dict:
    """Table 18 (tab:repro-r5-frontier): how often each pair lies on the cost-success frontier when the tasks are
    redrawn."""
    res = {b: frontier_shares(b) for b in BENCHES}

    def pct(r):  # never round a rate below 100% (or above 0%) to 100 (or 0)
        return "$>$99" if 0.995 <= r < 1 else "$<$1" if 0 < r < 0.005 else f"{100 * r:.0f}"

    two = r"\begin{tabular}[b]{@{}c@{}}\textbf{Claude}\\\textbf{Code}\end{tabular}"
    lines = [r"\begin{tabular}{@{}l rrr rrr rrr rrr@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{data.BENCHMARKS[b]}}}}}" for b in BENCHES)
             + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
             r"\textbf{Model}" + rf" & {two} & \textbf{{Codex}} & \textbf{{Pi}}" * 4 + r" \\", r"\midrule"]
    for m in data.MODELS:
        row = []
        for b in BENCHES:
            for h in data.MAIN_HARNESSES:
                v = res[b]["pairs"].get((m, h))
                cell = "{--}" if v is None else pct(v["rate"])
                row.append(rf"\textbf{{{cell}}}" if v and v["observed"] else cell)
        lines.append(f"{data.full_name(m)} & " + " & ".join(row) + r" \\")
    lines += [r"\midrule",
              r"\begin{tabular}[t]{@{}l@{}}Any pair but its Luna\\pair on the frontier\end{tabular} & "
              + " & ".join(pct(res[b][h]["any_but_luna"]) for b in BENCHES for h in data.MAIN_HARNESSES) + r" \\",
              "Pairs on the frontier (mean) & "
              + " & ".join(f"{res[b][h]['mean_pairs']:.1f}" for b in BENCHES for h in data.MAIN_HARNESSES) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    style.write_table("table18_frontier_stability", "\n".join(lines) + "\n")
    return res


# ----------------------------------------------------------------------------------------- App. G.3: false positives


def calibration() -> dict[str, dict]:
    """The tests applied to two runs of the same pair (run 1 vs. 2, 1 vs. 3, 2 vs. 3 on SWE-bench Lite and TB2), as if
    they came from two harnesses: how often each flags a success or cost gap that cannot be real."""
    df = data.end_to_end()
    out = {}
    for bench in ("swe", "tb2"):
        d = df[df["benchmark"] == bench]
        n = defaultdict(int)
        for (m, h), g in d.groupby(["model", "harness"]):
            by = {(r.task, int(r.replicate_or_slot)): r for r in g.itertuples()}
            tasks = sorted(g["task"].unique())
            for r1, r2 in SPLITS:
                diff = np.array([by[(t, r1)].score - by[(t, r2)].score for t in tasks], float)
                rng = split_stream(bench, m, h, r1, r2)
                lo, hi = np.percentile(diff[stats.bootstrap_rows(len(tasks), rng)].mean(1), [2.5, 97.5])
                if not np.allclose(diff, 0):  # the paper's analysis drew a Monte Carlo sign-flip test here, which
                    rng.choice([-1.0, 1.0], size=(stats.DRAWS, len(tasks)))  # moves the stream for the cost draws
                n["splits"] += 1
                n["success_bootstrap"] += bool(lo > stats.EPS or hi < -stats.EPS)
                n["success_signflip"] += stats.signflip_exact(diff.astype(int)) < stats.ALPHA
                c1 = np.array([by[(t, r1)].cost_usd for t in tasks])
                c2 = np.array([by[(t, r2)].cost_usd for t in tasks])
                rows = stats.bootstrap_rows(len(tasks), rng)
                lo, hi = np.percentile(c1[rows].mean(1) / c2[rows].mean(1), [2.5, 97.5])
                n["cost_bootstrap"] += bool(lo > 1 + stats.EPS or hi < 1 - stats.EPS)
                n["cost_signflip"] += stats.signflip_cost(c1 - c2) < stats.ALPHA
        out[bench] = dict(n)
    out["all"] = {k: out["swe"][k] + out["tb2"][k] for k in out["swe"]}
    return out


# ------------------------------------------------------------------------------------- tab:repro-reward-hacking


def verdicts(df: pd.DataFrame) -> dict[tuple, dict[str, bool]]:
    return {(r.benchmark, r.model, r.h1, r.h2): dict(detectable=bool(r.detectable), similar=bool(r.similar),
                                                     similar5=bool(r.similar5)) for r in df.itertuples()}


def observed_frontier(cells: dict, bench: str, harnesses=data.MAIN_HARNESSES) -> set[tuple]:
    return set(frontier(points(cells, bench, harnesses)))


def provider_trails(df: pd.DataFrame, bench: str) -> list[str]:
    """Models whose provider's harness trails its best alternative by a statistically detectable gap."""
    p = provider_harness(df)
    return list(p[(p.benchmark == bench) & p.alt_leads].model)


def material_passes() -> set[str]:
    """The scored passes that fetched benchmark material (the runs table's `benchmark_material` flags): 11 runs."""
    runs = scored_runs()
    return set(runs.run_key[runs["benchmark_material"].fillna("").ne("") & (runs["score"] == 1)])


def sensitivity(flagged: set[str]) -> dict:
    """Which results move when the passes `flagged` (run keys) count as failed (App. B.1.2): the comparisons of the
    end-to-end study and of Cursor CLI, the pooled tests, the frontiers, the harness tax, and whether the provider's
    harness trails its best alternative on TB-Science. `pairs` lists each pair with flagged passes."""
    runs = scored_runs()
    before_cells = per_task()
    after_cells = task_cells(runs.assign(score=runs["score"].where(~runs["run_key"].isin(flagged), 0)))
    before, after = comparisons(), comparisons(after_cells)
    v0 = verdicts(before) | verdicts(cursor_cli.comparisons())
    v1 = verdicts(after) | verdicts(cursor_cli.comparisons(after_cells))
    changed = {k: {name: v1[k][name] for name in v0[k] if v0[k][name] != v1[k][name]} for k in v0}
    changed = {k: v for k, v in changed.items() if v}
    flagged = runs[runs["run_key"].isin(flagged) & (runs["score"] == 1)]
    frontiers = {(b, with_cursor): (observed_frontier(before_cells, b, hs), observed_frontier(after_cells, b, hs))
                 for b in BENCHES for with_cursor, hs in ((False, data.MAIN_HARNESSES), (True, ALL_HARNESSES))}
    pairs = []
    for (b, m, h), g in flagged.groupby(["benchmark", "model", "harness"]):
        passes = sum(c.passes for c in before_cells[(b, m, h)].values())
        runs = sum(c.runs for c in before_cells[(b, m, h)].values())
        moves = {k: v for k, v in sorted(changed.items(), key=lambda kv: (kv[0][2] == "cursor", kv[0]))
                 if k[0] == b and k[1] == m and h in k[2:]}
        frontier_moves = any((m, h) in old ^ new for (fb, _), (old, new) in frontiers.items() if fb == b)
        pairs.append(dict(benchmark=b, model=m, harness=h, flagged=len(g), rate=100 * passes / runs,
                          rate_failed=100 * (passes - len(g)) / runs, moves=moves, frontier_moves=frontier_moves))
    pairs.sort(key=lambda p: (BENCHES.index(p["benchmark"]), ALL_HARNESSES.index(p["harness"]),
                              list(data.MODELS).index(p["model"])))
    pooled_after = pooled_tests(after_cells, cost=False)["success"]
    pooled = {(r0["benchmark"], r0["contrast"]): (r0["p"] < stats.ALPHA, r1["p"] < stats.ALPHA,
                                                  r0["p_holm"] < stats.ALPHA, r1["p_holm"] < stats.ALPHA)
              for r0, r1 in zip(scored_pooled()["success"], pooled_after)}
    return dict(pairs=pairs, changed=changed, comparisons=after, frontiers=frontiers, pooled=pooled,
                tax=(list(similar_comparisons(before).tax), list(similar_comparisons(after).tax)),
                native_tax=(list(similar_comparisons(before, BENCHES, True).tax),
                            list(similar_comparisons(after, BENCHES, True).tax)),
                science_trails=(provider_trails(before, "science"), provider_trails(after, "science")))


def reward_hacking() -> dict:
    """App. B.1.2: what moves when the 11 passes that fetched benchmark material count as failed (`sensitivity`)."""
    return sensitivity(material_passes())


def refusal_sensitivity() -> dict:
    """App. B.1.2: what moves when the 19 passes after a refused response (refusals.py) count as failed, and when they
    and the 11 passes that fetched benchmark material all do."""
    from . import refusals

    after_refusal = set(refusals.passes_after_refusal().index)
    return dict(refusal=sensitivity(after_refusal), both=sensitivity(after_refusal | material_passes()))


def outside_model_calls() -> dict:
    """The one pass whose agent called a model outside its harness (Codex with Sonnet 4.6 on TB2) counted as failed:
    the comparisons whose verdict moves, and the harness tax."""
    after = comparisons(task_cells(count_as_failed(data.end_to_end(), "outside_model_calls")))
    v0, v1 = verdicts(comparisons()), verdicts(after)
    return dict(moved={k: v1[k] for k in v0 if v0[k] != v1[k]}, comparisons=after,
                tax=list(similar_comparisons(after).tax))


def _moves_text(pair: dict) -> str:
    """The comparisons of a pair whose verdict moves, grouped by the new verdict."""
    phrase = {("detectable", True): "statistically detectable",
              ("detectable", False): "no longer statistically detectable",
              ("similar", True): "similar", ("similar", False): "no longer similar",
              ("similar5", True): r"similar at $\pm$5\%", ("similar5", False): r"no longer similar at $\pm$5\%"}
    grouped = defaultdict(list)
    for (_, _, a, b), moved in pair["moves"].items():
        other = b if a == pair["harness"] else a
        for name in ("detectable", "similar", "similar5"):
            if name in moved and not (name == "similar5" and "similar" in moved):
                grouped[phrase[(name, moved[name])]].append(other)
    parts = []
    for text, hs in grouped.items():
        names = " and ".join(data.HARNESSES[h] for h in sorted(set(hs), key=ALL_HARNESSES.index))
        parts.append(rf"vs.\ {names}: {text}")
    if pair["frontier_moves"]:
        parts.append("frontier membership changes")
    return "; ".join(parts) or "none"


def _summary_text(res: dict) -> str:
    """The last column of Table 8's two summary rows: the verdicts that move among the three harnesses (and with Cursor
    CLI), the frontiers without Cursor CLI, the harness tax and the pooled tests."""
    main = [moved for key, moved in res["changed"].items() if "cursor" not in key]
    detectable = sum("detectable" in moved for moved in main)
    similar = sum(("similar" in moved or "similar5" in moved) and "detectable" not in moved for moved in main)
    parts = ([f"{detectable} statistically detectable gap{'s' if detectable > 1 else ''}"] if detectable else []) + \
        ([f"{similar} \\emph{{similar}} verdict{'s' if similar > 1 else ''}"] if similar else [])
    text = " and ".join(parts) + (" change" if detectable + similar > 1 else " changes") if parts else \
        "no comparison changes"
    with_cursor = sum("cursor" in key for key in res["changed"])
    if with_cursor:
        text += f" (and {with_cursor} with Cursor CLI)"
    for b in BENCHES:
        old, new = res["frontiers"][(b, False)]
        for verb, pairs in (("loses", old - new), ("gains", new - old)):
            for m, h in sorted(pairs):
                model = data.short_name(m).removeprefix("GPT-5.6 ")
                text += f"; {data.BENCHMARKS[b]}'s frontier {verb} {data.HARNESSES[h]} $\\times$ {model}"
    before, after = res["tax"]
    if sorted(before) != sorted(after):
        text += (f"; median harness tax {np.median(before):.2f}$\\times$ $\\to$ {np.median(after):.2f}$\\times$ "
                 f"({len(before)} $\\to$ {len(after)} comparisons)")
    if all(v[0] == v[1] and v[2] == v[3] for v in res["pooled"].values()):
        text += "; no pooled test changes"
    return text


def table_reward_hacking() -> dict:
    """Table 8: each pair's success rate with its passes that fetched benchmark material counted as failed, and the
    comparisons whose outcome changes; then two summary rows that count as failed the passes after a refused response,
    and those together with the passes that fetched benchmark material."""
    res = reward_hacking()
    lines = [r"\begin{tabularx}{\textwidth}{@{}l l r r r >{\raggedright\arraybackslash}X@{}}", r"\toprule",
             r" & & \textbf{Flagged} & \multicolumn{2}{c}{\textbf{Success rate (\%)}} & \\", r"\cmidrule(lr){4-5}",
             r"\textbf{Benchmark} & \textbf{Pair} & \textbf{passes} & \textbf{Verifier} & \textbf{Flagged as failed} & "
             r"\textbf{Comparisons whose outcome changes} \\", r"\midrule"]
    for p in res["pairs"]:
        p["text"] = _moves_text(p)
        model = data.short_name(p["model"]).removeprefix("GPT-5.6 ")
        lines.append(f"{data.BENCHMARKS[p['benchmark']]} & {data.HARNESSES[p['harness']]} $\\times$ {model} & "
                     f"{p['flagged']} & {p['rate']:.1f} & {p['rate_failed']:.1f} & {p['text']} \\\\")
    res.update(refusal_sensitivity())
    lines.append(r"\midrule")
    for name, label in (("refusal", "Passes after a refused response"), ("both", "Both groups")):
        pairs = res[name]["pairs"]
        lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{label} ({len(pairs)} pairs)}}}} & "
                     f"{sum(p['flagged'] for p in pairs)} & -- & -- & {_summary_text(res[name])} \\\\")
    style.write_table("table08_reward_hacking", "\n".join(lines + [r"\bottomrule", r"\end{tabularx}"]) + "\n")
    return res


# -------------------------------------------------------------------------------------------- Figure 10 and Table 20

# The interaction statistic and its exact conditional null (App. G.3, task-by-harness interaction test). For one
# model, Y[t, h] runs of N[t, h] pass on task t in harness h (or in another arm: a set of runs, a group of runs).

NULL_DRAWS, CHAIN_STEPS, BOOT_DRAWS = 4000, 1500, 4000


def residuals(p: np.ndarray) -> np.ndarray:
    """Pass rates (..., tasks, arms) minus task and arm means."""
    return p - p.mean(-1, keepdims=True) - p.mean(-2, keepdims=True) + p.mean((-2, -1), keepdims=True)


def interaction(y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The interaction sum of squares of the pass rates; y may carry leading axes of draws."""
    return (residuals(y / n) ** 2).sum((-2, -1))


def three_vs_zero(y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Cases where one arm passes all of its runs of a task (at least two) and another arm passes none."""
    full, zero = (y == n) & (n >= 2), (y == 0) & (n >= 2)
    arms = y.shape[-1]
    return sum(((full[..., h] & zero[..., g]) | (zero[..., h] & full[..., g])).sum(-1)
               for h in range(arms) for g in range(h + 1, arms))


def permutation_mean(y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The interaction's mean when each task's runs are shuffled across arms, in closed form; y may carry leading axes.

    The arm rates of a task with N runs and pass share q are sample means drawn without replacement, with variance
    s2 (N - n)/(n (N - 1)) and covariance -s2/(N - 1), s2 = q(1 - q); the mean is (1 - 1/T) sum_t tr(M S_t),
    M = I - J/H.
    """
    tasks, arms = n.shape[-2:]
    total, k = n.sum(-1), y.sum(-1)
    s2 = (k / total) * (1 - k / total)
    with np.errstate(divide="ignore", invalid="ignore"):
        diag = s2[..., None] * (total[..., None] - n) / (n * (total[..., None] - 1))
        trace = diag.sum(-1)
        per_task_ = trace - (trace - (arms * arms - arms) * s2 / (total - 1)) / arms
    return (1 - 1 / tasks) * np.where(total >= 2, per_task_, 0.0).sum(-1)


def _chain(y: np.ndarray, n: np.ndarray, steps: int, rng, rows: np.ndarray) -> np.ndarray:
    """Metropolis steps on many tables at once (y: chains x tasks x arms, changed in place), keeping every task total
    and arm total. A step moves one pass around a cycle of L = 2-4 cells: L distinct informative tasks t_i and L arms
    h_i, y[t_i, h_i] - 1 and y[t_i, h_i+1] + 1. The target is prod C(n, y): every arrangement of runs is equally
    likely. The proposal is symmetric, and C(n, y-1)/C(n, y) = y/(n-y+1), C(n, y+1)/C(n, y) = (n-y)/(y+1)."""
    chains, _, arms = y.shape
    longest = min(arms, len(rows), 4)
    if longest < 2:
        return y
    ci = np.arange(chains)
    nf = n.astype(float)
    for _ in range(steps):
        length = rng.integers(2, longest + 1)
        t = rows[np.argsort(rng.random((chains, len(rows))), axis=1)[:, :length]]
        h = np.argsort(rng.random((chains, arms)), axis=1)[:, :length]
        g = np.roll(h, -1, axis=1)
        ratio, valid = np.ones(chains), np.ones(chains, bool)
        for i in range(length):
            yd, nd = y[ci, t[:, i], h[:, i]], nf[t[:, i], h[:, i]]
            yi, ni = y[ci, t[:, i], g[:, i]], nf[t[:, i], g[:, i]]
            valid &= (yd >= 1) & (yi <= ni - 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio *= np.where(valid, (yd / (nd - yd + 1)) * ((ni - yi) / (yi + 1)), 0.0)
        accept = valid & (rng.random(chains) < ratio)
        if accept.any():
            a = ci[accept]
            for i in range(length):
                y[a, t[accept, i], h[accept, i]] -= 1
                y[a, t[accept, i], g[accept, i]] += 1
    return y


def null_tables(y: np.ndarray, n: np.ndarray, draws: int, rng, steps: int = CHAIN_STEPS) -> np.ndarray:
    """Tables with the observed margins, by Besag and Clifford's parallel method: one chain from the observed table to a
    hub, then independent chains from the hub. The observed table and the draws are exchangeable, so the p-value is
    exact even if the chain mixes slowly."""
    rows = np.where((y.sum(1) > 0) & (y.sum(1) < n.sum(1)))[0]
    hub = _chain(y[None].copy(), n, steps, rng, rows)
    return _chain(np.repeat(hub, draws, axis=0), n, steps, rng, rows)


def p_value(null: np.ndarray, observed: float) -> float:
    return float((1 + (np.asarray(null) >= observed - 1e-12).sum()) / (1 + len(null)))


@dataclass
class Family:
    """One model's table of passes per task and arm."""
    y: np.ndarray
    n: np.ndarray
    tasks: list[str]
    arms: list[str]


def family(runs: pd.DataFrame, arms: list[str]) -> Family | None:
    """The table of runs (columns task, arm, score; NaN leaves a run out), on the tasks with a run in every arm."""
    runs = runs[runs["score"].notna()]
    arms = [a for a in arms if a in set(runs["arm"])]
    tasks = sorted(runs["task"].unique())
    y = np.zeros((len(tasks), len(arms)), np.int64)
    n = np.zeros_like(y)
    for (t, a), g in runs[runs["arm"].isin(arms)].groupby(["task", "arm"]):
        y[tasks.index(t), arms.index(a)], n[tasks.index(t), arms.index(a)] = int(g["score"].sum()), len(g)
    keep = (n >= 1).all(axis=1)
    if len(arms) < 2 or keep.sum() < 2:
        return None
    return Family(y[keep], n[keep], [t for t, k in zip(tasks, keep) if k], arms)


def task_difference_test(families: dict[str, Family], key: str, bootstrap: bool = True, per_task: bool = False) -> dict:
    """The pooled test over models: interaction summed over models against its exact conditional null (each model's
    draws are independent, so the pooled test is exact), the excess (observed over its null mean, minus one) with a
    95% task-bootstrap interval, and the 3-vs-0 cases observed and expected under the null. `key` names the random
    streams."""
    observed = perm_mean = flips = 0.0
    null = np.zeros(NULL_DRAWS)
    null_flips = np.zeros(NULL_DRAWS)
    draws = {}
    for name, f in families.items():
        draws[name] = null_tables(f.y, f.n, NULL_DRAWS, stats.rng_for(key, name, "n2", seed=TASK_TEST_SEED))
        observed += float(interaction(f.y, f.n))
        perm_mean += float(permutation_mean(f.y, f.n))
        flips += int(three_vs_zero(f.y, f.n))
        null += interaction(draws[name], f.n)
        null_flips += three_vs_zero(draws[name], f.n)
    out = dict(models=len(families), excess=observed / null.mean() - 1, p=p_value(null, observed), flips=int(flips),
               flips_expected=float(null_flips.mean()))
    if bootstrap:
        out["ci95"] = _bootstrap_excess(families, key, null.mean() / perm_mean)
    if per_task:
        out["per_task"] = _per_task(families, draws)
    return out


def _bootstrap_excess(families: dict[str, Family], key: str, scale: float) -> tuple[float, float]:
    """Tasks resampled jointly across models (models with another task list on their own). In each draw, the null mean
    is the closed-form permutation mean, rescaled by its ratio to the exact null mean on the observed data."""
    rng = stats.rng_for(key, "boot", seed=TASK_TEST_SEED)
    groups = defaultdict(list)
    for name, f in families.items():
        groups[tuple(f.tasks)].append(name)
    rows = {ts: [] for ts in groups}
    for _ in range(BOOT_DRAWS):
        for ts in groups:
            rows[ts].append(rng.integers(0, len(ts), len(ts)))
    observed = expected = 0.0
    for ts, names in groups.items():
        idx = np.array(rows[ts])
        for name in names:
            y, n = families[name].y[idx], families[name].n[idx]
            observed = observed + interaction(y, n)
            expected = expected + permutation_mean(y, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.where(expected > 0, observed / (expected * scale) - 1, np.nan)
    return tuple(float(x) for x in np.nanquantile(excess, [0.025, 0.975]))


def _per_task(families: dict[str, Family], draws: dict) -> pd.DataFrame:
    """Each task's share of the interaction against its null, with Benjamini-Hochberg q-values over the tasks."""
    names = list(families)
    tasks = families[names[0]].tasks
    obs = sum((residuals(families[k].y / families[k].n) ** 2).sum(1) for k in names)
    null = sum((residuals(draws[k] / families[k].n) ** 2).sum(2) for k in names)
    p = np.array([p_value(null[:, t], obs[t]) for t in range(len(tasks))])
    order = np.argsort(p)
    q, running = np.empty_like(p), 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        running = min(running, p[i] * len(p) / rank)
        q[i] = running
    flips = [int(sum(three_vs_zero(families[k].y[t:t + 1], families[k].n[t:t + 1]) for k in names))
             for t in range(len(tasks))]
    return pd.DataFrame(dict(task=tasks, excess=obs - null.mean(0), p=p, q=q, flips=flips)).set_index("task")


def _harness_runs(bench: str) -> pd.DataFrame:
    e = data.end_to_end()
    df = e[e["benchmark"] == bench]
    return df.assign(arm=df["harness"], score=df["score"].astype(float))


def harness_families(bench: str, models=None, arms=data.MAIN_HARNESSES, tasks=None, drop_turn_cap=False) -> dict:
    """One family per model, with the harnesses as arms."""
    df = _harness_runs(bench)
    if drop_turn_cap:
        df = df.assign(score=df["score"].where(df["ending"] != "turn_cap"))
    if tasks is not None:
        df = df[df["task"].isin(tasks)]
    out = {}
    for m in models or sorted(df["model"].unique()):
        f = family(df[df["model"] == m], list(arms))
        if f:
            out[m] = f
    return out


def codex_set_families(arms: list[str]) -> dict:
    """TB2 with GPT-5.6 Sol and Luna: the three harnesses of the end-to-end study (cc, codex, pi), and four sets of
    unmodified or nearly unmodified Codex runs: the end-to-end study's (e2e), the output cap's paired control
    (control), and the preview and Lowfat variants."""
    r = data.runs()
    r = r[(r["benchmark"] == "tb2") & r["model"].isin(data.GPT)]
    sets = {"e2e": (r["study"] == "end-to-end") & (r["harness"] == "codex"),
            "control": (r["study"] == "control-tool-outputs") & (r["harness"] == "codex"),
            "preview": r["harness"] == "codex-preview", "lowfat": r["harness"] == "codex-lowfat"}
    sets |= {h: (r["study"] == "end-to-end") & (r["harness"] == h) for h in data.MAIN_HARNESSES}
    df = pd.concat([r[sets[a]].assign(arm=a) for a in arms])
    df = df.assign(score=df["score"].astype(float))
    return {m: family(df[df["model"] == m], arms) for m in ("luna", "sol")}


def split_families(bench: str, split: tuple[int, int]) -> dict:
    """Two runs of a task against the third, within each pair, as if they were two arms."""
    df = _harness_runs(bench)
    df = df.assign(arm=np.where(df["replicate_or_slot"].astype(int).isin(split), "A", "B"))
    return {f"{m}/{h}": family(g, ["A", "B"]) for (m, h), g in df.groupby(["model", "harness"])}


def task_difference_jobs() -> list[tuple]:
    """(row, stream name, families, options) of every test that the appendix reports."""
    tb2_tasks = sorted(_harness_runs("tb2")["task"].unique())
    swe_tasks = sorted(_harness_runs("swe")["task"].unique())

    def native(bench):  # each model in the two harnesses that call it in its provider's API format
        return {m: f for model in data.CLAUDE + data.GPT
                for m, f in harness_families(bench, [model], (data.PROVIDER[model], "pi")).items()}

    families = {
        "swe": harness_families("swe"),
        "tb2": harness_families("tb2"),
        "tb2 gpt": codex_set_families(["cc", "codex", "pi"]),
        "codex sets": codex_set_families(["e2e", "control", "preview", "lowfat"]),
        "tb2 without pypi-server": harness_families("tb2", tasks=[t for t in tb2_tasks if t != "pypi-server"]),
        "tb2 without turn cap": harness_families("tb2", drop_turn_cap=True),
        "tb2 unchanged in TB2.1": harness_families("tb2", tasks=[t for t in tb2_tasks if t not in TB21_CHANGED]),
        "tb2 claude": harness_families("tb2", list(data.CLAUDE)),
        "tb2 gpt and kimi": harness_families("tb2", ["sol", "luna", "kimi"]),
        "tb2 native": native("tb2"),
        "tb2 opus55": harness_families("tb2", ["opus55"]),
        "swe without scikit-learn-13241": harness_families(
            "swe", tasks=[t for t in swe_tasks if t != "scikit-learn__scikit-learn-13241"]),
        "swe without opus55 and kimi": harness_families("swe", ["fable", "haiku", "luna", "opus48", "sol", "sonnet"]),
        "swe claude": harness_families("swe", list(data.CLAUDE)),
        "swe gpt and kimi": harness_families("swe", ["sol", "luna", "kimi"]),
        "swe native": native("swe"),
    }
    per_task_rows = {"swe", "tb2"}
    jobs = [(row, TASK_TEST_STREAMS[row], fams, dict(per_task=row in per_task_rows)) for row, fams in families.items()]
    for bench in ("swe", "tb2"):
        fams = harness_families(bench)
        jobs += [(f"{bench} leave out {m}", LEAVE_ONE_OUT_STREAM.format(bench=bench, model=m),
                  {k: v for k, v in fams.items() if k != m}, dict(bootstrap=False)) for m in fams]
        jobs += [(f"{bench} split {s}", SPLIT_TEST_STREAM.format(bench=bench, split=s), split_families(bench, s),
                  dict(bootstrap=False)) for s in SPLITS]
    return jobs


def _run_job(job: tuple) -> tuple[str, dict]:
    row, key, fams, options = job
    return row, task_difference_test(fams, key, **options)


@cache
def task_differences() -> dict[str, dict]:
    """Every task-difference test of the appendix (38 tests of 5-25 seconds each, run in parallel)."""
    return dict(data.parallel(_run_job, task_difference_jobs()))


def table_task_differences() -> dict[str, dict]:
    """Table 20 (tab:repro-task-differences): task-by-task differences between harnesses (or sets of runs) running the
    same model, against run-to-run noise."""
    res = task_differences()

    def signed(v):
        r = round(100 * v)
        return "0" if r == 0 else f"$+${r}" if r > 0 else f"$-${-r}"

    def p(v):
        return "$<$0.001" if v < 0.001 else f"{v:.3f}" if v < 0.1 else f"{v:.2f}"

    def row(label, key, bold=False):
        r = res[key]
        ex = rf"\textbf{{{signed(r['excess'])}}}" if bold else signed(r["excess"])
        return (f"{label} & {r['models']} & {ex} [{signed(r['ci95'][0])}, {signed(r['ci95'][1])}] & {p(r['p'])} & "
                f"{r['flips']} / {r['flips_expected']:.1f} \\\\")

    def leave_one_out(bench):
        rs = [v for k, v in res.items() if k.startswith(f"{bench} leave out ")]
        ex, ps = [100 * r["excess"] for r in rs], [r["p"] for r in rs]
        fo, fe = [r["flips"] for r in rs], [r["flips_expected"] for r in rs]
        prange = rf"$\le${p(max(ps))}" if max(ps) < 0.05 else f"{p(min(ps))}--{p(max(ps))}"
        return (f"Leaving out one model & 7 & {signed(min(ex) / 100)} to {signed(max(ex) / 100)} & {prange} & "
                f"{min(fo)}--{max(fo)} / {min(fe):.1f}--{max(fe):.1f} \\\\")

    head = lambda text: rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{text}}}}} \\"  # noqa: E731
    lines = [r"\begin{tabular}{@{}l r l l l@{}}", r"\toprule",
             r"\textbf{Comparison} & \textbf{Models} & \textbf{Above noise (\%) [95\% interval]} & \textbf{$p$} & "
             r"\textbf{3 vs.\ 0: observed / noise} \\", r"\midrule",
             head("Three harnesses, same model"), row("SWE-bench Lite", "swe"), row("TB2", "tb2", bold=True),
             row("TB2, GPT-5.6 Sol and Luna", "tb2 gpt"), r"\midrule",
             head("Four sets of Codex runs (TB2, GPT-5.6 Sol and Luna)"), row("All runs", "codex sets", bold=True),
             r"\midrule", head("Robustness checks, TB2 (three harnesses)"),
             row("Without pypi-server", "tb2 without pypi-server"),
             row("Without runs that ended at the turn cap", "tb2 without turn cap"),
             row("The 19 tasks that TB2.1 left unchanged", "tb2 unchanged in TB2.1"), leave_one_out("tb2"),
             row("Claude models only", "tb2 claude"), row("GPT-5.6 and Kimi~K3 only", "tb2 gpt and kimi"),
             row("Harnesses using provider's native API format", "tb2 native"), row("Opus~5.5 only", "tb2 opus55"),
             r"\midrule",
             head("Robustness checks, SWE-bench Lite (three harnesses)"),
             row("Without scikit-learn-13241", "swe without scikit-learn-13241"), leave_one_out("swe"),
             row("Without Opus~5.5 and Kimi~K3", "swe without opus55 and kimi"),
             row("Claude models only", "swe claude"),
             row("GPT-5.6 and Kimi~K3 only", "swe gpt and kimi"),
             row("Harnesses using provider's native API format", "swe native"), r"\bottomrule", r"\end{tabular}"]
    style.write_table("table20_task_differences", "\n".join(lines) + "\n")
    return res


def passes_of_three() -> dict[tuple, int]:
    """(benchmark, task, model, harness) -> runs passed, on SWE-bench Lite and TB2."""
    e = data.end_to_end()
    return e[e["benchmark"].isin(["swe", "tb2"])].groupby(["benchmark", "task", "model", "harness"])["score"].sum() \
        .to_dict()


def three_vs_zero_cases(bench: str) -> pd.DataFrame:
    """Every case where, with one model, one harness passes all three runs of a task and another passes none."""
    passes = passes_of_three()
    keys = sorted({k[:3] for k in passes if k[0] == bench})
    cases = [dict(task=t, model=m, passing=h, failing=g) for (b, t, m) in keys
             for h, g in itertools.permutations(data.MAIN_HARNESSES, 2)
             if passes[(b, t, m, h)] == 3 and passes[(b, t, m, g)] == 0]
    return pd.DataFrame(cases)


def where_differences_sit() -> dict:
    """The TB2 task that carries the largest share of the excess, that share, and the tasks whose own test survives
    Benjamini-Hochberg correction across the 30 tasks."""
    by_task = task_differences()["tb2"]["per_task"]
    top = by_task["excess"].clip(lower=0).sort_values(ascending=False)
    return dict(top=top.index[0], top_share=float(top.iloc[0] / by_task["excess"].sum()),
                bh_survivors=list(by_task.index[by_task["q"] < stats.ALPHA]))


# Figure 10 (b): the four tasks whose failure modes App. B.1.12 describes, three on TB2 and one on SWE-bench Lite
FIGURE_TASKS = (("tb2", "pypi-server", "pypi-\nserver"), ("tb2", "code-from-image", "code-from-\nimage"),
                ("tb2", "configure-git-webserver", "configure-\ngit-webserver"),
                ("swe", "scikit-learn__scikit-learn-13241", "scikit-learn-\n13241"))


def figure_task_differences():
    """Figure 10 (fig:repro-task-differences): (a) excess of the task-by-task differences over run-to-run noise,
    pooled over models, with 95% intervals; (b) runs passed of three on the four tasks that the text discusses, a box
    marking a model for which one harness passed all three runs and another none."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    res = task_differences()
    passes = passes_of_three()
    models = list(data.MODELS)
    ramp = ["#cde2fb", "#86b6ef", "#3987e5", "#184f95"]  # 0-3 runs passed
    fig = plt.figure(figsize=(style.PAGE, 3.0))
    ax = fig.add_axes([0.205, 0.205, 0.2, 0.665])
    rows = [("SWE-bench Lite\n8 models", "swe", True, False), ("TB2\n8 models", "tb2", True, True),
            ("TB2\nGPT-5.6 Sol and Luna", "tb2 gpt", True, False),
            ("TB2\nGPT-5.6 Sol and Luna", "codex sets", False, False)]
    ys = [1.0, 2.0, 3.0, 5.2]
    ax.axvline(0, color=style.INK, lw=0.9, zorder=1)
    for (label, key, harnesses, highlight), y in zip(rows, ys):
        r = res[key]
        x, (lo, hi) = 100 * r["excess"], (100 * v for v in r["ci95"])
        color = style.INK if harnesses else "#8a8a8a"
        if highlight:
            ax.plot(x, y, "o", ms=11.5, mfc="#f5c542", mec="none", alpha=0.5, zorder=2)
        ax.plot([lo, hi], [y, y], color=color, lw=1.1, zorder=3)
        ax.plot(x, y, "o", ms=5, mfc=color if harnesses else "white", mec=color, mew=1.3, zorder=4)
        ax.text(1.02, y, f"{x:+.0f}%".replace("-", "−"), transform=ax.get_yaxis_transform(), va="center",
                color=style.INK, fontweight="bold" if highlight else "normal")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=6.8, linespacing=1.0)
    ax.tick_params(axis="y", length=0, pad=3)
    for y, text in ((-0.05, "Three harnesses,\nsame model"), (4.2, "Four sets of\nCodex runs")):
        x0 = ax.transAxes.inverted().transform((fig.transFigure.transform((0.008, 0))[0], 0))[0]
        ax.text(x0, y, text, transform=ax.get_yaxis_transform(), va="center", fontsize=6.8, color="#5a5a5a",
                style="italic", linespacing=1.0)
    ax.set_ylim(5.75, -0.6)
    ax.set_xlim(-60, 100)
    ax.set_xticks([-50, 0, 50, 100], ["−50", "0", "+50", "+100"])
    style.grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Excess over run-to-run noise (%)")
    ax.text(2.5, -0.3, "noise", va="center", fontsize=6.4, color="#5a5a5a")

    bx = fig.add_axes([0.622, 0.205, 0.358, 0.665])
    gap = 0.55
    for i, (bench, task, title) in enumerate(FIGURE_TASKS):
        x0 = i * (3 + gap)
        for j, m in enumerate(models):
            vals = [passes[(bench, task, m, h)] for h in data.MAIN_HARNESSES]
            for k, v in enumerate(vals):
                bx.add_patch(Rectangle((x0 + k, j), 1, 1, facecolor=ramp[v], edgecolor="white", lw=1.0))
                bx.text(x0 + k + 0.5, j + 0.54, str(v), ha="center", va="center", fontsize=6.6,
                        color="white" if v == 3 else style.INK)
            if max(vals) == 3 and min(vals) == 0:
                bx.add_patch(Rectangle((x0 + 0.04, j + 0.06), 2.92, 0.88, fill=False, edgecolor=style.INK, lw=1.0))
        for k, h in enumerate(data.MAIN_HARNESSES):
            bx.add_patch(Rectangle((x0 + k + 0.06, len(models) + 0.12), 0.88, 0.16, color=style.HARNESS_COLOR[h]))
        bx.text(x0 + 1.5, -0.3, title, ha="center", va="bottom", fontsize=6.6, linespacing=0.95)
    for name, a, b in (("TB2", 0, 2 * (3 + gap) + 3), ("SWE-bench Lite", 3 * (3 + gap), 3 * (3 + gap) + 3)):
        bx.plot([a + 0.05, b - 0.05], [-1.95, -1.95], color="#5a5a5a", lw=0.6, clip_on=False)
        bx.text((a + b) / 2, -2.05, name, ha="center", va="bottom", fontsize=6.8, color="#5a5a5a")
    bx.set_xlim(-0.05, 4 * 3 + 3 * gap + 0.05)
    bx.set_ylim(len(models) + 0.35, -2.6)
    bx.set_xticks([i * (3 + gap) + k + 0.5 for i in range(4) for k in range(3)],
                  [data.HARNESSES[h] for _ in FIGURE_TASKS for h in data.MAIN_HARNESSES], rotation=90, fontsize=6.4)
    bx.set_yticks([j + 0.5 for j in range(len(models))], [data.full_name(m) for m in models])
    bx.tick_params(length=0, pad=1.5)
    for s in bx.spines.values():
        s.set_visible(False)

    fig.text(0.005, 0.965, "(a) Task-by-task differences, above noise", fontsize=7.8, color=style.INK, va="center")
    fig.text(0.47, 0.965, "(b) Runs passed (of 3)", fontsize=7.8, color=style.INK, va="center")
    for v in range(4):
        x = 0.656 + v * 0.029
        fig.patches.append(Rectangle((x, 0.94), 0.026, 0.05, facecolor=ramp[v], edgecolor="white",
                                     transform=fig.transFigure, figure=fig))
        fig.text(x + 0.013, 0.965, str(v), ha="center", va="center", fontsize=6.6,
                 color="white" if v == 3 else style.INK)
    fig.patches.append(Rectangle((0.797, 0.944), 0.034, 0.042, fill=False, edgecolor=style.INK, lw=1.0,
                                 transform=fig.transFigure, figure=fig))
    fig.text(0.839, 0.965, "3 vs. 0, same model", va="center", color=style.INK)
    style.save(fig, "figure10_task_differences")
    return res


# ----------------------------------------------------------------------------------------------- Numbers in the text


def text_numbers() -> dict[str, object]:
    """The numbers that App. B.1.5, B.1.12 and G.3 state in their text and that no table holds."""
    sit = where_differences_sit()
    cases = {b: three_vs_zero_cases(b) for b in ("swe", "tb2")}
    return {"false positives, same-pair splits (App. G.3)": calibration(),
            "median 95% half-width (%), paired gap vs. single pair (App. B.1.5)":
                pd.DataFrame({b: dict(paired=w["gap95"], single=w["cell95"]) for b, w in interval_widths().items()})
                .T.round(1).to_dict("index"),
            "TB2 task carrying most of the excess, and its share (App. B.1.12)":
                (sit["top"], round(sit["top_share"], 3)),
            "TB2 tasks whose own test survives Benjamini-Hochberg (App. B.1.12)": sit["bh_survivors"],
            "TB2 3-vs-0 cases: all, on pypi-server, Pi passing, Pi failing (App. B.1.12)":
                (len(cases["tb2"]), int((cases["tb2"]["task"] == "pypi-server").sum()),
                 int((cases["tb2"]["passing"] == "pi").sum()), int((cases["tb2"]["failing"] == "pi").sum())),
            "SWE-bench Lite 3-vs-0 cases: all, Pi failing (App. B.1.12)":
                (len(cases["swe"]), int((cases["swe"]["failing"] == "pi").sum()))}
