"""Section 8 (RQ5: how does each component affect cost and success?), with its full results in Appendix B.3 and its
setup in Appendix D.

- Figure 7 and Figure 16: cost and success rate of each change to a Codex component (figure_pareto, figure_pareto_more).
- Figure 17: the twelve tool-set comparisons (figure_tool_interface).
- Table 31: every Codex comparison against its own control (table_summary).
- Table 32: the success-rate change pooled within each Codex variant and across all seven (table_pooled_success).
- Table 33: the TB-Science tasks where Codex with subagents and unmodified Codex differ (table_science_subagent_tasks).
- Table 34 and Figures 18 and 20: Claude Code compacting earlier or never (table_compaction_ablation,
  figure_compaction_ablation, figure_compaction_context).
- Figure 19: how often the main agent compacts in the end-to-end runs (figure_compaction_frequency).
- The numbers that the text of Section 8 and Appendices B.3 and D states (subagent_facts, tool_set_facts,
  tool_output_facts, compaction_facts, subagent_material_check and the functions they call).

Each controlled study changes one component and keeps the rest (METHODOLOGY.md, "Control studies"): four studies in
Codex (subagents, the tool set, tool descriptions, tool-output handling) and one in Claude Code (compaction). A
comparison pairs a variant with its control on the same tasks. The success change is the difference of the two success
rates and the cost change is the ratio of the two mean costs per run, each with a 95% task bootstrap that keeps a task's
runs together. A change is statistically detectable when the exact two-sided sign-flip test across tasks gives
p < 0.05; Holm correction runs within the families that Appendix D defines.

Some values live only in the runs' archives: which tool-set study an unmodified Codex run belongs to (`outcome.json`),
agent wall time and subagent counts (`episode.json`, `result.json`), and Claude Code's per-call context and refused
responses (its session log and stream output).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from . import data, stats, style

DRAWS = 20_000  # bootstrap draws in every Section 8 interval
# The seeds of the bootstrap draws (numpy_draws and python_draws). Each study's own analysis seeded its draws directly,
# with numpy's default generator or with Python's random module, instead of naming a stream as stats.rng_for does; the
# intervals come out as the paper prints them only with these draws. A list seed [seed, i] gives the i-th comparison of
# a family its own numpy stream.
SEED = {
    "shared_control": 20261111,  # TB2: the shared-control study, concise descriptions with Luna, the tool-set points
    "subagents_max": 20261026,  # Python's random: subagents at max effort on SWE-bench Lite and TB2
    "subagents_science": [20261029],
    "tool_sets": 20261009,  # Python's random, over the tasks in the order of TOOL_SET_TASKS
    "pooled": 20261028,  # [seed, i]: the pooled Codex points, Lowfat and the preview, the pooled success rate
    "cap": 20261013,  # [seed, i]
    "preview_vs_lowfat": 20261023,  # [seed, i]
    "reference": 20261030,  # the whiskers of the end-to-end reference points
    "compaction": {"score": 20261040, "cost_usd": 20261050, "hours": 20261060},  # Python's random, plus the setting
}
MODELS = ("luna", "sol")  # the two GPT-5.6 models of the Codex studies, in the order their seeds number them
TOOL_SETS = ("pi4", "native4")
# The tool-set studies' 15 tasks per benchmark, in the order the studies list them (ascending pass rate in earlier
# runs; on TB4, sampled by band). Their bootstrap resamples tasks in this order.
TOOL_SET_TASKS = {
    "swe": ["sphinx-doc__sphinx-8435", "sphinx-doc__sphinx-10325", "sympy__sympy-11400", "psf__requests-1963",
            "django__django-12308", "astropy__astropy-7746", "django__django-11019", "sympy__sympy-14024",
            "django__django-15819", "django__django-11564", "pytest-dev__pytest-5495", "django__django-15400",
            "django__django-11630", "django__django-12747", "matplotlib__matplotlib-25433"],
    "tb2": ["make-doom-for-mips", "train-fasttext", "video-processing", "configure-git-webserver",
            "torch-tensor-parallelism", "adaptive-rejection-sampler", "gcode-to-text", "query-optimize",
            "feal-linear-cryptanalysis", "path-tracing-reverse", "path-tracing", "build-cython-ext", "sam-cell-seg",
            "build-pmars", "pypi-server"],
    "tb4": ["data-anonymization", "cargo-flight-dispatch", "vba-userform-port", "atrx-vep-crispr",
            "mvcc-lsm-compaction", "takens-embedding-lean", "photonic-waveguide-routing", "intrastat-meldung",
            "heat-pump-warranty", "biped-contact-dynamics", "react-lead-form", "coq-block-bound", "risk-scorer-replay",
            "mp-checkpoint-consolidation", "layout-config-recreation2"],
}
# The tool-output study's 30 TB2 tasks in the order its matched-run files list them (by each task's content digest).
# The preview-against-Lowfat comparison resamples tasks in this order.
TOOL_OUTPUT_TASKS = ["pypi-server", "train-fasttext", "sqlite-db-truncate", "feal-linear-cryptanalysis",
                     "build-cython-ext", "headless-terminal", "multi-source-data-merger",
                     "financial-document-processor", "openssl-selfsigned-cert", "video-processing", "compile-compcert",
                     "torch-tensor-parallelism", "fix-git", "code-from-image", "path-tracing", "regex-log",
                     "constraints-scheduling", "build-pmars", "sam-cell-seg", "adaptive-rejection-sampler",
                     "query-optimize", "configure-git-webserver", "gcode-to-text", "reshard-c4-data",
                     "sparql-university", "path-tracing-reverse", "merge-diff-arc-agi-task", "fix-code-vulnerability",
                     "nginx-request-logging", "make-doom-for-mips"]
# The token kinds of the compaction study's records (columns rec_<kind>) and the price (data.prices()) of each
TOKEN_PRICE = {"input": "fresh", "cache_write": "write", "cache_read": "read", "output": "output"}
COMPACTION_SETTINGS = {"A64": "64.8K tokens", "A100": "100.8K tokens", "stock": "167K tokens (default)",
                       "Ainf": "Never (1M-token window)"}
THRESHOLD = {"A64": 64_800, "A100": 100_800, "stock": 167_000, "Ainf": 967_000}
VARIANT = {  # display name, color and marker of each variant in the figures
    "subagents": ("Subagents enabled", "#e8336d", "o"), "pi4": ("Pi4", "#ef7c2e", "o"),
    "native4": ("Native4", "#33b5e5", "P"), "lowfat": ("Lowfat", "#cc3311", "X"),
    "preview": ("Preview", "#e6a91a", "P"), "cap": ("Cap", "#119a8a", "o"), "concise": ("Concise", "#7cb518", "o"),
}
SETTING_COLOR = {"A64": "#d6287a", "A100": "#0f8fc4", "stock": style.HARNESS_COLOR["cc"], "Ainf": "#3a8a2e"}


# ---------------------------------------------------------------------------------------------------------- the runs


def study(name: str) -> pd.DataFrame:
    """The runs of one study (`control-*`), as the runs table holds them."""
    return data.runs()[data.runs()["study"] == name]


def arm(runs: pd.DataFrame, harness: str, **where) -> pd.DataFrame:
    """The runs of one harness (or Codex variant), optionally filtered by other columns."""
    keep = runs["harness"] == harness
    for column, value in where.items():
        keep &= runs[column] == value
    return runs[keep]


def end_to_end(benchmark: str, model: str, harness: str, tasks) -> pd.DataFrame:
    """The end-to-end study's runs of one pair on the given tasks (on TB-Science, the scored pick of each task)."""
    e = data.end_to_end()
    return e[(e["benchmark"] == benchmark) & (e["model"] == model) & (e["harness"] == harness) & e["task"].isin(tasks)]


def run_file(run_key: str, name: str) -> bytes | None:
    """The file called `name` in a run's archive (the first, if several), wherever the study's runner put it."""
    files = data.archive_files(run_key, lambda path: path.rsplit("/", 1)[-1] == name)
    return next(iter(files.values()), None)


def _binding(run) -> str:
    return json.loads(run_file(run.run_key, "outcome.json"))["binding_sha256"]


@cache
def tool_set_runs() -> pd.DataFrame:
    """The tool-set runs with the study each belongs to (`tool_set`: pi4 or native4). Each study ran its own unmodified
    Codex runs; the runs table names only the harness, so the study comes from the binding in each run's outcome.json,
    which the variant's runs of the same study share."""
    runs = study("control-tool-sets").copy()
    runs["binding"] = data.map_runs(_binding, runs)
    variant = runs[runs["harness"] != "codex"].groupby("binding")["harness"].first()
    runs["tool_set"] = runs["binding"].map(variant).str.removeprefix("codex-")
    return runs


def _episode(run) -> dict | None:
    raw = run_file(run.run_key, "episode.json")
    if raw is None:  # the unmodified Codex runs on TB-Science come from the end-to-end runner
        return None
    e = json.loads(raw)
    sessions = e.get("subagents", {}).get("sessions", [])
    return {"run_key": run.run_key, "wall_time_s": e.get("agent_wall_time_s"),
            "subagents": sum(1 for s in sessions if s["depth"] > 0 and s["models"])}


@cache
def episodes() -> pd.DataFrame:
    """Agent wall time (s) and the number of subagents that made a model request, per run of the subagent studies
    (each run's episode.json)."""
    runs = pd.concat([study(s) for s in ("control-subagents", "control-shared-tb2", "control-subagent-settings")])
    rows = [r for r in data.map_runs(_episode, runs) if r]
    return runs.merge(pd.DataFrame(rows), on="run_key")


@cache
def compaction_runs() -> pd.DataFrame:
    """The compaction study's runs, with Claude Code's per-run totals (percall/compaction_runs.csv), the agent's wall
    time (h, from result.json) and the main agent's model calls and largest context (tokens, from its session log)."""
    runs = study("control-compaction").rename(columns={"replicate_or_slot": "setting"})
    totals = data.percall("compaction_runs.csv").drop(columns=["setting", "task"])
    rows = []
    for key in runs["run_key"]:
        execution = json.loads(run_file(key, "result.json"))["agent_execution"]
        hours = (_time(execution["finished_at"]) - _time(execution["started_at"])).total_seconds() / 3600
        context = main_agent_context(key)
        rows.append({"run_key": key, "hours": hours, "main_calls": len(context),
                     "peak_context": max(context, default=0)})
    return runs.merge(totals, on="run_key").merge(pd.DataFrame(rows), on="run_key")


def main_agent_context(run_key: str) -> list[int]:
    """The main agent's context at each of its model calls (input, cache-write and cache-read tokens), from Claude
    Code's session log. A call's streamed parts share one message id."""
    logs = data.archive_files(run_key, lambda p: "/sessions/projects/" in "/" + p and p.endswith(".jsonl")
                              and "/subagents/" not in p)
    context = {}
    for line in next(iter(logs.values()), b"").splitlines():
        entry = json.loads(line)
        if entry.get("type") == "assistant":
            u = entry["message"].get("usage", {})
            context[entry["message"]["id"]] = sum(u.get(k, 0) for k in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return list(context.values())


def _time(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _refusals(run) -> dict:
    """Refused responses in one Claude Code run's stream output (claude-code.txt): assistant messages that stop with
    reason "refusal", from the main agent or from a subagent (whose messages name the tool call that started it)."""
    files = data.archive_files(run.run_key, lambda p: p.rsplit("/", 1)[-1] == "claude-code.txt")
    main = sub = 0
    for line in next(iter(files.values()), b"").splitlines():
        if b'"refusal"' not in line or not line.startswith(b"{"):
            continue
        entry = json.loads(line)
        if entry.get("type") == "assistant" and entry.get("message", {}).get("stop_reason") == "refusal":
            if entry.get("parent_tool_use_id"):
                sub += 1
            else:
                main += 1
    return {"run_key": run.run_key, "refused_main": main, "refused_sub": sub}


@cache
def compaction_refusals() -> pd.DataFrame:
    """The compaction study's runs with their refused responses (main agent and subagents), score and ending."""
    runs = study("control-compaction")
    return runs.merge(pd.DataFrame(data.map_runs(_refusals, runs)), on="run_key")


# ------------------------------------------------------------------------------------------------------ the bootstrap


def numpy_draws(n: int, seed) -> np.ndarray:
    """Task indices of each bootstrap draw (DRAWS x n) from numpy's default generator seeded with `seed`."""
    return stats.bootstrap_rows(n, np.random.default_rng(seed), DRAWS)


def python_draws(n: int, seed: int, count: int = DRAWS, choice: bool = False) -> np.ndarray:
    """The same from Python's random.Random(seed): random.choices(tasks, k=n) picks floor(random() * n) for each
    task; with `choice`, one random.choice(tasks) per task, which picks randrange(n)."""
    rng = random.Random(seed)
    pick = (lambda: rng.randrange(n)) if choice else (lambda: int(rng.random() * n))
    return np.array([[pick() for _ in range(n)] for _ in range(count)])


def interval(samples, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2
    lo, hi = np.quantile(samples, [tail, 1 - tail])
    return float(lo), float(hi)


def swap_test(groups: list[tuple[np.ndarray, np.ndarray]], weights=(1,)) -> float:
    """Exact two-sided sign-flip p of a ratio of mean costs, or of the weighted geometric mean of several groups'
    ratios: each of the 2^n patterns swaps the two arms' means of the flipped tasks in every group at once."""
    n = len(groups[0][0])
    flip = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    stat, observed = np.zeros(len(flip)), 0.0
    for (v, c), w in zip(groups, np.asarray(weights, float) / sum(weights)):
        stat += w * np.log(np.where(flip, c, v).sum(1) / np.where(flip, v, c).sum(1))
        observed += w * np.log(v.sum() / c.sum())
    return float(np.mean(np.abs(stat) >= abs(observed) - 1e-12))


def holm(changes: list, outcome: str) -> None:
    """Holm-adjust the `outcome` p-values ('success', 'cost' or 'wall') of a family of changes, in place."""
    for change, p in zip(changes, stats.holm([getattr(c, f"{outcome}_p") for c in changes])):
        setattr(change, f"{outcome}_holm", p)


# -------------------------------------------------------------------------------------------------------- comparisons


@dataclass
class Change:
    """A variant against its control on the same tasks. Success in percent (points); cost as a ratio of means."""
    tasks: int
    success: float
    success_ci: tuple
    success_ci90: tuple
    success_p: float
    tasks_differ: int
    cost: float
    cost_ci: tuple
    cost_p: float
    tasks_costlier: int
    variant: dict  # success rate (%), cost per run (USD) and runs of each arm, with per-arm 95% intervals
    control: dict
    success_holm: float = None
    cost_holm: float = None
    wall: float = None  # agent wall time: ratio of means, 95% interval, exact sign-flip p (where measured)
    wall_ci: tuple = None
    wall_p: float = None
    wall_holm: float = None
    extra: dict = field(default_factory=dict)

    @property
    def cost_pct(self) -> float:
        return 100 * (self.cost - 1)

    @property
    def similar(self) -> bool:
        """Two one-sided tests at a +-10% margin: the 90% interval lies strictly inside."""
        return -10 < self.success_ci90[0] and self.success_ci90[1] < 10


def per_task(runs: pd.DataFrame, tasks) -> pd.DataFrame:
    """Runs, passes and summed cost of one arm on each task, in the order of `tasks`."""
    g = runs.groupby("task")
    return pd.DataFrame({"n": g.size(), "passes": g["score"].sum(), "cost": g["cost_usd"].sum()}).reindex(list(tasks))


def arm_point(t: pd.DataFrame, rows: np.ndarray) -> dict:
    """An arm's success rate and mean cost per run (pooled over its runs) with per-arm 95% task-bootstrap intervals."""
    n, passes, cost = (t[c].to_numpy(float) for c in ("n", "passes", "cost"))
    return {"success": 100 * passes.sum() / n.sum(), "cost": cost.sum() / n.sum(), "runs": int(n.sum()),
            "success_ci": interval(100 * passes[rows].sum(1) / n[rows].sum(1)),
            "cost_ci": interval(cost[rows].sum(1) / n[rows].sum(1))}


def compare(variant: pd.DataFrame, control: pd.DataFrame, rows: np.ndarray, tasks) -> Change:
    """The paper's comparison of two arms over `tasks`: pooled run means within each bootstrap draw `rows`."""
    v, c = per_task(variant, tasks), per_task(control, tasks)
    assert v.notna().all().all() and c.notna().all().all(), "every task needs runs and costs in both arms"
    rate = lambda t, i: t["passes"].to_numpy(float)[i].sum(-1) / t["n"].to_numpy(float)[i].sum(-1)
    mean = lambda t, i: t["cost"].to_numpy(float)[i].sum(-1) / t["n"].to_numpy(float)[i].sum(-1)
    every = np.arange(len(v))
    diff = 100 * (rate(v, rows) - rate(c, rows))
    by_task = [Fraction(int(a), int(b)) - Fraction(int(x), int(y)) for a, b, x, y in
               zip(v["passes"], v["n"], c["passes"], c["n"])]
    cost_gap = v["cost"] / v["n"] - c["cost"] / c["n"]
    return Change(
        tasks=len(v), success=100 * (rate(v, every) - rate(c, every)), success_ci=interval(diff),
        success_ci90=interval(diff, 0.90), success_p=stats.signflip_exact(by_task),
        tasks_differ=sum(d != 0 for d in by_task), cost=mean(v, every) / mean(c, every),
        cost_ci=interval(mean(v, rows) / mean(c, rows)), cost_p=stats.signflip_cost(cost_gap.to_numpy()),
        tasks_costlier=int((cost_gap > 0).sum()), variant=arm_point(v, rows), control=arm_point(c, rows))


def task_means(runs: pd.DataFrame, tasks, column: str = "score") -> np.ndarray:
    return runs.groupby("task")[column].mean().reindex(list(tasks)).to_numpy(float)


# ------------------------------------------------------------------------------------------------- the Codex studies


@cache
def shared_control() -> dict[str, Change]:
    """TB2 with GPT-5.6 Sol at high effort: subagents enabled, Pi4, Native4 and concise descriptions, each against the
    study's one set of unmodified Codex runs (four runs per task). Holm runs over these four settings."""
    runs = study("control-shared-tb2")
    tasks = sorted(runs["task"].unique())
    rows = numpy_draws(len(tasks), SEED["shared_control"])
    control = arm(runs, "codex")
    out = {name: compare(arm(runs, f"codex-{h}"), control, rows, tasks)
           for name, h in (("subagents", "proactive_subagents"), ("pi4", "pi4"), ("native4", "native4"),
                           ("concise", "concise_v2"))}
    for outcome in ("success", "cost"):
        holm(list(out.values()), outcome)
    return out


@cache
def subagent_changes() -> dict[str, Change]:
    """Subagents enabled against Codex's default instructions, with GPT-5.6 Sol: TB2 at high effort (the shared-control
    study), SWE-bench Lite and TB2 at max effort (Holm over the two), and TB-Science at max effort (alone). On
    TB-Science, the control is two unmodified Codex runs per task plus the end-to-end study's scored run."""
    out = {"tb2-high": shared_control()["subagents"]}
    runs = study("control-subagents")
    for bench in ("swe", "tb2"):
        b = runs[runs["benchmark"] == bench]
        tasks = sorted(b["task"].unique())
        rows = python_draws(len(tasks), SEED["subagents_max"])
        out[f"{bench}-max"] = compare(arm(b, "codex-subagents"), arm(b, "codex"), rows, tasks)
    for outcome in ("success", "cost"):
        holm([out["swe-max"], out["tb2-max"]], outcome)
    sci = runs[runs["benchmark"] == "science"]
    tasks = sorted(sci["task"].unique())
    control = pd.concat([arm(sci, "codex"), end_to_end("science", "sol", "codex", tasks)])
    rows = numpy_draws(len(tasks), SEED["subagents_science"])
    out["science-max"] = compare(arm(sci, "codex-subagents"), control, rows, tasks)
    for key, change in out.items():
        if key != "science-max":
            change.extra.update(wall_time(key))
            change.wall, change.wall_p = change.extra["wall_ratio"], change.extra["wall_p"]
    return out


def wall_time(setting: str) -> dict:
    """Agent wall time with and without subagents (minutes per run), its ratio and the exact sign-flip p over tasks,
    and the subagents that made a model request."""
    e = episodes()
    if setting == "tb2-high":
        e = e[e["study"] == "control-shared-tb2"]
        variant, control = arm(e, "codex-proactive_subagents"), arm(e, "codex")
    else:
        e = e[(e["study"] == "control-subagents") & (e["benchmark"] == setting.split("-")[0])]
        variant, control = arm(e, "codex-subagents"), arm(e, "codex")
    tasks = sorted(control["task"].unique())
    v, c = task_means(variant, tasks, "wall_time_s"), task_means(control, tasks, "wall_time_s")
    return {"variant_min": variant["wall_time_s"].mean() / 60, "control_min": control["wall_time_s"].mean() / 60,
            "wall_ratio": v.mean() / c.mean(), "wall_p": stats.signflip_cost(v - c), "tasks_longer": int((v > c).sum()),
            "subagents_per_run": variant["subagents"].mean(), "runs": len(variant),
            "runs_with_subagents": int((variant["subagents"] > 0).sum())}


def tool_set_change(tool_set: str, benchmark: str, model: str) -> Change:
    """One tool set against its own study's unmodified Codex runs (15 tasks x 3 runs per arm)."""
    runs = tool_set_runs()
    runs = runs[(runs["tool_set"] == tool_set) & (runs["benchmark"] == benchmark) & (runs["model"] == model)]
    tasks = TOOL_SET_TASKS[benchmark]
    rows = python_draws(len(tasks), SEED["tool_sets"])
    return compare(arm(runs, f"codex-{tool_set}"), arm(runs, "codex"), rows, tasks)


def earlier_codex(benchmark: str, model: str) -> pd.DataFrame:
    """The unmodified Codex runs that the tool-set panels pool: both tool-set studies' own and the end-to-end study's
    runs of the same tasks (three per task on TB2, one on TB4)."""
    runs = tool_set_runs()
    runs = arm(runs, "codex", benchmark=benchmark, model=model)
    return pd.concat([runs, end_to_end(benchmark, model, "codex", TOOL_SET_TASKS[benchmark])])


@cache
def combined_tool_sets() -> dict[str, Change]:
    """TB2 with GPT-5.6 Sol, where each tool set ran in two groups: three runs per task against the nine pooled Codex
    runs per task (`earlier_codex`), and four runs per task against the shared-control study's Codex runs. The change
    is each group's change averaged with weights 3 and 4 (cost: the weighted geometric mean of the two ratios)."""
    tasks = sorted(TOOL_SET_TASKS["tb2"])
    rows = numpy_draws(len(tasks), SEED["shared_control"])
    weights = np.array([3, 4])
    shared, ts = study("control-shared-tb2"), tool_set_runs()
    out = {}
    for tool_set in TOOL_SETS:
        groups = [(arm(ts, f"codex-{tool_set}", benchmark="tb2", model="sol"), earlier_codex("tb2", "sol")),
                  (arm(shared, f"codex-{tool_set}"), arm(shared, "codex"))]
        groups = [(per_task(v, tasks), per_task(c, tasks)) for v, c in groups]
        exact = [sum(w * (Fraction(int(v.passes[t]), int(v.n[t])) - Fraction(int(c.passes[t]), int(c.n[t])))
                     for w, (v, c) in zip(weights, groups)) / int(weights.sum()) for t in tasks]
        by_task = np.array([float(x) for x in exact])
        costs = [((v.cost / v.n).to_numpy(), (c.cost / c.n).to_numpy()) for v, c in groups]
        log_by_task = sum(w * np.log(v / c) for w, (v, c) in zip(weights, costs)) / weights.sum()

        def ratio(i):
            return np.exp(sum(w * np.log(v[i].mean(-1) / c[i].mean(-1)) for w, (v, c) in zip(weights, costs))
                          / weights.sum())

        diff = 100 * by_task[rows].mean(1)
        out[tool_set] = Change(
            tasks=len(tasks), success=100 * by_task.mean(), success_ci=interval(diff), success_ci90=interval(diff, 0.9),
            success_p=stats.signflip_exact(exact), tasks_differ=sum(d != 0 for d in exact),
            cost=float(ratio(np.arange(len(tasks)))), cost_ci=interval(ratio(rows)), cost_p=swap_test(costs, weights),
            tasks_costlier=int((log_by_task > 0).sum()), variant={"runs": int(sum(v.n.sum() for v, _ in groups))},
            control={"runs": int(sum(c.n.sum() for _, c in groups))})
    return out


@cache
def tool_set_changes() -> dict[tuple, Change]:
    """The twelve tool-set comparisons, (tool set, benchmark, model) -> Change. TB2 with Sol is the combined
    estimate of both groups. Holm runs over the twelve."""
    out = {}
    for tool_set in TOOL_SETS:
        for bench in ("swe", "tb2", "tb4"):
            for model in MODELS:
                if (bench, model) == ("tb2", "sol"):
                    out[(tool_set, bench, model)] = combined_tool_sets()[tool_set]
                else:
                    out[(tool_set, bench, model)] = tool_set_change(tool_set, bench, model)
    for outcome in ("success", "cost"):
        holm(list(out.values()), outcome)
    return out


@cache
def pooled_point_changes() -> dict[tuple, Change]:
    """Pi4 and Native4 against one Codex point per benchmark and model, which pools `earlier_codex` (nine runs per
    task on TB2, seven on TB4): the keys of Figure 7 (d) and Figure 16 (c, d).
    (tool set, benchmark, model) -> Change."""
    out = {}
    for bench, base in (("tb2", 0), ("tb4", 10)):
        for i, model in enumerate(MODELS):
            tasks = sorted(TOOL_SET_TASKS[bench])
            rows = numpy_draws(len(tasks), [SEED["pooled"], base + i])
            ts = tool_set_runs()
            for tool_set in TOOL_SETS:
                variant = arm(ts, f"codex-{tool_set}", benchmark=bench, model=model)
                out[(tool_set, bench, model)] = compare(variant, earlier_codex(bench, model), rows, tasks)
    return out


@cache
def concise_changes() -> dict[str, Change]:
    """Concise tool descriptions on TB2: with Sol against the shared-control study's Codex runs, with Luna against its
    own (a family of one)."""
    runs = study("control-tool-descriptions")
    tasks = sorted(runs["task"].unique())
    luna = compare(arm(runs, "codex-concise_v2"), arm(runs, "codex"), numpy_draws(len(tasks), SEED["shared_control"]),
                   tasks)
    luna.success_holm, luna.cost_holm = luna.success_p, luna.cost_p
    return {"sol": shared_control()["concise"], "luna": luna}


@cache
def tool_output_changes() -> dict[tuple, Change]:
    """Lowfat, the preview and the cap on TB2, each against the unmodified Codex runs paired with the cap (30 tasks x 3
    runs), and the preview against Lowfat, which share a setup. (variant, model) -> Change; ('preview-vs-lowfat',
    model) for the last. Holm runs over the four same-setup comparisons (the cap and the preview against Lowfat)."""
    runs = study("control-tool-outputs")
    out = {}
    for i, model in enumerate(MODELS):
        m = runs[runs["model"] == model]
        tasks = sorted(m["task"].unique())
        control = arm(m, "codex")
        rows = {k: numpy_draws(len(tasks), [SEED[k], i]) for k in ("cap", "pooled", "preview_vs_lowfat")}
        out[("cap", model)] = compare(arm(m, "codex-cap2k"), control, rows["cap"], tasks)
        for variant in ("lowfat", "preview"):
            out[(variant, model)] = compare(arm(m, f"codex-{variant}"), control, rows["pooled"], tasks)
        out[("preview-vs-lowfat", model)] = compare(arm(m, "codex-preview"), arm(m, "codex-lowfat"),
                                                    rows["preview_vs_lowfat"], TOOL_OUTPUT_TASKS)
    family = [out[(v, m)] for v in ("cap", "preview-vs-lowfat") for m in MODELS]
    for outcome in ("success", "cost"):
        holm(family, outcome)
    return out


@cache
def tool_output_activation() -> dict:
    """How often each tool-output variant changes an output (Section 8.3, App. D.5). The cap: outputs whose tokens
    it cut (tool-output.jsonl). The preview: outputs delivered shorter than the raw output, and code-mode aggregates
    it truncated (output-policy.jsonl), in the runs with these records. Lowfat: its filter checks and their outcomes
    in the runs that its helper did not end. Per model: (outputs changed, runs with one, runs counted)."""
    runs = study("control-tool-outputs")
    out = {}
    for model in MODELS:
        cut, shortened, lowfat_runs = [], [], []
        checks: dict[tuple, int] = {}
        for key in arm(runs, "codex-cap2k", model=model)["run_key"]:
            lines = run_file(key, "tool-output.jsonl").splitlines()
            cut.append(sum(r["after_tokens"] < r["before_tokens"] for r in map(json.loads, lines)))
        for key in arm(runs, "codex-preview", model=model)["run_key"]:
            raw = run_file(key, "output-policy.jsonl")
            if raw is not None:
                records = [json.loads(line) for line in raw.splitlines()]
                shortened.append(sum(r["delivered_bytes"] < r["raw_bytes"] for r in records
                                     if r.get("boundary") == "raw-exec-delivery")
                                 + sum(r.get("truncated", False) for r in records if r.get("boundary") == "code-mode"))
        for key in arm(runs, "codex-lowfat", model=model)["run_key"]:
            records = [json.loads(line) for line in run_file(key, "output-policy.jsonl").splitlines()]
            raw = [r for r in records if r.get("boundary") == "raw-exec"]
            if any(r.get("outcome") == "error" for r in raw):  # the helper timed out and ended the run
                continue
            filters = [r["filter"] for r in raw]
            for f in filters:
                checks[(f["outcome"], f["reason"])] = checks.get((f["outcome"], f["reason"]), 0) + 1
            lowfat_runs.append(sum(f["applied"] for f in filters))
        out[model] = {"cap": (sum(cut), sum(c > 0 for c in cut), len(cut)),
                      "preview": (sum(shortened), sum(c > 0 for c in shortened), len(shortened)),
                      "lowfat": (sum(lowfat_runs), sum(c > 0 for c in lowfat_runs), len(lowfat_runs)),
                      "lowfat_checks": checks}
    return out


# ----------------------------------------------------------------------------------------------- pooled success rate


POOL_ORDER = ("subagents", "pi4", "native4", "concise", "cap", "preview", "lowfat")


def material_failed(runs: pd.DataFrame) -> pd.DataFrame:
    """The runs with every pass that fetched benchmark material (flagged in `benchmark_material`) counted as failed."""
    flagged = (runs["score"] == 1) & (runs["benchmark_material"].fillna("") != "")
    return runs.assign(score=runs["score"].where(~flagged, 0))


def pooled_comparisons(cap_control: str = "paired", material: str = "graded") -> list[tuple[str, str, pd.DataFrame,
                                                                                               pd.DataFrame]]:
    """The 25 comparisons that Table 32 pools: (variant, comparison, variant runs, control runs). The preview
    and Lowfat (and, with cap_control='login', the cap) compare with the end-to-end study's unmodified Codex runs,
    which use the subscription login. With material='failed', the runs with subagents enabled count their passes that
    fetched benchmark material as failed (App. B.1.2)."""
    out = []
    sub = study("control-subagents")
    for bench in ("swe", "tb2"):
        b = sub[sub["benchmark"] == bench]
        variant = arm(b, "codex-subagents")
        out.append(("subagents", f"subagents|{bench}|max", material_failed(variant) if material == "failed" else variant,
                    arm(b, "codex")))
    shared = study("control-shared-tb2")
    for variant, h in (("subagents", "proactive_subagents"), ("pi4", "pi4"), ("native4", "native4"),
                       ("concise", "concise_v2")):
        runs = arm(shared, f"codex-{h}")
        if variant == "subagents" and material == "failed":
            runs = material_failed(runs)
        out.append((variant, f"{variant}|tb2|sol|shared", runs, arm(shared, "codex")))
    ts = tool_set_runs()
    for tool_set in TOOL_SETS:
        for bench in ("swe", "tb2", "tb4"):
            for model in MODELS:
                r = ts[(ts["tool_set"] == tool_set) & (ts["benchmark"] == bench) & (ts["model"] == model)]
                out.append((tool_set, f"{tool_set}|{bench}|{model}", arm(r, f"codex-{tool_set}"), arm(r, "codex")))
    desc = study("control-tool-descriptions")
    out.append(("concise", "concise|tb2|luna", arm(desc, "codex-concise_v2"), arm(desc, "codex")))
    outputs = study("control-tool-outputs")
    for model in MODELS:
        m = outputs[outputs["model"] == model]
        login = end_to_end("tb2", model, "codex", m["task"].unique())
        control = arm(m, "codex") if cap_control == "paired" else login
        out.append(("cap", f"cap|{model}", arm(m, "codex-cap2k"), control))
        for variant in ("preview", "lowfat"):
            out.append((variant, f"{variant}|{model}", arm(m, f"codex-{variant}"), login))
    return out


def strata(comparisons) -> pd.DataFrame:
    """One stratum per comparison and task: passes and runs of each arm, the success difference d and the weight
    n1 n0 / (n1 + n0) of the fixed-effect estimate."""
    rows = []
    for variant, comparison, v, c in comparisons:
        for task in sorted(set(v["task"]) & set(c["task"])):
            a, b = v[v["task"] == task]["score"], c[c["task"] == task]["score"]
            rows.append({"variant": variant, "comparison": comparison, "benchmark": v["benchmark"].iloc[0],
                         "task": task, "n1": len(a), "y1": int(a.sum()), "n0": len(b), "y0": int(b.sum())})
    s = pd.DataFrame(rows)
    s["d"] = s["y1"] / s["n1"] - s["y0"] / s["n0"]
    s["w"] = s["n1"] * s["n0"] / (s["n1"] + s["n0"])
    return s


def task_counts(s: pd.DataFrame) -> np.ndarray:
    """How often each stratum's task appears in each draw: the tasks of each benchmark are drawn once per draw for
    every comparison and model (seed [SEED["pooled"], benchmark index]), so a shared control run moves with its task."""
    counts = np.zeros((len(s), DRAWS))
    for i, bench in enumerate(sorted(s["benchmark"].unique())):
        tasks = sorted(s[s["benchmark"] == bench]["task"].unique())
        rows = numpy_draws(len(tasks), [SEED["pooled"], i])
        per_task = np.stack([(rows == j).sum(1) for j in range(len(tasks))])
        position = {t: j for j, t in enumerate(tasks)}
        for k in np.where(s["benchmark"] == bench)[0]:
            counts[k] = per_task[position[s["task"].iloc[k]]]
    return counts


def fixed_effect(s: pd.DataFrame, counts: np.ndarray, groups: str | None = None) -> tuple[float, np.ndarray]:
    """The pooled change (percent) and its draws: the w-weighted mean of the strata's differences. With `groups`
    ('comparison' or 'variant'), each group's change is computed first and the groups weigh equally."""
    if groups is not None:
        parts = [fixed_effect(s[s[groups] == g], counts[(s[groups] == g).to_numpy()]) for g in s[groups].unique()]
        return float(np.mean([p for p, _ in parts])), np.nanmean([b for _, b in parts], axis=0)
    wd, w = (s["w"] * s["d"]).to_numpy(), s["w"].to_numpy()
    with np.errstate(invalid="ignore"):
        return 100 * wd.sum() / w.sum(), 100 * (wd[:, None] * counts).sum(0) / (w[:, None] * counts).sum(0)


def cluster_signflip(s: pd.DataFrame) -> tuple[float, int, int]:
    """Exact sign-flip p of the pooled change: flipping a task swaps its arms in every comparison that uses it, so each
    benchmark|task contributes sum(w d) exactly. Returns p, clusters and clusters that differ."""
    contrib: dict[str, Fraction] = {}
    for r in s.itertuples():
        w = Fraction(r.n1 * r.n0, r.n1 + r.n0)
        contrib[f"{r.benchmark}|{r.task}"] = contrib.get(f"{r.benchmark}|{r.task}", 0) + w * (
            Fraction(r.y1, r.n1) - Fraction(r.y0, r.n0))
    values = list(contrib.values())
    return stats.signflip_exact(values), len(values), sum(v != 0 for v in values)


def joint_band(points: dict, draws: dict, level: float = 0.90) -> dict:
    """Simultaneous intervals across variants (max-t over the bootstrap): point +- c se, c the `level` quantile of the
    largest standardized deviation across variants."""
    names = list(points)
    d = np.array([points[k] for k in names])
    b = np.vstack([draws[k] for k in names])
    se = b.std(1, ddof=1)
    c = np.quantile(np.max(np.abs(b - d[:, None]) / se[:, None], axis=0), level)
    return {k: (d[i] - c * se[i], d[i] + c * se[i]) for i, k in enumerate(names)}


def conditional_logit(s: pd.DataFrame, counts: np.ndarray) -> dict:
    """Common odds ratio of the change with one stratum per comparison and task (conditional logit), with its 95%
    task-bootstrap interval and two-sided bootstrap p (the model refitted in every draw). Given a stratum's total
    passes, the variant's passes follow Fisher's noncentral hypergeometric distribution, so the fit needs only the
    counts."""
    m = (s["y1"] + s["y0"]).to_numpy()
    n1, n0, y1 = s["n1"].to_numpy(), s["n0"].to_numpy(), s["y1"].to_numpy()
    informative = (m > 0) & (m < n1 + n0)
    kinds = sorted(set(zip(n1[informative], n0[informative], m[informative])))
    which = np.array([kinds.index(k) for k in zip(n1[informative], n0[informative], m[informative])])
    member = np.zeros((len(kinds), informative.sum()))
    member[which, np.arange(informative.sum())] = 1

    def moments(b):
        mean, var = np.empty((len(kinds), len(b))), np.empty((len(kinds), len(b)))
        for i, (a, c, total) in enumerate(kinds):
            k = np.arange(max(0, total - c), min(a, total) + 1)
            logw = np.log([float(math.comb(a, j) * math.comb(c, total - j)) for j in k])[:, None] + k[:, None] * b[None]
            p = np.exp(logw - logw.max(0))
            p /= p.sum(0)
            mean[i] = (k[:, None] * p).sum(0)
            var[i] = (k[:, None] ** 2 * p).sum(0) - mean[i] ** 2
        return mean, var

    def solve(weights, passes):  # Newton's method on the conditional score, one log odds ratio per column
        b = np.zeros(weights.shape[1])
        for _ in range(100):
            mean, var = moments(b)
            step = np.clip((passes - (weights * mean).sum(0)) / (weights * var).sum(0), -1, 1)
            b += step
            if np.abs(step).max() < 1e-11:
                return b
        raise RuntimeError("the conditional logit did not converge")

    b = solve(member.sum(1, keepdims=True), np.array([y1[informative].sum()], float))[0]
    weights = counts[informative]
    boot = solve(member @ weights, y1[informative].astype(float) @ weights)
    return {"odds_ratio": float(np.exp(b)), "ci": tuple(np.exp(interval(boot))),
            "p": float(min(1, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))),
            "informative_strata": int(informative.sum())}


@cache
def pooled_success(material: str = "graded") -> dict:
    """Table 32's numbers: the success-rate change pooled within each variant and across all seven, with 95%
    task-bootstrap intervals, the joint 90% band across variants, the exact sign-flip tests and the conditional logit
    check. With material='failed', passes with subagents enabled that fetched benchmark material count as failed."""
    comparisons = pooled_comparisons(material=material)
    s = strata(comparisons)
    counts = task_counts(s)
    out = {"variants": {}, "strata": len(s)}
    points, draws = {}, {}
    for variant in POOL_ORDER:
        keep = (s["variant"] == variant).to_numpy()
        points[variant], draws[variant] = fixed_effect(s[keep], counts[keep])
        p, clusters, differ = cluster_signflip(s[keep])
        out["variants"][variant] = {
            "change": points[variant], "ci": interval(draws[variant]), "p": p, "clusters": clusters,
            "clusters_differ": differ, "comparisons": int(s[keep]["comparison"].nunique()),
            "runs": sum(len(v) + len(c) for name, _, v, c in comparisons if name == variant)}
    for name, holm_p in zip(POOL_ORDER, stats.holm([out["variants"][v]["p"] for v in POOL_ORDER])):
        out["variants"][name]["p_holm"] = holm_p
    for name, band in joint_band(points, draws).items():
        out["variants"][name]["joint90"] = band
    without = (s["variant"] != "subagents").to_numpy()
    for label, keep in (("all", np.ones(len(s), bool)), ("without_subagents", without)):
        point, boot = fixed_effect(s[keep], counts[keep])
        chosen = [(v, c) for name, _, v, c in comparisons if label == "all" or name != "subagents"]
        out[label] = {"change": point, "ci": interval(boot), "ci90": interval(boot, 0.90),
                      "comparisons": int(s[keep]["comparison"].nunique()),
                      "runs": sum(len(v) + len(c) for v, c in chosen),  # a shared control run counts in each comparison
                      "distinct_runs": len(set().union(*(set(v["run_key"]) | set(c["run_key"]) for v, c in chosen))),
                      "p": cluster_signflip(s[keep])[0], "margins": margins(s[keep], counts[keep])}
        band = joint_band({v: points[v] for v in POOL_ORDER if label == "all" or v != "subagents"},
                          {v: draws[v] for v in POOL_ORDER if label == "all" or v != "subagents"})
        out[label]["largest_joint90"] = max(max(abs(lo), abs(hi)) for lo, hi in band.values())
    if material == "failed":
        return out
    out["all"]["logit"] = conditional_logit(s, counts)
    login = strata(pooled_comparisons(cap_control="login"))
    out["cap_vs_login_margins"] = margins(login, task_counts(login))
    acting = s[~s["variant"].isin(["preview", "lowfat"])]
    out["without_preview_lowfat_margins"] = margins(acting, task_counts(acting))
    return out


def subagent_material_check() -> dict:
    """App. B.1.2 (and Section 8.1): the subagent comparisons with the one pass that fetched benchmark material (TB2 at
    max effort) counted as failed: the TB2 change at max effort, the change pooled with subagents enabled (with Holm
    correction across the seven variants), and the change pooled across all seven."""
    b = study("control-subagents").query("benchmark == 'tb2'")
    tasks = sorted(b["task"].unique())
    variant = arm(b, "codex-subagents")
    flagged = variant[(variant["score"] == 1) & (variant["benchmark_material"].fillna("") != "")]
    tb2 = compare(material_failed(variant), arm(b, "codex"), python_draws(len(tasks), SEED["subagents_max"]), tasks)
    p = pooled_success(material="failed")
    return {"flagged": sorted(flagged["task"]), "tb2-max": tb2, "pooled": p["variants"]["subagents"], "all": p["all"]}


def margins(s: pd.DataFrame, counts: np.ndarray) -> dict:
    """The smallest +-margin (percent) that the 90% interval rules out, with runs, comparisons or variants weighted
    equally."""
    out = {}
    for name, groups in (("run", None), ("comparison", "comparison"), ("variant", "variant")):
        lo, hi = interval(fixed_effect(s, counts, groups)[1], 0.90)
        out[name] = max(abs(lo), abs(hi))
    return out


# ------------------------------------------------------------------------------------------------------- compaction


@cache
def compaction_changes() -> dict[str, Change]:
    """Claude Code with Opus 5.5 on 15 TB4 tasks: each threshold against the default (167K tokens). Means weight the
    tasks equally (the default ran twice per task, the others three times). The study's analysis drew 10,000 task
    bootstraps with random.choice, one stream per setting and outcome (SEED["compaction"] plus the setting's index).
    Holm runs over the three settings."""
    runs = compaction_runs()
    tasks = sorted(runs["task"].unique())
    stock = runs[runs["setting"] == "stock"]
    c = {k: task_means(stock, tasks, k) for k in ("score", "cost_usd", "hours")}
    out = {}
    for i, setting in enumerate(("A64", "A100", "Ainf")):
        variant = runs[runs["setting"] == setting]
        v = {k: task_means(variant, tasks, k) for k in ("score", "cost_usd", "hours")}
        draws = {k: python_draws(len(tasks), seed + i, 10_000, choice=True) for k, seed in SEED["compaction"].items()}
        ratio = lambda col, rows: v[col][rows].mean(-1) / c[col][rows].mean(-1)
        diff = 100 * (v["score"] - c["score"])
        by_task = [Fraction(int(variant[variant.task == t].score.sum()), int((variant.task == t).sum()))
                   - Fraction(int(stock[stock.task == t].score.sum()), int((stock.task == t).sum())) for t in tasks]
        every = np.arange(len(tasks))
        out[setting] = Change(
            tasks=len(tasks), success=diff.mean(), success_ci=interval(diff[draws["score"]].mean(1)),
            success_ci90=interval(diff[draws["score"]].mean(1), 0.9), success_p=stats.signflip_exact(by_task),
            tasks_differ=sum(d != 0 for d in by_task), cost=float(ratio("cost_usd", every)),
            cost_ci=interval(ratio("cost_usd", draws["cost_usd"])),
            cost_p=stats.signflip_cost(v["cost_usd"] - c["cost_usd"]),
            tasks_costlier=int((v["cost_usd"] > c["cost_usd"]).sum()), variant={}, control={},
            wall=float(ratio("hours", every)), wall_ci=interval(ratio("hours", draws["hours"])),
            wall_p=stats.signflip_cost(v["hours"] - c["hours"]),
            extra={"tasks_better": sum(d > 0 for d in by_task), "tasks_worse": sum(d < 0 for d in by_task)})
    for outcome in ("success", "cost", "wall"):
        holm(list(out.values()), outcome)
    return out


def compaction_settings() -> pd.DataFrame:
    """Per setting: runs, compactions and main-agent calls per run, success rate (%), cost per run (USD), wall time per
    run (h) and largest context, each the mean over tasks of the task means; and cost by token kind (USD per run)."""
    runs = compaction_runs().copy()
    for kind, price in TOKEN_PRICE.items():
        runs[f"usd_{kind}"] = runs[f"rec_{kind}"] * data.prices().loc["opus55", price] / 1e6
    columns = ["score", "cost_usd", "hours", "compactions", "main_calls", "peak_context", "usd_input",
               "usd_cache_write", "usd_cache_read", "usd_output"]
    out = runs.groupby(["setting", "task"])[columns].mean().groupby("setting").mean()
    out["runs"] = runs.groupby("setting").size().astype(int)
    out["success"] = 100 * out.pop("score")
    return out.loc[list(COMPACTION_SETTINGS)]


# ---------------------------------------------------------------------------------------------------------- formatting


def fmt(x: float, digits: int = 1, signed: bool = False) -> str:
    return style.num(x, digits, signed, math=True)


def br(values, digits: int = 1, signed: bool = True) -> str:
    return f"$[{fmt(values[0], digits, signed)}, {fmt(values[1], digits, signed)}]$"


def pct_ci(change: Change) -> str:
    return f"$[{fmt(100 * (change.cost_ci[0] - 1), 0, True)}, {fmt(100 * (change.cost_ci[1] - 1), 0, True)}]$"


def success_cell(change: Change, equivalence: bool = True) -> str:
    cell = f"${fmt(change.success, 1, True)}$ {br(change.success_ci)}"
    return cell + (" $\\equiv$" if equivalence and change.similar else "")


def cost_cell(change: Change, note: str = "") -> str:
    return f"${fmt(change.cost_pct, 0, True)}$\\% {pct_ci(change)}{note}"


def block(title: str) -> str:
    return f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"


# ---------------------------------------------------------------------------------------------------------- the tables


def table_summary() -> dict:
    """Table 31: every Codex comparison of Section 8, each against its own control (cost per run or change in
    cost, and the change in success rate, with 95% intervals; equivalence where the comparison has its own control)."""
    sub, ts, pp = subagent_changes(), tool_set_changes(), pooled_point_changes()
    conc, outs = concise_changes(), tool_output_changes()
    model_name = lambda m: data.MODELS[m].split()[-1]
    lines = [block("Subagent delegation: subagents enabled vs.\\ default instructions, 15 tasks; 4 runs at high "
                   "effort, 3 runs at max effort")]
    for key, label, note in (("tb2-high", "TB2, high effort", ""), ("swe-max", "SWE-bench Lite, max effort", "a"),
                             ("tb2-max", "TB2, max effort", "a"),
                             ("science-max", "TB-Science, max effort\\textsuperscript{b}", "")):
        c = sub[key]
        cost = (f"\\${fmt(c.control['cost'], 2)}$\\rightarrow$\\${fmt(c.variant['cost'], 2)} per run; ratio "
                f"{fmt(c.cost)}$\\times$ {br(c.cost_ci, signed=False)}")
        cost += f"\\textsuperscript{{{note}}}" if note else ""
        lines.append(f"{label} & Sol & {cost} & {success_cell(c, key != 'science-max')} \\\\")
    cost, succ = [c.cost_pct for c in ts.values()], [c.success for c in ts.values()]
    lines += ["\\addlinespace", block("Tool set: Pi4 and Native4 vs.\\ their own unmodified Codex runs, 15 tasks "
                                      "$\\times$ 3 runs, 12 comparisons\\textsuperscript{c}"),
              f"SWE-bench Lite, TB2, TB4 & Luna, Sol & ${fmt(min(cost), 0, True)}$ to ${fmt(max(cost), 0, True)}$\\% & "
              f"${fmt(min(succ), 1, True)}$ to ${fmt(max(succ), 1, True)}$ \\\\",
              "\\addlinespace", block("Tool set vs.\\ one Codex point per benchmark and model (Figures~\\ref{fig:sec5-"
                                      "pareto}c--d and~\\ref{fig:sec5-pareto-more}c--d)\\textsuperscript{c}")]
    for bench in ("tb2", "tb4"):
        for tool_set in TOOL_SETS:
            for i, model in enumerate(MODELS):
                combined = (bench, model) == ("tb2", "sol")
                c = combined_tool_sets()[tool_set] if combined else pp[(tool_set, bench, model)]
                note = "\\textsuperscript{d}" if combined else ""
                label = f"{data.BENCHMARKS[bench]}, {VARIANT[tool_set][0]}" if i == 0 else ""
                success = success_cell(c, False) + (note if tool_set == "native4" else "")
                lines.append(f"{label} & {model_name(model)} & {cost_cell(c, note)} & {success} \\\\")
    lines += ["\\addlinespace", block("Tool descriptions: concise vs.\\ unmodified Codex, 15 tasks $\\times$ 4 "
                                      "runs\\textsuperscript{e}")]
    for i, model in enumerate(("sol", "luna")):
        c = conc[model]
        lines.append(f"{'TB2' if i == 0 else ''} & {model_name(model)} & {cost_cell(c)} & {success_cell(c)} \\\\")
    lines += ["\\addlinespace", block("Tool-output variants vs.\\ unmodified Codex paired with the cap, TB2")]
    for variant, label in (("lowfat", "Lowfat"), ("preview", "Preview"), ("cap", "Tool-output cap")):
        for i, model in enumerate(MODELS):
            c = outs[(variant, model)]
            note = "\\textsuperscript{f}" if variant == "cap" else ""
            lines.append(f"{label if i == 0 else ''} & {model_name(model)} & {cost_cell(c, note)} & "
                         f"{success_cell(c)} \\\\")
    flagged, tasks = flagged_science_passes(), science_subagent_tasks()
    improved, worse = int((tasks.subagents > tasks.codex).sum()), int((tasks.subagents < tasks.codex).sum())
    notes = [
        "\\textsuperscript{a}The ratio of the two configurations' mean recorded cost per run "
        "(Appendix~\\ref{app:subagent-protocol}).",
        "\\textsuperscript{b}Compared with unmodified Codex runs of the same 15 tasks. Runs with subagents enabled had "
        "native web search disabled. Counted as failures, the three passes that fetched benchmark files give "
        f"{fmt(flagged['rate'])}\\% (${fmt(flagged['change'])}$; Appendix~\\ref{{app:science-subagent-traces}}). "
        f"{_words(improved)} tasks improve, {_words(worse).lower()} worsen, and "
        f"{_words(len(tasks) - improved - worse).lower()} tie (sign-flip $p={fmt(sub['science-max'].success_p, 2)}$).",
        "\\textsuperscript{c}2 variants $\\times$ 3 benchmarks $\\times$ 2 models; "
        "Appendix~\\ref{app:tool-interface-results} gives each test. Rows compared with one Codex point pool "
        "unmodified Codex runs of the same tasks across studies (Appendix~\\ref{app:component-implementations}).",
        "\\textsuperscript{d}Over seven runs per task for each variant and 13 for Codex "
        "(Appendix~\\ref{app:tool-interface-protocol}). \\texttt{Native4}'s lower success rate is not statistically "
        f"detectable (sign-flip $p={fmt(ts[('native4', 'tb2', 'sol')].success_p, 3)}$).",
        "\\textsuperscript{e}With Sol, compared with the unmodified Codex runs of the subagent row at high effort. "
        "With Luna, compared with its own unmodified Codex runs (Appendix~\\ref{app:schema-results}).",
        "\\textsuperscript{f}Both survive Holm correction across the four same-setup comparisons."]
    text = ("\\begin{tabular}{@{}llll@{}}\n\\toprule\nComparison & Model & Cost per run or change in cost & "
            "Success-rate change (\\%) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\par\\vspace{2pt}\n\\begin{minipage}{0.95\\textwidth}\\footnotesize\n" + "\n".join(notes)
            + "\n\\end{minipage}\n")
    style.write_table("table31_component_comparisons", text)
    return {"subagents": sub, "tool_sets": ts, "pooled_point": pp, "concise": conc, "tool_outputs": outs}


def _words(n: int) -> str:
    return {0: "No", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}.get(n, str(n))


def table_pooled_success() -> dict:
    """Table 32: the success-rate change pooled within each Codex variant and across all seven."""
    p = pooled_success()
    rows = {"subagents": ("Subagents enabled", "SWE-bench Lite (max); TB2 (max, high); Sol"),
            "pi4": ("Pi4 tool set", "3 benchmarks $\\times$ 2 models; TB2, Sol twice"),
            "native4": ("Native4 tool set", "3 benchmarks $\\times$ 2 models; TB2, Sol twice"),
            "concise": ("Concise tool descriptions", "TB2 $\\times$ 2 models"),
            "cap": ("Tool-output cap", "TB2 $\\times$ 2 models, paired control"),
            "preview": ("Preview", "TB2 $\\times$ 2 models, vs.\\ subscription login"),
            "lowfat": ("Lowfat", "TB2 $\\times$ 2 models, vs.\\ subscription login")}
    lines = []
    for v, (name, scope) in rows.items():
        x = p["variants"][v]
        lines.append(f"{name} & {scope} & {x['runs']:,} & ${fmt(x['change'], 1, True)}$ {br(x['ci'])} & "
                     f"{br(x['joint90'])} \\\\")
    lines.append("\\midrule")
    for key, name in (("all", "All seven, pooled"), ("without_subagents", "Without subagents enabled")):
        x = p[key]
        lines.append(f"{name} & {x['comparisons']} comparisons & {x['runs']:,} & ${fmt(x['change'], 1, True)}$ "
                     f"{br(x['ci'])} & 90\\%: {br(x['ci90'])} \\\\")
    text = ("\\begin{tabular}{@{}llrrr@{}}\n\\toprule\nVariant & Benchmarks and models & Runs & "
            "Success-rate change (\\%) & Joint 90\\% band \\\\\n\\midrule\n" + "\n".join(lines)
            + "\n\\bottomrule\n\\end{tabular}\n")
    style.write_table("table32_pooled_success", text)
    return p


def science_subagent_tasks() -> pd.DataFrame:
    """Passing runs out of three per TB-Science task, for unmodified Codex and Codex with subagents enabled."""
    runs = study("control-subagents")
    sci = runs[runs["benchmark"] == "science"]
    tasks = sorted(sci["task"].unique())
    codex = pd.concat([arm(sci, "codex"), end_to_end("science", "sol", "codex", tasks)])
    return pd.DataFrame({"codex": codex.groupby("task")["score"].sum(),
                         "subagents": arm(sci, "codex-subagents").groupby("task")["score"].sum()}).reindex(tasks)


def flagged_science_passes() -> dict:
    """The TB-Science passes with subagents enabled whose subagents fetched benchmark files (flagged in
    `benchmark_material`), counted as failures."""
    runs = arm(study("control-subagents"), "codex-subagents", benchmark="science")
    flagged = runs[(runs["score"] == 1) & (runs["benchmark_material"].fillna("") != "")]
    passes = int(runs["score"].sum()) - len(flagged)
    rate = 100 * passes / len(runs)
    return {"flagged": len(flagged), "passes": passes, "rate": rate,
            "change": rate - subagent_changes()["science-max"].control["success"]}


def table_science_subagent_tasks() -> pd.DataFrame:
    """Table 33: the TB-Science tasks on which the two configurations differ (passing runs out of three).
    The last column of the paper's table reads the trajectories and is not rebuilt here."""
    t = science_subagent_tasks()
    more, fewer, same = t[t.subagents > t.codex], t[t.subagents < t.codex], t[t.subagents == t.codex]
    lines = ["\\multicolumn{3}{@{}l}{\\emph{Subagents enabled pass more often}} \\\\"]
    lines += [f"{task} & {r.codex} & {r.subagents} \\\\" for task, r in
              more.sort_values(["subagents", "codex"], ascending=[False, True]).iterrows()]
    lines += ["\\midrule", "\\multicolumn{3}{@{}l}{\\emph{Subagents enabled pass less often}} \\\\"]
    lines += [f"{task} & {r.codex} & {r.subagents} \\\\" for task, r in
              fewer.sort_values(["codex", "subagents"], ascending=[False, True]).iterrows()]
    lines += ["\\midrule", f"{_words(len(same))} other tasks & {same.codex.sum()} & {same.subagents.sum()} \\\\"]
    text = ("% The paper's fourth column, the trajectory findings, comes from reading the runs and is not rebuilt.\n"
            "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nTask & Codex & Subagents enabled \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    style.write_table("table33_science_subagent_tasks", text)
    return t


def table_compaction_ablation() -> pd.DataFrame:
    """Table 34: Claude Code with Opus 5.5 on 15 TB4 tasks by compaction threshold; means over tasks and
    each change against the default with its 95% paired task-bootstrap interval."""
    s, ch = compaction_settings(), compaction_changes()
    lines = []
    for setting in ("A64", "A100", "stock", "Ainf"):
        r = s.loc[setting]
        compactions = "0" if r.compactions == 0 else f"{r.compactions:.1f}"
        head = f"{COMPACTION_SETTINGS[setting]} & {int(r.runs)} & {compactions}"
        if setting == "stock":
            lines.append(f"{head} & {r.success:.1f} & & {r.cost_usd:.2f} & & {r.hours:.2f} & \\\\")
            continue
        c = ch[setting]
        small = lambda lo, hi, d=2: f"\\,{{\\scriptsize[{_sm(lo, d)}, {_sm(hi, d)}]}}"
        lines.append(
            f"{head} & {r.success:.1f} & {_sm(c.success, 1)}{small(*c.success_ci, 1)} & {r.cost_usd:.2f} & "
            f"{c.cost:.2f}$\\times${small(*c.cost_ci)} & {r.hours:.2f} & {c.wall:.2f}$\\times$"
            f"{small(*c.wall_ci)} \\\\")
    text = ("\\begin{tabular}{@{}lrrrlrlrl@{}}\n\\toprule\n & & & \\multicolumn{2}{c}{\\textbf{Success rate (\\%)}} & "
            "\\multicolumn{2}{c}{\\textbf{Cost per run (USD)}} & "
            "\\multicolumn{2}{c}{\\textbf{Wall time per run (h)}} \\\\\n"
            "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n\\textbf{Compacts at} & \\textbf{Runs} & "
            "\\textbf{\\begin{tabular}[b]{@{}r@{}}Compactions\\\\per run\\end{tabular}} & \\textbf{Mean} & "
            "\\textbf{Change} & \\textbf{Mean} & \\textbf{Change} & \\textbf{Mean} & \\textbf{Change} \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    style.write_table("table34_compaction_threshold", text)
    return s


def _sm(x: float, digits: int) -> str:
    """A signed small number in the compaction table's style ($-$24.4, $+$4.4; ratios unsigned)."""
    if digits == 2:
        return f"{x:.2f}"
    text = f"{x:+.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$")


# --------------------------------------------------------------------------------------------------------- text facts


def subagent_facts() -> dict:
    """The numbers that Section 8.1 and App. B.3.3 state about subagents, and the delegation of unmodified Codex in the
    end-to-end study (App. D.1)."""
    sub = subagent_changes()
    out = {key: {**c.extra, "cost_holm": c.cost_holm, "success_p": c.success_p, "tasks_differ": c.tasks_differ,
                 "tasks_costlier": c.tasks_costlier} for key, c in sub.items()}
    sci = arm(episodes(), "codex-subagents", benchmark="science")
    out["science-max"]["subagents_per_run"] = sci["subagents"].mean()
    out["science-max"]["flagged"] = flagged_science_passes()
    out["tb2-high"]["subagent_cost_share"] = subagent_cost_share()
    # Every end-to-end run of unmodified Codex with model calls in its per-run summary (the one run whose own records
    # are withheld keeps its summary row, so it counts too); a run delegates when it makes subagent calls.
    unmodified = data.percall_runs()
    recorded = unmodified[(unmodified["harness"] == "codex") & (unmodified["calls"] > 0)]
    gpt = recorded[recorded["model"].isin(MODELS)]
    delegating = recorded[recorded["subagent"] > 0]
    out["unmodified_codex"] = {"runs": len(recorded), "with_subagents": len(delegating),
                               "delegating": sorted(zip(delegating["benchmark"], delegating["model"])),
                               "runs_per_gpt_model": gpt.groupby("model").size().to_dict(),
                               "gpt_with_subagents": int((gpt["subagent"] > 0).sum())}
    return out


def subagent_cost_share() -> float:
    """Share of the recorded cost that subagents' requests account for, with subagents enabled on TB2 at high effort
    (each request's usage in the run's wire log, priced at GPT-5.6 Sol's prices)."""
    runs = arm(study("control-shared-tb2"), "codex-proactive_subagents")
    price = data.prices().loc["sol"].to_dict()
    main = sub = 0.0
    for key in runs["run_key"]:
        records = [json.loads(line) for line in run_file(key, "requests.jsonl").splitlines()]
        root = next(r["root_thread_id"] for r in records if r["kind"] == "request")
        for r in records:
            if r["kind"] == "response.completed" and r.get("usage"):
                if r["thread_id"] == root:
                    main += _sol_cost(r["usage"], price)
                else:
                    sub += _sol_cost(r["usage"], price)
    return sub / (main + sub)


def _sol_cost(usage: dict, price: dict) -> float:
    """GPT-5.6 Sol's price of one request: cached input at the cache-read price, other input at the cache-write price
    (it is written to the cache), and output."""
    cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
    return ((usage["input_tokens"] - cached) * price["write"] + cached * price["read"]
            + usage["output_tokens"] * price["output"]) / 1e6


def tool_set_facts() -> dict:
    """Section 8.2's numbers on the tool sets: how many comparisons cost less, which survive Holm, and the TB4 savings
    without takens-embedding-lean."""
    ts = tool_set_changes()
    out = {"cheaper": sum(c.cost < 1 for c in ts.values()),
           "cost_detectable": [k for k, c in ts.items() if c.cost_p < stats.ALPHA],
           "cost_after_holm": [k for k, c in ts.items() if c.cost_holm < stats.ALPHA],
           "success_detectable": [k for k, c in ts.items() if c.success_p < stats.ALPHA],
           "similar": sum(c.similar for c in ts.values()),
           "widest": max(ts.items(), key=lambda kv: kv[1].success_ci[1] - kv[1].success_ci[0])}
    runs = tool_set_runs()
    tb4 = runs[(runs["benchmark"] == "tb4") & (runs["model"] == "sol")]
    task = "takens-embedding-lean"
    out["without_takens"] = {}
    for tool_set in TOOL_SETS:
        r = tb4[(tb4["tool_set"] == tool_set) & (tb4["task"] != task)]
        saving = 1 - arm(r, f"codex-{tool_set}")["cost_usd"].mean() / arm(r, "codex")["cost_usd"].mean()
        out["without_takens"][tool_set] = saving
    on_task = tb4[tb4["task"] == task]
    codex = arm(on_task, "codex")
    out["takens"] = {"codex_cost": codex.groupby("tool_set")["cost_usd"].mean().to_dict(),
                     "codex_passes": int(codex["score"].sum()), "codex_runs": len(codex),
                     "variant_passes": int(on_task[on_task["harness"] != "codex"]["score"].sum()),
                     "variant_cost": (on_task[on_task["harness"] != "codex"]["cost_usd"].min(),
                                      on_task[on_task["harness"] != "codex"]["cost_usd"].max())}
    return out


def tool_output_facts() -> dict:
    """The numbers of Section 8.3 and App. B.3.6: Holm-adjusted cap savings, the preview against Lowfat,
    calls per run with the cap, and how much Codex's cost differs between the gateway and the subscription login."""
    outs = tool_output_changes()
    runs = study("control-tool-outputs")
    calls = data.percall("control_runs.csv").set_index("run_key")["calls"]
    out = {"cap_cost_holm": {m: outs[("cap", m)].cost_holm for m in MODELS},
           "preview_vs_lowfat": {m: outs[("preview-vs-lowfat", m)] for m in MODELS}, "cap_calls_change": {},
           "access": {}}
    for i, model in enumerate(MODELS):
        m = runs[runs["model"] == model]
        cap, ctl = arm(m, "codex-cap2k"), arm(m, "codex")
        out["cap_calls_change"][model] = calls[cap["run_key"]].mean() / calls[ctl["run_key"]].mean() - 1
        tasks = sorted(m["task"].unique())
        login = end_to_end("tb2", model, "codex", tasks)
        out["access"][model] = compare(ctl, login, numpy_draws(len(tasks), [SEED["pooled"], i]), tasks)
    return out


def compaction_facts() -> dict:
    """The numbers of Section 8.4, App. B.3.7 and App. D.7 on the compaction study."""
    s, ch, runs = compaction_settings(), compaction_changes(), compaction_runs()
    stock = s.loc["stock"]
    out = {"changes": ch, "settings": s,
           "compaction_rate": {k: s.loc[k, "compactions"] / stock["compactions"] for k in ("A64", "A100")},
           "output_ratio_A100": s.loc["A100", "usd_output"] / stock["usd_output"],
           "cache_write_ratio_A100": s.loc["A100", "usd_cache_write"] / stock["usd_cache_write"],
           "cache_read_drop_A100": stock["usd_cache_read"] - s.loc["A100", "usd_cache_read"],
           "cache_read_rise_Ainf": s.loc["Ainf", "usd_cache_read"] - stock["usd_cache_read"],
           "output_ratio_Ainf": s.loc["Ainf", "usd_output"] / stock["usd_output"],
           "cache_write_ratio_Ainf": s.loc["Ainf", "usd_cache_write"] / stock["usd_cache_write"],
           "stopped_A64": int(((runs["setting"] == "A64") & (runs["ending"] == "context_limit")).sum())}
    # App. D.7: the runs in which the main agent's request is refused, and how many of them pass (a refusal keeps the
    # verifier's grade). Most such runs end at the refusal; in one, Claude Code goes on after it.
    refused = compaction_refusals()
    main = refused[refused["refused_main"] > 0]
    only_sub = refused[(refused["refused_main"] == 0) & (refused["refused_sub"] > 0)]
    out["refusals"] = {"main_agent": len(main), "main_agent_passed": int(main["score"].sum()),
                       "ended_by_refusal": int((main["ending"] == "refusal").sum()),
                       "subagent_only": len(only_sub), "subagent_only_passed": int(only_sub["score"].sum())}
    a64 = runs[(runs["setting"] == "A64") & (runs["ending"] != "context_limit")]
    kept = sorted(a64["task"].unique())
    st = runs[(runs["setting"] == "stock") & runs["task"].isin(kept)]
    out["A64_without_stops"] = {"tasks": len(kept), "success": 100 * task_means(a64, kept).mean(),
                                "stock_success": 100 * task_means(st, kept).mean()}
    tb4 = end_to_end("tb4", "opus55", "cc", runs["task"].unique())
    compacted = sorted(tb4[tb4["compactions_main"] > 0]["task"])
    out["tasks_compacted_end_to_end"] = len(compacted)
    other = sorted(set(runs["task"]) - set(compacted))
    calls = lambda setting, tasks: task_means(runs[runs["setting"] == setting], tasks, "main_calls").mean()
    out["calls_where_default_compacts"] = {"Ainf": calls("Ainf", compacted), "stock": calls("stock", compacted)}
    out["other_tasks"] = {k: {"success": 100 * task_means(runs[runs["setting"] == k], other).mean(),
                              "cost": task_means(runs[runs["setting"] == k], other, "cost_usd").mean()}
                          for k in ("Ainf", "stock")}
    priced = sum(runs[f"rec_{k}"] * data.prices().loc["opus55", price] for k, price in TOKEN_PRICE.items()) / 1e6
    out["price_check"] = float((priced / runs["recorded_cost_usd"] - 1).abs().max())
    return out


def compaction_frequency() -> pd.DataFrame:
    """How often the main agent compacts in the end-to-end study, per benchmark, model and harness: runs counted, runs
    that compact at least once (%) and compactions per run (`compactions_main`)."""
    e = data.end_to_end().dropna(subset=["compactions_main"])
    g = e.groupby(["benchmark", "model", "harness"])["compactions_main"]
    return pd.DataFrame({"runs": g.size(), "compacting": g.apply(lambda x: int((x > 0).sum())),
                         "share": g.apply(lambda x: 100 * (x > 0).mean()), "per_run": g.mean()})


def first_call_tokens() -> pd.DataFrame:
    """Input tokens of each run's first model call, for Codex and the concise descriptions on TB2 (wire logs)."""
    runs = pd.concat([study("control-shared-tb2"), study("control-tool-descriptions")])
    runs = runs[runs["harness"].isin(["codex", "codex-concise_v2"])]
    tokens = []
    for key in runs["run_key"]:
        first = None
        for line in run_file(key, "requests.jsonl").splitlines():
            r = json.loads(line)
            if r["kind"] == "response.completed" and r.get("usage"):
                first = r["usage"]["input_tokens"]
                break
        tokens.append(first)
    return runs.assign(first_call=tokens)[["study", "model", "harness", "task", "first_call"]]


# --------------------------------------------------------------------------------------------------------- the figures


def _key_text(cost: str, success: float) -> str:
    return f"{cost}  {fmt(success, 1, True).replace('-', '−')}%"


def _cost_key(change: Change, ratio: bool) -> str:
    return f"{change.cost:.1f}×" if ratio else f"{fmt(change.cost_pct, 0, True).replace('-', '−')}%"


def _panel(ax, title, codex, variants, refs=(), note=None, ratio=False, broken=True, hollow=None, title_size=7.5):
    """One cost-success panel: Codex, arrows to each variant, per-arm 95% whiskers, references and a boxed key. A panel
    whose cost axis starts at $0 (`broken` false) also shows the whole success interval of Codex and each variant."""
    style.grid(ax, "both")
    for point, color, marker, size in [(codex, style.HARNESS_COLOR["codex"], "h", 9)] + \
            [(p, style.HARNESS_COLOR[h], m, 8) for h, m, p in refs]:
        ax.errorbar(point["cost"], point["success"], xerr=np.abs(np.subtract(point["cost_ci"], point["cost"]))[:, None],
                    yerr=np.abs(np.subtract(point["success_ci"], point["success"]))[:, None], color=color, alpha=0.25,
                    lw=0.7, zorder=1)
        ax.plot(point["cost"], point["success"], marker, color=color, ms=size, mec="white", mew=0.8, zorder=4)
    handles = []
    for name, point, change in variants:
        label, color, marker = VARIANT[name]
        ax.errorbar(point["cost"], point["success"], xerr=np.abs(np.subtract(point["cost_ci"], point["cost"]))[:, None],
                    yerr=np.abs(np.subtract(point["success_ci"], point["success"]))[:, None], color=color, alpha=0.3,
                    lw=0.7, zorder=1)
        ax.annotate("", (point["cost"], point["success"]), (codex["cost"], codex["success"]),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4, "shrinkA": 6, "shrinkB": 7}, zorder=3)
        ax.plot(point["cost"], point["success"], marker, color=color, ms=10, mec=style.INK, mew=0.8, zorder=5)
        handles.append((Line2D([], [], marker=marker, color=color, ls="", ms=6, mec=style.INK, mew=0.5),
                        _key_text(_cost_key(change, ratio), change.success)))
    if hollow is not None:
        name, rate = hollow
        point = variants[0][1]
        ax.plot([point["cost"]] * 2, [point["success"], rate], ls="--", color=VARIANT[name][1], lw=0.8, zorder=2)
        ax.plot(point["cost"], rate, "o", mfc="white", mec=VARIANT[name][1], ms=5, zorder=4)
    ax.legend([h for h, _ in handles], [t for _, t in handles], loc="best", frameon=True, fontsize=6.5,
              handletextpad=0.3, borderpad=0.4, framealpha=1, edgecolor="#bbbbbb")
    ax.set_title(title, loc="left", fontweight="normal", fontsize=title_size)
    if note:
        ax.text(0.5, 0.94, note, transform=ax.transAxes, ha="center", va="top", fontsize=7, color=style.INK)
    xs = [codex["cost"]] + [p["cost"] for _, p, _ in variants] + [p["cost"] for _, _, p in refs]
    ys = [codex["success"]] + [p["success"] for _, p, _ in variants] + [p["success"] for _, _, p in refs]
    if not broken:
        ys += [v for p in [codex] + [p for _, p, _ in variants] for v in p["success_ci"]]
    if broken:  # the cost axis starts near the data, marked // at the origin
        pad = 0.15 * (max(xs) - min(xs))
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.text(0, 0, "//", transform=ax.transAxes, ha="center", va="center", fontsize=8, color=style.AXIS)
    else:
        ax.set_xlim(0, 1.15 * max(xs))
    span = max(10, max(ys) - min(ys))  # room above for the note and below for the key
    ax.set_ylim(max(0, min(ys) - span * (0.3 + 0.25 * len(handles))), min(100, max(ys) + 0.35 * span))
    ax.xaxis.set_major_formatter(lambda x, _: f"${x:g}")


def figure_pareto() -> dict:
    """Figure 7: cost and success rate of each Codex component change, one benchmark and model per panel:
    (a) subagents on TB2 at high effort, (b) on TB-Science at max effort, (c, d) the tool sets on TB2 and TB4 with Sol,
    (e, f) the tool-output variants with Sol and Luna, (g, h) concise descriptions with Sol and Luna."""
    sub, conc, outs, pp = subagent_changes(), concise_changes(), tool_output_changes(), pooled_point_changes()
    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE, 3.6), gridspec_kw={"hspace": 0.45, "wspace": 0.28})
    a, b = sub["tb2-high"], sub["science-max"]
    _panel(axes[0, 0], "(a) TB2, GPT-5.6 Sol", a.control, [("subagents", a.variant, a)], note="High effort",
           ratio=True, broken=False)
    sci_tasks = science_subagent_tasks().index
    _panel(axes[1, 0], "(b) TB-Science, GPT-5.6 Sol", b.control, [("subagents", b.variant, b)],
           refs=[("pi", "o", reference("science", "sol", "pi", sci_tasks))], note="Max effort", ratio=True,
           broken=False, hollow=("subagents", flagged_science_passes()["rate"]))
    codex = toolset_codex_point()  # each tool set sits at this point moved by its combined change, with its interval
    moved = {t: {"cost": codex["cost"] * c.cost, "success": codex["success"] + c.success,
                 "cost_ci": [codex["cost"] * x for x in c.cost_ci],
                 "success_ci": [codex["success"] + x for x in c.success_ci]} for t, c in combined_tool_sets().items()}
    tb2 = TOOL_SET_TASKS["tb2"]
    _panel(axes[0, 1], "(c) TB2, GPT-5.6 Sol", codex, [(t, moved[t], combined_tool_sets()[t]) for t in TOOL_SETS],
           refs=[("pi", "o", reference("tb2", "sol", "pi", tb2))])
    d = [pp[(t, "tb4", "sol")] for t in TOOL_SETS]
    _panel(axes[1, 1], "(d) TB4, GPT-5.6 Sol", d[0].control, [(t, c.variant, c) for t, c in zip(TOOL_SETS, d)],
           refs=[("pi", "o", reference("tb4", "sol", "pi", TOOL_SET_TASKS["tb4"]))])
    for ax, model, letter in ((axes[0, 2], "sol", "e"), (axes[1, 2], "luna", "f")):
        cs = [outs[(v, model)] for v in ("lowfat", "preview", "cap")]
        tasks = sorted(study("control-tool-outputs")["task"].unique())
        _panel(ax, f"({letter}) TB2, {data.MODELS[model]}", cs[0].control,
               [(v, c.variant, c) for v, c in zip(("lowfat", "preview", "cap"), cs)],
               refs=[("pi", "o", reference("tb2", model, "pi", tasks))])
    for ax, model, letter in ((axes[0, 3], "sol", "g"), (axes[1, 3], "luna", "h")):
        c = conc[model]
        _panel(ax, f"({letter}) TB2, {data.MODELS[model]}", c.control, [("concise", c.variant, c)])
    for ax in axes[:, 0]:
        ax.set_ylabel("Success rate (%)")
    fig.supxlabel("Cost per run (USD)", fontsize=7.5, y=0.0)
    headers = (("Subagent delegation", ["subagents"]), ("Tool set", list(TOOL_SETS)),
               ("Tool-output handling", ["lowfat", "preview", "cap"]), ("Tool descriptions", ["concise"]))
    for ax, (title, names) in zip(axes[0], headers):
        ax.text(0, 1.32, title, transform=ax.transAxes, fontsize=8.5, color=style.INK)
        ax.add_artist(Legend(ax, *_variant_handles(names), loc="lower left", bbox_to_anchor=(-0.04, 1.08), ncol=3,
                             handletextpad=0.1, columnspacing=0.5, fontsize=6.5, frameon=False))
    fig.legend(*_reference_handles(("codex", "pi")), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    style.save(fig, "figure07_component_changes")
    return {"subagents": sub, "concise": conc, "tool_outputs": outs, "pooled_point": pp, "toolset_codex": codex}


def _variant_handles(names):
    return ([Line2D([], [], marker=VARIANT[n][2], color=VARIANT[n][1], ls="", ms=7, mec=style.INK, mew=0.6)
             for n in names], [VARIANT[n][0] for n in names])


def _reference_handles(harnesses):
    marker = {"codex": "h", "cc": "s", "pi": "o"}
    handles = [Line2D([], [], marker=marker[h], color=style.HARNESS_COLOR[h], ls="", ms=7) for h in harnesses]
    return handles + [Patch(facecolor="white", edgecolor="#bbbbbb")], \
        [data.HARNESSES[h] for h in harnesses] + ["Keys: change in cost, change in success rate"]


def reference(benchmark: str, model: str, harness: str, tasks) -> dict:
    """A reference point from the end-to-end study (enters no test): success rate and mean cost per run on `tasks`,
    with per-arm 95% task-bootstrap intervals."""
    runs = end_to_end(benchmark, model, harness, tasks)
    runs = runs[runs["cost_usd"].notna()]  # the few runs without a usage record leave both of the point's values
    t = per_task(runs, sorted(runs["task"].unique()))
    return arm_point(t, numpy_draws(len(t), SEED["reference"]))  # draws for the whiskers only


def toolset_codex_point() -> dict:
    """The Codex point of Figure 7 (c): all 13 unmodified Codex runs per task on TB2 with Sol (both tool-set
    studies, the end-to-end study and the shared-control study)."""
    runs = pd.concat([earlier_codex("tb2", "sol"), arm(study("control-shared-tb2"), "codex")])
    tasks = sorted(TOOL_SET_TASKS["tb2"])
    return arm_point(per_task(runs, tasks), numpy_draws(len(tasks), SEED["shared_control"]))


def figure_pareto_more() -> dict:
    """Figure 16: the companion panels of Figure 7: subagents at max effort on TB2 and SWE-bench Lite, and the tool sets
    with GPT-5.6 Luna on TB2 and TB4."""
    sub, pp = subagent_changes(), pooled_point_changes()
    fig, axes = plt.subplots(1, 4, figsize=(style.PAGE, 1.9), gridspec_kw={"wspace": 0.3})
    for ax, key, bench, letter in ((axes[0], "tb2-max", "tb2", "a"), (axes[1], "swe-max", "swe", "b")):
        c = sub[key]
        tasks = sorted(study("control-subagents").query("benchmark == @bench")["task"].unique())
        _panel(ax, f"({letter}) {data.BENCHMARKS[bench]}, GPT-5.6 Sol", c.control, [("subagents", c.variant, c)],
               refs=[(h, m, reference(bench, "sol", h, tasks)) for h, m in (("cc", "s"), ("pi", "o"))],
               note="Max effort", ratio=True, broken=False, title_size=6.8)
    for ax, bench, letter in ((axes[2], "tb2", "c"), (axes[3], "tb4", "d")):
        cs = [pp[(t, bench, "luna")] for t in TOOL_SETS]
        _panel(ax, f"({letter}) {data.BENCHMARKS[bench]}, GPT-5.6 Luna", cs[0].control,
               [(t, c.variant, c) for t, c in zip(TOOL_SETS, cs)],
               refs=[("pi", "o", reference(bench, "luna", "pi", TOOL_SET_TASKS[bench]))], title_size=6.8)
    axes[0].set_ylabel("Success rate (%)")
    fig.supxlabel("Cost per run (USD)", fontsize=7.5, y=-0.12)
    fig.legend(*_reference_handles(("codex", "cc", "pi")), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
    style.save(fig, "figure16_component_changes_more")
    return {"subagents": sub, "pooled_point": pp}


def figure_tool_interface() -> dict:
    """Figure 17: all twelve tool-set comparisons, each variant against its own unmodified Codex runs:
    (a) change in success rate, (b) cost ratio, with 95% task-bootstrap intervals."""
    ts = tool_set_changes()
    color = {"pi4": "#d6287a", "native4": "#0f8fc4"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.PAGE, 3.4), gridspec_kw={"wspace": 0.35})
    labels, y = [], 0
    for bench in ("swe", "tb2", "tb4"):
        for model in MODELS:
            labels.append((y, f"{data.BENCHMARKS[bench]}, {data.MODELS[model]}", True))
            y += 1
            for tool_set in TOOL_SETS:
                c = ts[(tool_set, bench, model)]
                for ax, value, ci in ((left, c.success, c.success_ci), (right, c.cost, c.cost_ci)):
                    ax.barh(y, value, height=0.55, color=color[tool_set], zorder=2)
                    hi = min(ci[1], 1.75) if ax is right else ci[1]  # the cost axis ends at 1.75, a label goes on
                    ax.errorbar(value, y, xerr=[[value - ci[0]], [hi - value]], color=style.INK, capsize=3, lw=1,
                                zorder=3)
                    if ax is right and ci[1] > 1.75:
                        ax.annotate(f"to {ci[1]:.2f}", (1.75, y), xytext=(1.62, y - 0.45), fontsize=6.5)
                labels.append((y, VARIANT[tool_set][0], False))
                y += 1
    for ax in (left, right):
        ax.set_ylim(y - 0.4, -0.6)
        ax.set_yticks([p for p, _, _ in labels])
        ax.set_yticklabels([t for _, t, _ in labels])
        for tick, (_, _, bold) in zip(ax.get_yticklabels(), labels):
            tick.set_fontweight("bold" if bold else "normal")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        style.grid(ax, "x")
    right.set_yticklabels([])
    left.axvline(0, color=style.AXIS, lw=0.8)
    right.axvline(1, color=style.AXIS, lw=0.8, ls="--")
    right.set_xlim(0, 1.8)
    left.set_title("(a) Change in success rate (%)")
    right.set_title("(b) Cost ratio")
    left.set_xlabel("Variant minus its own Codex runs")
    right.set_xlabel("Variant / its own Codex runs")
    fig.legend([Patch(color=color[t]) for t in TOOL_SETS], [VARIANT[t][0] for t in TOOL_SETS], loc="upper center",
               ncol=2, bbox_to_anchor=(0.6, 1.02))
    style.save(fig, "figure17_tool_sets")
    return ts


def figure_compaction_frequency() -> pd.DataFrame:
    """Figure 19: how often the main agent compacts in the end-to-end study: (a) TB4, every run with
    call records, (b) TB-Science, one run per task; share of runs that compact and compactions per run."""
    f = compaction_frequency()
    fig = plt.figure(figsize=(style.PAGE, 4.6))
    outer = fig.add_gridspec(2, 1, hspace=0.45)
    for k, (bench, letter) in enumerate((("tb4", "a"), ("science", "b"))):
        models = [m for m in data.MODELS if (bench, m) in f.index.droplevel(2)]
        inner = outer[k].subgridspec(2, 1, hspace=0.15)
        for row, (column, label, digits) in enumerate((("share", "Runs that\ncompact (%)", 0),
                                                        ("per_run", "Compactions\nper run", 1))):
            ax = fig.add_subplot(inner[row])
            for j, h in enumerate(data.MAIN_HARNESSES):
                xs = np.arange(len(models)) + (j - 1) * 0.27
                vals = [f.loc[(bench, m, h), column] for m in models]
                ax.bar(xs, vals, width=0.25, color=style.HARNESS_COLOR[h], label=data.HARNESSES[h], zorder=2)
                for x, v in zip(xs, vals):
                    ax.text(x, v, _bar_label(v, digits), ha="center", va="bottom", fontsize=6)
            ax.set_xlim(-0.6, 7.6)
            ax.set_ylim(0, 110 if column == "share" else 6.5)
            ax.set_ylabel(label)
            style.grid(ax)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([("Claude\n" if m in data.CLAUDE else "")
                                + data.MODELS[m].replace("GPT-5.6 ", "GPT-5.6\n") for m in models] if row else [])
            if row == 0:
                ax.set_title(f"({letter}) {data.BENCHMARKS[bench]}", loc="left", fontweight="normal")
    fig.axes[2].legend(*fig.axes[0].get_legend_handles_labels(), loc="upper right")  # right of TB-Science's last model
    style.save(fig, "figure19_compaction_frequency")
    return f


def _bar_label(v: float, digits: int) -> str:
    if v == 0:
        return "0"
    if digits and v < 0.05:
        return "<.1"
    return f"{v:.{digits}f}"


def figure_compaction_ablation() -> dict:
    """Figure 18: each setting's change from Claude Code's default threshold (167K tokens): the success rate (change in
    percent), cost and wall time (multiples of the default). Right is better in every panel, so cost and wall time are
    drawn as minus the ratio, and the ticks print the ratio. The black line marks the default; dark bars with bold
    values and * mark statistically detectable changes. Table 34 gives the 95% intervals."""
    ch = compaction_changes()
    order = ("A64", "A100", "Ainf")
    rows = {"A64": "At 64.8K", "A100": "At 100.8K", "Ainf": "Never\n(1M window)"}
    panels = (  # title, unit, value drawn (right is better), the default's value, printed value, p, ticks
        ("(a) Success rate", "change (%)", lambda c: c.success, 0.0,
         lambda c: fmt(c.success, 1, True).replace("-", "−"), lambda c: c.success_p, (-20, 0)),
        ("(b) Cost", "× default", lambda c: -c.cost, -1.0, lambda c: f"{c.cost:.2f}×", lambda c: c.cost_p, (-2, -1)),
        ("(c) Wall time", "× default", lambda c: -c.wall, -1.0, lambda c: f"{c.wall:.2f}×", lambda c: c.wall_p,
         (-2, -1)))
    fig, axes = plt.subplots(1, 3, figsize=(style.COLUMN, 1.45), gridspec_kw={"wspace": 0.12})
    for ax, (title, unit, value, ref, text, p, ticks) in zip(axes, panels):
        us = [value(ch[s]) for s in order]
        lo, hi = min(us + [ref]), max(us + [ref])
        ax.set_xlim(lo - 0.75 * (hi - lo), hi + 0.08 * (hi - lo))  # room for the values left of the bars
        for y, (setting, u) in enumerate(zip(order, us)):
            c = ch[setting]
            dark = p(c) < stats.ALPHA
            ax.barh(y, u - ref, left=ref, height=0.58, color=SETTING_COLOR[setting], alpha=1 if dark else 0.4, lw=0,
                    zorder=2)
            ax.annotate(text(c) + ("*" if dark else ""), (min(u, ref), y), xytext=(-2, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.5, fontweight="bold" if dark else "normal",
                        color=style.INK, zorder=5)
        ax.axvline(ref, color=style.INK, lw=1.0, zorder=4)
        ax.set_xticks(ticks)
        ratio = ref != 0
        ax.xaxis.set_major_formatter(lambda u, _, ratio=ratio: f"{-u:g}×" if ratio else
                                     ("0" if u == 0 else f"{u:+g}".replace("-", "−")))
        ax.set_ylim(len(order) - 0.42, -0.62)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        style.grid(ax, "x")
        ax.text(0, 1.2, title, transform=ax.transAxes, fontsize=7, fontweight="bold", color=style.INK)
        ax.text(0, 1.04, unit, transform=ax.transAxes, fontsize=6.5, color=style.TEXT)
        ax.text(0, -0.24, "← worse", transform=ax.transAxes, fontsize=6, color=style.TEXT, va="top")
        ax.text(1, -0.24, "better →", transform=ax.transAxes, fontsize=6, color=style.TEXT, va="top", ha="right")
        ax.set_yticks(range(len(order)) if ax is axes[0] else [])
    axes[0].set_yticklabels([rows[s] for s in order])
    axes[0].text(-0.75, 1.2, "Compacts", transform=axes[0].transAxes, fontsize=7, fontweight="bold", color=style.INK)
    style.save(fig, "figure18_compaction_threshold")
    return ch


def figure_compaction_context() -> dict:
    """Figure 20: the main agent's context at each model call in the median-cost run of each setting on
    the TB4 task sglang-qwen-burst (with two runs, the costlier). Each drop is a compaction; dashed: the threshold."""
    runs = compaction_runs()
    task = runs[runs["task"] == "sglang-qwen-burst"]
    fig, axes = plt.subplots(4, 1, figsize=(style.COLUMN, 3.3), sharex=True, gridspec_kw={"hspace": 0.75})
    out = {}
    names = {"A64": "At 64.8K", "A100": "At 100.8K", "stock": "Default (167K)", "Ainf": "Never (1M window)"}
    for ax, setting in zip(axes, ("A64", "A100", "stock", "Ainf")):
        s = task[task["setting"] == setting].sort_values("cost_usd")
        run = s.iloc[len(s) // 2]
        context = main_agent_context(run["run_key"])
        out[setting] = {"calls": len(context), "compactions": int(run["compactions"]), "passed": bool(run["score"]),
                        "cost": float(run["cost_usd"]), "peak": max(context)}
        color = SETTING_COLOR[setting]
        ax.plot(range(len(context)), context, color=color, lw=0.9)
        ax.fill_between(range(len(context)), context, color=color, alpha=0.12, lw=0)
        if setting != "Ainf":
            ax.axhline(THRESHOLD[setting], color=style.INK, ls="--", lw=0.8)
        ax.set_ylim(0, 1.1 * max(max(context), THRESHOLD[setting] if setting != "Ainf" else 0))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_formatter(lambda y, _: f"{y / 1000:.0f}K" if y else "0")
        ax.set_title(f"{names[setting]}: {len(context)} calls, {int(run['compactions'])} compactions, "
                     f"{'passed' if run['score'] else 'failed'}, ${run['cost_usd']:.2f}", loc="left",
                     fontweight="normal", fontsize=7)
        style.grid(ax)
    axes[-1].set_xlabel("Model call of the main agent")
    fig.supylabel("Context (tokens)", fontsize=7.5, x=-0.04)
    style.save(fig, "figure20_context_per_call")
    return out
