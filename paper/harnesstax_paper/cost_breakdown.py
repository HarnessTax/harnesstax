"""Section 6 (RQ3: where does the harness's extra cost come from?), Appendix B.2 (the cost breakdown across models and
components) and Appendix C (per-call cost accounting): Figures 5, 6 and 12-15, Tables 24-30.

Everything here reads the per-call records of the end-to-end study on SWE-bench Lite, TB2 and TB4 (`percall/` in the
release): the 5,824 runs whose call costs add up to their recorded usage. Each call carries its tokens and cost, its
input split by part, and its role. The paper groups the parts:

- the prefix, sent before the model acts: tool definitions, instructions (the system prompt and text the harness adds),
  the task, and "instructions or tools, not separated" where a session log does not separate the two;
- the accumulated context, which grows as the run proceeds: tool outputs, the model's earlier responses (text, tool-call
  arguments and reasoning) and compaction input;
- the output, which the model generates, including reasoning.

A pair's mean is over its runs with per-call records: 90 runs per pair on SWE-bench Lite and TB2, one run per task on
TB4. The two subagent tables also read Claude Code's own records in the run archives (`traces/`).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import statistics
from collections import Counter, defaultdict
from functools import cache

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from . import data, style

# The per-call records' input parts, grouped as the paper names them.
PARTS = {
    "tool_defs": ("tool_defs",),
    "instructions": ("system", "harness_ctx"),
    "task": ("task",),
    "unseparated": ("scaffold",),
    "tool_outputs": ("tool_output",),
    "responses": ("asst_text", "asst_tool_call", "asst_reasoning"),
    "compaction": ("compaction_input",),
}
PREFIX = ("tool_defs", "instructions", "task", "unseparated")
ACCUMULATED = ("tool_outputs", "responses", "compaction")
PART_LABEL = {
    "tool_defs": "Tool definitions", "instructions": "Instructions", "task": "Task",
    "unseparated": "Instructions or tools, not separated", "tool_outputs": "Tool outputs",
    "responses": "Model's earlier responses", "compaction": "Compaction calls",
    "output": "Generated tokens, incl. reasoning", "prefix": "Instructions and tool definitions",
}
PART_COLOR = {
    "tool_defs": "#2b4f8e", "instructions": "#4f86d9", "task": "#a9c6ef", "unseparated": "#4f86d9",
    "prefix": "#4f86d9", "tool_outputs": "#dda15a", "responses": "#f3e6ad", "compaction": "#e9c46a",
    "output": "#4e9b8f",
}
HATCHED = {"unseparated", "compaction", "prefix"}
DARK_PARTS = {"tool_defs", "instructions", "unseparated", "prefix", "output"}  # white labels on these

# Tool families of the tool-output cost (Appendix B.2.7). Codex's code-execution tool `exec` counts as a shell.
SHELL_TOOLS = {"Bash", "bash", "exec_command", "write_stdin", "exec", "wait", "sed", "TaskOutput", "TaskStop",
               "Monitor"}
READ_TOOLS = {"Read", "read", "view_image"}
EDIT_TOOLS = {"Edit", "Write", "edit", "write", "apply_patch"}

# Rows of Table 26 (never-called tools): each row group's category, and its tools.
UNUSED_ROWS = {
    "cc": [
        ("Multi-agent workflows", ["Workflow"]),
        ("Design-system sync", ["DesignSync"]),
        ("Scheduled jobs", ["CronCreate", "CronDelete", "CronList"]),
        ("Loop wake-ups", ["ScheduleWakeup"]),
        ("Git worktrees", ["EnterWorktree", "ExitWorktree"]),
        ("Code-review findings", ["ReportFindings"]),
        ("Notebooks", ["NotebookEdit"]),
        ("Task tracking", ["TaskCreate", "TaskGet", "TaskList", "TaskUpdate"]),
        ("Background tasks", ["TaskOutput", "TaskStop"]),
        ("Subagents, messages", ["Agent", "SendMessage", "ListAgents"]),
        ("Skills", ["Skill"]),
        ("Notifications", ["PushNotification"]),
        ("File writes", ["Write"]),
        ("File reads", ["Read"]),
    ],
    "codex": [
        # Codex's subagent tools sit in the namespace multi_agent_v1, which some requests declare as one definition.
        ("Subagents", ["multi_agent_v1__spawn_agent", "multi_agent_v1__send_input", "multi_agent_v1__wait_agent",
                       "multi_agent_v1__close_agent", "multi_agent_v1__resume_agent", "collaboration",
                       "multi_agent_v1"]),
        ("Goals", ["create_goal", "get_goal", "update_goal"]),
        ("Questions to the user", ["request_user_input"]),
        ("Plans", ["update_plan"]),
        ("Image viewing", ["view_image"]),
    ],
}
# Codex's subagent functions live in the namespace multi_agent_v1. Some records declare the namespace as one
# definition, others one definition per function, while a call always names the bare function (spawn_agent). A call to
# one of these functions therefore calls the namespace and its namespaced function too.
NAMESPACES = {"multi_agent_v1": ("spawn_agent", "send_input", "wait_agent", "close_agent", "resume_agent")}


# ------------------------------------------------------------------------------------------------------------ records


@cache
def _read() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One pass over the per-call records: a table of calls, and a table of (run, tool) use."""
    included = set(data.percall_runs().query("included == 1").run_key)
    rows, tools = [], []
    for bench in ("swe", "tb2", "tb4"):
        for run in data.percall_calls(bench):
            if run["run_key"] not in included:
                continue
            head = {k: run[k] for k in ("run_key", "harness", "model", "task", "replicate")}
            head.update(benchmark=bench, format=run.get("format"))
            per_tool = defaultdict(lambda: {"declared": False, "def_cost": 0.0, "first_def_tok": 0.0, "called": False,
                                            "out_cost": 0.0, "out_cost_main": 0.0})
            first_main = min((c["idx"] for c in run["calls"] if c["role"] == "main" and c["P"] > 0), default=None)
            has_split = False
            for c in run["calls"]:
                row = dict(head, idx=c["idx"], thread=c["thread"], role=c["role"], P=c["P"], O=c["O"], cr=c["cr"],
                           in_cost=c["in_cost"], out_cost=c["out_cost"], reason_out=c["reason_out"],
                           flags=",".join(c["flags"] or []), tok_reasoning=c["tok"]["asst_reasoning"])
                for group, keys in PARTS.items():
                    row["cost_" + group] = sum(c["cost"][k] for k in keys)
                    row["tok_" + group] = sum(c["tok"][k] for k in keys)
                    row["new_" + group] = sum(c["new_tok"][k] for k in keys)
                split = c["gen_split"] or {}
                row["gen_reasoning"] = split.get("reasoning") or 0.0
                row["gen_total"] = sum(v for v in split.values() if isinstance(v, (int, float)))
                rows.append(row)
                for key, (tok, cost) in (c.get("tool_in") or {}).items():
                    kind, name = key.split(":", 1)
                    if kind == "d":
                        per_tool[name]["declared"] = True
                        per_tool[name]["def_cost"] += cost
                        if c["idx"] == first_main:
                            per_tool[name]["first_def_tok"] += tok
                            has_split = True
                    else:
                        per_tool[name]["called"] = True
                        if kind == "o":
                            per_tool[name]["out_cost"] += cost
                            per_tool[name]["out_cost_main"] += cost if c["role"] == "main" else 0.0
                for key in split:
                    if key.startswith("tool:"):
                        per_tool[key[5:]]["called"] = True
            for namespace, functions in NAMESPACES.items():
                for function in functions:
                    if per_tool.get(function, {}).get("called"):
                        per_tool[namespace]["called"] = per_tool[f"{namespace}__{function}"]["called"] = True
            tools += [dict(head, tool=name, has_split=has_split, **use) for name, use in per_tool.items()]
    df = pd.DataFrame(rows)
    df["cost"] = df.in_cost + df.out_cost
    return df, pd.DataFrame(tools)


def calls(benchmark: str | None = None) -> pd.DataFrame:
    """Every model call of the end-to-end runs whose call costs add up to their recorded usage."""
    df = _read()[0]
    return df if benchmark is None else df[df.benchmark == benchmark]


def tool_use(benchmark: str) -> pd.DataFrame:
    """Per run and tool: whether the run declares it, the definition's cost over all calls, its tokens in the first
    main-agent call with recorded input, whether any call of the run calls the tool, and the cost of its re-sent
    outputs. `has_split`: that first call carries the definitions tool by tool (stored requests do; most session logs
    do not)."""
    df = _read()[1]
    return df[df.benchmark == benchmark]


def _per_run(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Each pair's mean per run of summed call columns, indexed by (model, harness)."""
    g = df.groupby(["model", "harness"])
    out = g[list(columns)].sum().div(g.run_key.nunique(), axis=0)
    out["runs"] = g.run_key.nunique()
    return out


# ---------------------------------------------------------------------------------------------- turns, calls, cost


@cache
def steps(benchmark: str) -> pd.DataFrame:
    """Per pair: runs, main-agent turns, model calls by role and mean cost per run, and input tokens per call."""
    df = calls(benchmark).copy()
    for role in ("main", "subagent", "aux", "compaction"):
        df[role] = df.role == role
    df["calls"] = 1
    df["P_main"] = df.P.where(df.role == "main", 0)
    df["O_main"] = df.O.where(df.role == "main", 0)
    out = _per_run(df, ["main", "subagent", "aux", "compaction", "calls", "cost", "in_cost", "P", "P_main", "O_main"])
    out["turns"] = out["main"]
    out["cost_per_call"] = out.cost / out.calls
    out["input_per_call"] = out.P / out.calls
    out["input_per_main_call"] = out.P_main / out.main
    out["output_per_turn"] = out.O_main / out.main
    return out


def ratio_to_pi(table: pd.DataFrame, column: str, model: str, harness: str = "cc") -> float:
    return table.loc[(model, harness), column] / table.loc[(model, "pi"), column]


def _shade(color: str, toward: str, amount: float) -> tuple:
    a, b = np.array(mcolors.to_rgb(color)), np.array(mcolors.to_rgb(toward))
    return tuple(a + (b - a) * amount)


ROLE_SHADE = {"main": ("white", 0.0), "subagent": ("white", 0.45), "aux": ("black", 0.6), "compaction": ("white", 0.8)}


def _role_color(harness: str, role: str) -> tuple:
    toward, amount = ROLE_SHADE[role]
    return _shade(style.HARNESS_COLOR[harness], toward, amount)


def _bracket(ax, y_top: float, y_bottom: float, x: float, text: str) -> None:
    """The paper's ratio bracket: a vertical line beside two bars, with the ratio above it."""
    dx = ax.get_xlim()[1] * 0.03
    ax.plot([x, x + dx, x + dx, x], [y_top, y_top, y_bottom, y_bottom], color=style.INK, lw=1.0, clip_on=False)
    ax.text(x + dx, y_top - 0.5, text, ha="center", va="bottom", fontsize=9, fontweight="bold", color=style.INK)


def _char_width(ax) -> float:
    """The width of one 6.5-point label character, in the axis's data units."""
    inches = ax.get_position().width * ax.figure.get_figwidth()
    return 0.046 / inches * ax.get_xlim()[1]


def _bar_label(ax, end: float, y: float, text: str, start: float = 0.0, min_width: float = 0.1) -> float:
    """Label a bar segment inside when it is wide enough, else right of `end`; returns where the label ends."""
    lim, char = ax.get_xlim()[1], _char_width(ax)
    if end - start >= max(min_width * lim, (len(text) + 1) * char):
        ax.text((start + end) / 2, y, text, ha="center", va="center", fontsize=6.5, color="white", zorder=3)
        return end
    ax.text(end + 0.02 * lim, y, text, ha="left", va="center", fontsize=6.5, color=style.INK, zorder=3)
    return end + 0.02 * lim + len(text) * char


def _fmt_count(v: float) -> str:
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def _draw_steps(axes, table: pd.DataFrame, groups, brackets: dict, cost_digits: int = 2) -> None:
    """Draw groups of three bars (Claude Code, Codex, Pi) on the turns, calls-by-role and cost axes. `brackets` maps
    a model to the columns ('turns', 'cost') whose Claude Code / Pi ratio gets a bracket."""
    ax_turns, ax_calls, ax_cost = axes
    models = [m for _, m in groups]
    rows = [(title, model, h) for title, model in groups for h in (None,) + data.MAIN_HARNESSES]
    roles = ["main", "subagent", "aux", "compaction"]
    limits = {ax_turns: table.loc[models, "turns"].max() * 1.35,
              ax_calls: table.loc[models, roles].sum(axis=1).max() * 1.12,
              ax_cost: table.loc[models, "cost"].max() * 1.35}
    for ax, lim in limits.items():
        ax.set_xlim(0, lim)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        style.grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.set_yticks([y for y, row in enumerate(rows) if row[2]])
        ax.set_yticklabels([data.HARNESSES[h] for _, _, h in rows if h] if ax is ax_turns else [])
    label_end = {}
    for y, (title, model, h) in enumerate(rows):
        if h is None:
            ax_turns.annotate(title, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-68, 0),
                              textcoords="offset points", ha="left", va="center", fontweight="bold", color=style.INK)
            continue
        r = table.loc[(model, h)]
        color = style.HARNESS_COLOR[h]
        ax_turns.barh(y, r.turns, color=color, height=0.72, zorder=2)
        label_end[(ax_turns, y)] = _bar_label(ax_turns, r.turns, y, _fmt_count(r.turns))
        left = 0.0
        for role in roles:
            if r[role] > 0:
                ax_calls.barh(y, r[role], left=left, color=_role_color(h, role), height=0.72, zorder=2,
                              edgecolor=color if role == "compaction" else "none", linewidth=0.5)
                left += r[role]
        main_end = _bar_label(ax_calls, r.main, y, _fmt_count(r.main), min_width=0.07)
        if r.subagent > 0:
            sub = _fmt_count(r.subagent)
            if r.subagent >= 0.15 * limits[ax_calls]:
                ax_calls.text(r.main + r.subagent / 2, y, sub, ha="center", va="center", fontsize=6.5, color=style.INK)
            else:
                ax_calls.text(max(left, main_end) + 0.02 * limits[ax_calls], y, sub, ha="left", va="center",
                              fontsize=6.5, color=style.INK)
        ax_cost.barh(y, r.cost, color=color, height=0.72, zorder=2)
        label_end[(ax_cost, y)] = _bar_label(ax_cost, r.cost, y, f"${r.cost:.{cost_digits}f}", min_width=0.5)
    for title, model in groups:
        y0 = rows.index((title, model, "cc"))
        for column in brackets.get(model, ()):
            ax = ax_turns if column == "turns" else ax_cost
            x = max(label_end[(ax, y)] for y in (y0, y0 + 1, y0 + 2)) + 0.02 * ax.get_xlim()[1]
            _bracket(ax, y0, y0 + 2, x, f"{ratio_to_pi(table, column, model):.1f}×")
    ax_cost.xaxis.set_major_formatter(lambda v, _: f"${v:g}")


def _role_legend(fig, compaction: bool) -> None:
    roles = ["main", "subagent", "aux"] + (["compaction"] if compaction else [])
    names = {"main": "Main", "subagent": "Subagent", "aux": "Auxiliary", "compaction": "Compaction"}
    handles = [Patch(facecolor=_role_color("cc", r), edgecolor=style.HARNESS_COLOR["cc"] if r == "compaction"
                     else "none", label=names[r]) for r in roles]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.955), ncol=len(roles), handlelength=1.4,
               columnspacing=1.0)


def _steps_figure(blocks, brackets: dict, height: float, compaction: bool, cost_digits=None):
    """One figure of turns, calls by role and cost; `blocks` are (table, groups) drawn with their own scales."""
    sizes = [len(groups) for _, groups in blocks]
    fig, axes = plt.subplots(len(blocks), 3, figsize=(style.COLUMN, height), squeeze=False,
                             gridspec_kw={"height_ratios": sizes, "wspace": 0.18, "hspace": 0.32})
    fig.subplots_adjust(top=0.9)
    for i, (table, groups) in enumerate(blocks):
        _draw_steps(axes[i], table, groups, brackets, (cost_digits or [2] * len(blocks))[i])
    for j, (title, xlabel) in enumerate(zip(("(a) Turns", "(b) Calls by role", "(c) Cost"),
                                            ("Turns per run", "Model calls per run", "USD per run"))):
        axes[0][j].set_title(title, pad=4)
        axes[-1][j].set_xlabel(xlabel)
    _role_legend(fig, compaction)
    return fig


def figure_steps_main() -> pd.DataFrame:
    """Figure 5: turns, calls by role and cost per run for Fable 5 and GPT-5.6 Sol on TB4 and GPT-5.6 Luna on
    SWE-bench Lite; Claude Code takes 1.3-2.1x Pi's turns but costs 2.1-6.1x as much."""
    tb4, swe = steps("tb4"), steps("swe")
    blocks = [(tb4, [("Fable 5 (TB4)", "fable"), ("GPT-5.6 Sol (TB4)", "sol")]),
              (swe, [("GPT-5.6 Luna (SWE-bench Lite)", "luna")])]
    brackets = {"fable": ("turns", "cost"), "sol": ("cost",), "luna": ("cost",)}
    fig = _steps_figure(blocks, brackets, height=3.6, compaction=True, cost_digits=[2, 3])
    style.save(fig, "figure05_turns_calls_cost")
    return pd.concat({"tb4": tb4.loc[["fable", "sol"]], "swe": swe.loc[["luna"]]})


def figure_steps_full_tb4() -> pd.DataFrame:
    """Figure 12: turns, calls by role and cost per run for all eight models on TB4."""
    tb4 = steps("tb4")
    groups = [(data.MODELS[m], m) for m in data.MODELS]
    fig = _steps_figure([(tb4, groups)], {"fable": ("turns", "cost")}, height=5.6, compaction=True)
    style.save(fig, "figure12_turns_calls_cost_tb4")
    return tb4


def figure_steps_swe_tb2() -> pd.DataFrame:
    """Figure 13: turns, calls by role and cost per run for all eight models on SWE-bench Lite and TB2, one file each
    (the paper sets the two side by side, with the benchmark's name above each)."""
    groups = [(data.MODELS[m], m) for m in data.MODELS]
    for bench in ("swe", "tb2"):
        fig = _steps_figure([(steps(bench), groups)], {"fable": ("turns", "cost")}, height=5.6, compaction=False)
        style.save(fig, f"figure13_turns_calls_cost_{bench}")
    return pd.concat({b: steps(b) for b in ("swe", "tb2")})


# ------------------------------------------------------------------------------------------------- cost by part


@cache
def first_call(benchmark: str) -> pd.DataFrame:
    """Per pair: mean input tokens of each run's first main-agent call, by prefix part."""
    df = calls(benchmark)
    first = df[df.role == "main"].sort_values("idx").groupby("run_key").head(1)
    out = first.groupby(["model", "harness"])[["P"] + [f"tok_{p}" for p in PREFIX]].mean()
    return out.rename(columns=lambda c: c.removeprefix("tok_"))


@cache
def cost_by_part(benchmark: str) -> pd.DataFrame:
    """Per pair: mean cost per run of each input part and of the output, and their total."""
    df = calls(benchmark).rename(columns={"out_cost": "cost_output"})
    out = _per_run(df, [f"cost_{p}" for p in PARTS] + ["cost_output"]).rename(columns=lambda c: c.removeprefix("cost_"))
    out["total"] = out[list(PARTS) + ["output"]].sum(axis=1)
    return out


def _stack(ax, y: float, parts, values, labels=None, label_min=0.15, min_width=0.0, total=None) -> None:
    """One horizontal stacked bar. `labels` maps a part to its text, drawn when the part is at least `label_min` of
    the bar and `min_width` wide in data units; hatched parts get no label."""
    total = total if total is not None else sum(values)
    left = 0.0
    for part, v in zip(parts, values):
        if v <= 0:
            continue
        ax.barh(y, v, left=left, height=0.72, color=PART_COLOR[part], zorder=2, linewidth=0,
                hatch="////" if part in HATCHED else None, edgecolor="white")
        if labels and part in labels and (part == "prefix" or part not in HATCHED) and v >= max(label_min * total,
                                                                                              min_width):
            box = dict(facecolor=PART_COLOR[part], edgecolor="none", pad=0.5) if part in HATCHED else None
            ax.text(left + v / 2, y, labels[part], ha="center", va="center", fontsize=6.5, zorder=3, bbox=box,
                    color="white" if part in DARK_PARTS else style.INK)
        left += v


def _part_legend(fig, rows) -> None:
    """The legend of parts above the panels, in three rows: prefix, accumulated context, output."""
    titles = ("Prefix (every call)", "Accumulated context (re-sent)", "Output (new)")
    height = fig.get_figheight()
    for i, (title, parts) in enumerate(zip(titles, rows)):
        y = fig.subplotpars.top + (0.55 - 0.16 * i) / height
        fig.text(0.01, y, title, fontweight="bold", va="center", fontsize=7, color=style.INK)
        handles = [Patch(facecolor=PART_COLOR[p], hatch="////" if p in HATCHED else None, edgecolor="white",
                         label=PART_LABEL[p]) for p in parts]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.25, y), ncol=len(handles),
                   handlelength=2.2, columnspacing=1.2, borderaxespad=0)


def _rows_axes(axes, rows) -> None:
    """Shared y layout of the per-pair panels: one header row per model, then its three harnesses."""
    for ax in axes:
        ax.set_ylim(len(rows) - 0.4, -0.6)
        style.grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.set_yticks([y for y, (_, h) in enumerate(rows) if h])
        ax.set_yticklabels([])
    axes[0].set_yticklabels([data.HARNESSES[h] for _, h in rows if h])
    for y, (m, h) in enumerate(rows):
        if h is None:
            axes[0].text(0, y, data.MODELS[m], fontweight="bold", va="center", ha="left", color=style.INK)


COST_PARTS = ("tool_defs", "unseparated", "instructions", "task") + ACCUMULATED + ("output",)
FIRST_PARTS = ("tool_defs", "unseparated", "instructions", "task")


def _context_figure(models, height: float, cost_labels: bool):
    first, cost = first_call("tb4"), cost_by_part("tb4")
    rows = [(m, h) for m in models for h in (None,) + data.MAIN_HARNESSES]
    fig, axes = plt.subplots(1, 3, figsize=(style.PAGE, height), gridspec_kw={"wspace": 0.12})
    fig.subplots_adjust(top=1 - 0.75 / height)
    _rows_axes(axes, rows)
    xlim = first.loc[list(models), "P"].max() * 1.08
    axes[0].set_xlim(0, xlim)
    for y, (m, h) in enumerate(rows):
        if h is None:
            continue
        f, c = first.loc[(m, h)], cost.loc[(m, h)]
        _stack(axes[0], y, FIRST_PARTS, [f[p] for p in FIRST_PARTS],
               labels={p: f"{f[p] / f.P:.0%}" for p in FIRST_PARTS}, min_width=0.125 * xlim, total=f.P)
        values = [c[p] for p in COST_PARTS]
        # Dollar labels in the main figure, on parts wide enough to hold one.
        _stack(axes[1], y, COST_PARTS, values, labels={p: f"${c[p]:.2f}" for p in COST_PARTS} if cost_labels
               else None, label_min=0, min_width=3.5)
        _stack(axes[2], y, COST_PARTS, [v / c.total for v in values],
               labels={p: f"{c[p] / c.total:.0%}" for p in COST_PARTS}, total=1.0)
        if not cost_labels:
            axes[2].text(1.02, y, f"${c.total:.2f}", va="center", fontsize=6.5, color=style.INK)
    axes[0].xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    axes[1].xaxis.set_major_formatter(lambda v, _: f"${v:g}")
    axes[2].set_xlim(0, 1)
    axes[2].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_xlabel("(a) Input tokens of the first call")
    axes[1].set_xlabel("(b) Token cost per run (USD)")
    axes[2].set_xlabel("(c) Share of token cost per run" + ("" if cost_labels else " (mean cost at right)"))
    _part_legend(fig, [("tool_defs", "instructions", "task", "unseparated"), ACCUMULATED, ("output",)])
    return fig


def _context_values(models) -> pd.DataFrame:
    first = first_call("tb4").loc[list(models)].add_prefix("first_")
    cost = cost_by_part("tb4").loc[list(models)]
    return first.join(cost)


def figure_context_main() -> pd.DataFrame:
    """Figure 6: the first call's input and the cost of a TB4 run by part, for Fable 5 and GPT-5.6 Sol; Claude Code's
    first call is mostly tool definitions, yet accumulated context and output make up most of the cost."""
    fig = _context_figure(("fable", "sol"), height=2.3, cost_labels=True)
    style.save(fig, "figure06_cost_by_part")
    return _context_values(("fable", "sol"))


def figure_context_full() -> pd.DataFrame:
    """Figure 14: the first call's input and the cost of a TB4 run by part, for all eight models."""
    fig = _context_figure(data.MODELS, height=7.0, cost_labels=False)
    style.save(fig, "figure14_cost_by_part_all_models")
    return _context_values(data.MODELS)


@cache
def exposure(benchmark: str) -> pd.Series:
    """Per pair: how many times each tool-output token is sent to the model, counting the first time."""
    g = calls(benchmark).groupby(["model", "harness"])
    return g.tok_tool_outputs.sum() / g.new_tool_outputs.sum()


SWE_PARTS = ("prefix", "task", "tool_outputs", "responses", "output")


def swe_shares() -> pd.DataFrame:
    """Per pair on SWE-bench Lite: shares of the cost per run, and of the main-agent calls' input, by part."""
    cost = cost_by_part("swe")
    df = calls("swe")
    main = df[df.role == "main"].groupby(["model", "harness"])[[f"tok_{p}" for p in PARTS]].sum()
    main = main.rename(columns=lambda c: c.removeprefix("tok_"))
    out = {}
    for name, t in (("cost", cost), ("input", main)):
        parts = pd.DataFrame({"prefix": t.tool_defs + t.instructions + t.unseparated, "task": t.task,
                              "tool_outputs": t.tool_outputs, "responses": t.responses + t.compaction,
                              "output": t.output if name == "cost" else 0.0})
        out[name] = parts.div(parts.sum(axis=1), axis=0)
    return pd.concat(out, axis=1)


def figure_swe_full() -> pd.DataFrame:
    """Figure 15: calls, cost per call, cost shares, main-agent input shares and tool-output exposure for all 24 pairs
    on SWE-bench Lite."""
    st, shares, times = steps("swe"), swe_shares(), exposure("swe")
    rows = [(m, h) for m in data.MODELS for h in (None,) + data.MAIN_HARNESSES]
    fig, axes = plt.subplots(1, 5, figsize=(style.PAGE, 6.6),
                             gridspec_kw={"width_ratios": [1, 1, 1.5, 1.5, 0.9], "wspace": 0.4})
    fig.subplots_adjust(top=1 - 0.75 / 6.6)
    _rows_axes(axes, rows)
    axes[0].set_xlim(0, 110)
    axes[1].set_xlim(0, 11)
    axes[4].set_xlim(0, 45)
    for y, (m, h) in enumerate(rows):
        if h is None:
            continue
        r, color = st.loc[(m, h)], style.HARNESS_COLOR[h]
        axes[0].barh(y, r.calls, color=color, height=0.72, zorder=2)
        _bar_label(axes[0], r.calls, y, f"{r.calls:.0f}", min_width=2)
        cents = 100 * r.cost_per_call
        axes[1].barh(y, cents, color=color, height=0.72, zorder=2)
        _bar_label(axes[1], cents, y, f"{cents:.2f}¢" if cents < 1 else f"{cents:.1f}¢", min_width=2)
        for ax, kind, right in ((axes[2], "cost", f"${r.cost:.2f}"),
                                (axes[3], "input", f"{r.input_per_main_call / 1000:.1f}K")):
            v = [shares.loc[(m, h), (kind, p)] for p in SWE_PARTS]
            _stack(ax, y, SWE_PARTS, v, labels={p: f"{x:.0%}" for p, x in zip(SWE_PARTS, v)}, total=1.0)
            ax.text(1.03, y, right, va="center", fontsize=6.5, color=style.INK, clip_on=False)
        axes[4].barh(y, times.loc[(m, h)], color=PART_COLOR["tool_outputs"], height=0.72, zorder=2)
        axes[4].text(times.loc[(m, h)] / 2, y, f"{times.loc[(m, h)]:.1f}", ha="center", va="center", fontsize=6.5)
    for ax in axes[2:4]:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for ax, title, xlabel in zip(axes, ("(a) Calls and cost per call", "", "(b) Cost shares", "(c) Main-agent input",
                                        "(d) Times sent"),
                                 ("Calls per run", "Cost per call (¢)", "Share of cost per run",
                                  "Share of input per call", "Per tool-output token")):
        ax.set_title(title, loc="left", pad=4)
        ax.set_xlabel(xlabel)
    fig.text(0.01, 0.02, "In (d), the count includes the first time each tool output is sent.", fontsize=6.5)
    _part_legend(fig, [("prefix", "task"), ("tool_outputs", "responses"), ("output",)])
    style.save(fig, "figure15_swe_calls_and_cost")
    flat = shares.set_axis([f"{kind}_{part}" for kind, part in shares.columns], axis=1)
    out = st[["calls", "cost_per_call", "cost", "input_per_main_call"]].join(flat)
    return out.join(times.rename("exposure"))


# --------------------------------------------------------------------------------- the extra cost of one harness


GAP_PARTS = {
    "tool_defs": ("tool_defs",),
    "other_prefix": ("instructions", "unseparated"),
    "tool_outputs": ("tool_outputs",),
    "responses": ("responses",),
    "output": ("output",),
}


def _gap_shares(a: pd.Series, b: pd.Series) -> dict:
    """Each part's share of the extra cost of `a` over `b`; the task and compaction input are the small remainder."""
    gap = a.total - b.total
    return {k: sum(a[p] - b[p] for p in parts) / gap for k, parts in GAP_PARTS.items()}


@cache
def gap() -> pd.DataFrame:
    """Per benchmark, model and harness: the extra cost per run over Pi, the cost ratio, and each part's share."""
    rows = []
    for bench in ("swe", "tb4"):
        cost = cost_by_part(bench)
        for m in data.MODELS:
            for h in ("cc", "codex"):
                a, b = cost.loc[(m, h)], cost.loc[(m, "pi")]
                rows.append({"benchmark": bench, "model": m, "harness": h, "extra": a.total - b.total,
                             "ratio": a.total / b.total, **_gap_shares(a, b)})
    return pd.DataFrame(rows).set_index(["benchmark", "model", "harness"])


def _num(text: str) -> str:
    """A LaTeX cell: negative numbers in math mode, as the paper prints them, and no sign on a rounded zero."""
    if float(text) == 0:
        return text.lstrip("-")
    return f"${text}$" if text.startswith("-") else text


def table_gap() -> pd.DataFrame:
    """Table 27: where Claude Code's and Codex's extra cost over Pi comes from, as each part's share (%); shares are
    omitted where the two costs differ by less than 15%."""
    g = gap()
    lines = []
    for bench, title in (("swe", "SWE-bench Lite"), ("tb4", "TB4")):
        lines += ["\\midrule" if bench == "tb4" else "", f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for m in data.MODELS:
            for h in ("cc", "codex"):
                r = g.loc[(bench, m, h)]
                shares = (["--"] * 5 if abs(r.ratio - 1) < 0.15
                          else [_num(f"{100 * r[k]:.0f}") for k in GAP_PARTS])
                lines.append(f"{data.MODELS[m] if h == 'cc' else ''} & {data.HARNESSES[h]} & "
                             f"{_num(f'{r.extra:.2f}')} & " + " & ".join(shares) + " \\\\")
    body = "\n".join(line for line in lines if line)
    style.write_table("table27_extra_cost_over_pi", f"""\\begin{{tabular}}{{llrrrrrr}}
\\toprule
 & & & \\multicolumn{{5}}{{c}}{{Share of the extra cost (\\%)}} \\\\
\\cmidrule(lr){{4-8}}
Model & Harness & \\appBhead{{Extra cost\\\\(\\$ per run)}} & \\appBhead{{Tool\\\\definitions}} & \
\\appBhead{{Other\\\\prefix}} & \\appBhead{{Tool\\\\outputs}} & \\appBhead{{Earlier\\\\responses}} & Output \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
""")
    return g


def table_output() -> pd.DataFrame:
    """Table 28: mean output tokens per main-agent turn, by model and harness, on SWE-bench Lite and TB4."""
    out = pd.concat({b: steps(b).output_per_turn.unstack("harness")[list(data.MAIN_HARNESSES)] for b in ("swe", "tb4")},
                    axis=1).loc[list(data.MODELS)]
    body = "\n".join(f"{data.MODELS[m]} & " + " & ".join(f"{v:,.0f}" for v in out.loc[m]) + " \\\\"
                     for m in data.MODELS)
    style.write_table("table28_output_per_turn", f"""\\begin{{tabular}}{{lrrrrrr}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{SWE-bench Lite}} & \\multicolumn{{3}}{{c}}{{TB4}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Model & Claude Code & Codex & Pi & Claude Code & Codex & Pi \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
""")
    return out


def table_exposure() -> pd.DataFrame:
    """Table 30: how many times each tool-output token is sent to the model, by model and harness."""
    out = pd.concat({b: exposure(b).unstack("harness")[list(data.MAIN_HARNESSES)] for b in ("tb4", "swe", "tb2")},
                    axis=1).loc[list(data.MODELS)]
    body = "\n".join(f"{data.MODELS[m]} & " + " & ".join(f"{v:.1f}" for v in out.loc[m]) + " \\\\"
                     for m in data.MODELS)
    style.write_table("table30_tool_output_exposure", f"""\\begin{{tabular}}{{lrrrrrrrrr}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{TB4}} & \\multicolumn{{3}}{{c}}{{SWE-bench Lite}} & \\multicolumn{{3}}{{c}}{{TB2}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}\\cmidrule(lr){{8-10}}
Model & Claude Code & Codex & Pi & Claude Code & Codex & Pi & Claude Code & Codex & Pi \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
""")
    return out


# ---------------------------------------------------------------------------------------------------------- crossover


@cache
def crossover_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per run: calls, cumulative prefix and accumulated-context cost by its last call, whether the run passes the
    crossover, and the per-call series. Calls without recorded input cost nothing and are skipped, except Pi's
    compaction summaries that hit the token cap."""
    df = calls()
    df = df[(df.P > 0) | df["flags"].str.contains("pi_summary_request")].sort_values(["run_key", "idx"]).copy()
    df["prefix"] = df[[f"cost_{p}" for p in PREFIX]].sum(axis=1)
    df["accumulated"] = df[[f"cost_{p}" for p in ACCUMULATED]].sum(axis=1)
    df["gap_prefix"] = df.prefix - df.cost_task
    df["new_accumulated"] = df[[f"new_{p}" for p in ACCUMULATED]].sum(axis=1)
    g = df.groupby("run_key", sort=False)
    df["k"] = g.cumcount() + 1
    df["cum_prefix"] = g.prefix.cumsum()
    df["cum_accumulated"] = g.accumulated.cumsum()
    keys = ["benchmark", "model", "harness", "task", "replicate"]
    runs = g.agg(**{k: (k, "first") for k in keys}, calls=("k", "max"), prefix=("prefix", "sum"),
                 accumulated=("accumulated", "sum"), gap_prefix=("gap_prefix", "sum"), cost=("cost", "sum"),
                 new_accumulated=("new_accumulated", "sum"))
    runs["passed"] = runs.accumulated > runs.prefix
    runs["prefix_share"] = runs.prefix / (runs.prefix + runs.accumulated)
    return runs, df[["run_key", "benchmark", "model", "harness", "k", "cum_prefix", "cum_accumulated"]]


def crossover_call(series: pd.DataFrame, min_runs: int = 5) -> int | None:
    """The first call k at which, summed over the runs with at least k calls, the accumulated context has cost more
    than the prefix; None if it never does while at least `min_runs` runs remain."""
    pooled = series.groupby("k").agg(n=("k", "size"), prefix=("cum_prefix", "sum"), acc=("cum_accumulated", "sum"))
    for k, r in pooled.iterrows():
        if r.n < min_runs:
            return None
        if r.acc > r.prefix:
            return int(k)
    return None


@cache
def crossover() -> pd.DataFrame:
    """Per benchmark and pair: median calls per run, share of runs past the crossover, and the crossover call."""
    runs, series = crossover_runs()
    rows = []
    for (b, m, h), r in runs.groupby(["benchmark", "model", "harness"]):
        s = series[(series.benchmark == b) & (series.model == m) & (series.harness == h)]
        rows.append({"benchmark": b, "model": m, "harness": h, "calls": r.calls.median(), "past": r.passed.mean(),
                     "crossover": crossover_call(s),
                     "new_per_call": r.new_accumulated.sum() / r.calls.sum()})
    return pd.DataFrame(rows).set_index(["benchmark", "model", "harness"])


def table_crossover() -> pd.DataFrame:
    """Table 29: median calls per run, share of runs whose accumulated context costs more than their prefix, and the
    crossover call, for every pair on SWE-bench Lite, TB2 and TB4."""
    c = crossover()
    lines = []
    for h in data.MAIN_HARNESSES:
        if h != "cc":
            lines.append("\\midrule")
        for i, m in enumerate(data.MODELS):
            cells = []
            for b in ("swe", "tb2", "tb4"):
                r = c.loc[(b, m, h)]
                cells += [f"{r.calls:g}", f"{100 * r.past:.0f}", "--" if pd.isna(r.crossover) else f"{r.crossover:.0f}"]
            lines.append(f"{data.HARNESSES[h] if i == 0 else ''} & {data.MODELS[m]} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    head = " & ".join(["Calls", "\\appBhead{Runs\\\\past (\\%)}", "\\appBhead{Crossover\\\\call}"] * 3)
    style.write_table("table29_prefix_context_crossover", f"""\\begin{{tabular}}{{llrrrrrrrrr}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{SWE-bench Lite}} & \\multicolumn{{3}}{{c}}{{TB2}} & \\multicolumn{{3}}{{c}}{{TB4}} \\\\
\\cmidrule(lr){{3-5}}\\cmidrule(lr){{6-8}}\\cmidrule(lr){{9-11}}
Harness & Model & {head} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
""")
    return c


def paired_crossover_gap() -> pd.DataFrame:
    """Claude Code minus Pi with Fable 5, paired on task and repetition: the prefix's share of the extra cost, split
    by whether the Claude Code run passes the crossover (Appendix B.2.6)."""
    runs = crossover_runs()[0]
    fable = runs[runs.model == "fable"]
    keys = ["benchmark", "task", "replicate"]
    pairs = fable[fable.harness == "cc"].merge(fable[fable.harness == "pi"], on=keys, suffixes=("", "_pi"))
    pairs["group"] = np.where(pairs.passed, "passed", "before")
    rows = []
    for (b, grp), p in pd.concat([pairs, pairs.assign(group="all")]).groupby(["benchmark", "group"]):
        rows.append({"benchmark": b, "group": grp, "pairs": len(p),
                     "prefix_share": (p.gap_prefix - p.gap_prefix_pi).sum() / (p.cost - p.cost_pi).sum()})
    return pd.DataFrame(rows).set_index(["benchmark", "group"])


# ---------------------------------------------------------------------------------------------------- unused tools


@cache
def unused_tools() -> pd.DataFrame:
    """Per benchmark (SWE-bench Lite, TB4) and pair: the tools declared, the tools never called, each never-called
    definition's share of cost, and the runs used. A tool is never called when no run of the pair calls it; the share
    sums the definition's cost over every call of the runs whose records keep the definitions, over their total cost."""
    rows = []
    for bench in ("swe", "tb4"):
        use, cost = tool_use(bench), calls(bench).groupby("run_key").cost.sum()
        for (m, h), u in use.groupby(["model", "harness"]):
            split = u[u.has_split & u.declared]
            used_runs = sorted(set(u[u.has_split].run_key))
            declared = set(split.tool)
            never = declared - set(u[u.called].tool)
            total = cost.loc[used_runs].sum()
            per_tool = split[split.tool.isin(never)].groupby("tool").def_cost.sum() / total
            first = split[split.tool.isin(never)].groupby("run_key").first_def_tok.sum()
            rows.append({"benchmark": bench, "model": m, "harness": h, "runs": len(used_runs),
                         "declared": declared, "never": never, "share": per_tool.sum(), "per_tool": per_tool.to_dict(),
                         "first_tokens": first.reindex(used_runs, fill_value=0).mean(),
                         "called": set(u[u.called].tool)})
    return pd.DataFrame(rows).set_index(["benchmark", "model", "harness"])


def table_unused_tools() -> pd.DataFrame:
    """Table 26: definitions of never-called tools and their share of cost (%) by model, for Claude Code and Codex
    on SWE-bench Lite and TB4."""
    u = unused_tools()
    cols = [(b, m) for b in ("swe", "tb4") for m in data.MODELS]

    def cell(r, tool):
        if tool not in r.declared:
            return ""
        if tool not in r.never:
            return "$\\cdot$"
        return f"{100 * r.per_tool.get(tool, 0.0):.1f}"

    lines = []
    for h in ("cc", "codex"):
        lines.append(("\\midrule\n" if h == "codex" else "") +
                     f"\\multicolumn{{18}}{{@{{}}l}}{{\\emph{{{data.HARNESSES[h]}}}}} \\\\")
        rs = [u.loc[(b, m, h)] for b, m in cols]
        for title, tools in UNUSED_ROWS[h]:
            first = True
            for tool in tools:
                cells = [cell(r, tool) for r in rs]
                if all(c in ("", "$\\cdot$") for c in cells):
                    continue
                name = tool.removeprefix("multi_agent_v1__").replace("_", "\\_")
                lines.append(f"{title if first else ''} & \\texttt{{{name}}} & " + " & ".join(cells) + " \\\\")
                first = False
        lines.append("\\cmidrule(l){1-18}")
        lines.append("\\multicolumn{2}{@{}l}{All never-called tools (\\% of cost)} & " +
                     " & ".join(f"{100 * r.share:.1f}" for r in rs) + " \\\\")
        lines.append("\\multicolumn{2}{@{}l}{Tools never called / declared} & " +
                     " & ".join(f"{len(r.never)}/{len(r.declared)}" for r in rs) + " \\\\")
        lines.append("\\multicolumn{2}{@{}l}{Runs} & " + " & ".join(str(r.runs) for r in rs) + " \\\\")
    names = " & ".join(f"\\rotatebox{{90}}{{{data.MODELS[m]}}}" for _, m in cols)
    style.write_table("table26_unused_tools", f"""\\begin{{tabular}}{{@{{}}ll*{{16}}{{r}}@{{}}}}
\\toprule
 & & \\multicolumn{{8}}{{c}}{{SWE-bench Lite}} & \\multicolumn{{8}}{{c}}{{TB4}} \\\\
\\cmidrule(lr){{3-10}}\\cmidrule(l){{11-18}}
Category & Tool & {names} \\\\
\\midrule
""" + "\n".join(lines) + """
\\bottomrule
\\end{tabular}
""")
    return u


# ------------------------------------------------------------------------------------------- Claude Code's subagents


DELEGATION_TOOLS = {"Task", "Agent"}
SUBAGENT_READ_TOOLS = {"Read", "Grep", "Glob", "LS", "NotebookRead", "WebFetch", "WebSearch"}
WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
POLL_TOOLS = {"TaskOutput", "TaskList", "TaskGet", "TaskStop", "SendMessage"}
STREAM_FILES = ("native/stdout.raw", "agent/claude-code.txt", "agent/stdout.raw")


def _archive_texts(run_key: str, wanted) -> dict[str, str]:
    """The files of one run's archive whose path (below the run's folder) `wanted` accepts, as text."""
    return {name: raw.decode("utf-8", "replace") for name, raw in data.archive_files(run_key, wanted).items()}


def _json_lines(text: str):
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _tool_key(name: str, inp: dict) -> tuple:
    """What makes two tool calls the same work: the command, the file and range, the pattern, the URL or query."""
    if name == "Bash":
        return (name, " ".join(str(inp.get("command", "")).split()))
    if name == "Read":
        return (name, inp.get("file_path"), inp.get("offset"), inp.get("limit"))
    if name in ("Grep", "Glob"):
        return (name, inp.get("pattern"), inp.get("path"), inp.get("glob"))
    if name == "WebFetch":
        return (name, inp.get("url"))
    if name == "WebSearch":
        return (name, inp.get("query"))
    return (name, json.dumps(inp, sort_keys=True))


def _words(text) -> set:
    return set(re.findall(r"[a-z0-9_./-]+", (text or "").lower()))


def _new_agent() -> dict:
    return {"calls": {}, "tools": [], "type": None, "prompt": set(), "by": None}


def _record_message(agents, launches, key, message, at) -> None:
    """Add one assistant message of agent `key`: its id (one model call) and its tool calls."""
    agent = agents[key]
    if message.get("id"):
        agent["calls"].setdefault(message["id"], at)
    for block in message.get("content") or []:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        name, inp = block.get("name", "?"), block.get("input") or {}
        agent["tools"].append((at, name, _tool_key(name, inp)))
        if name in DELEGATION_TOOLS:
            launches[block.get("id")] = {"type": inp.get("subagent_type") or "general-purpose",
                                         "prompt": _words(inp.get("prompt")), "by": key}


def _agents_from_stream(text: str) -> tuple[dict, dict]:
    """Claude Code's stream output: each assistant event names the tool call that started its subagent."""
    agents, launches = defaultdict(_new_agent, {None: _new_agent()}), {}
    for ev in _json_lines(text):
        if ev.get("type") == "assistant":
            _record_message(agents, launches, ev.get("parent_tool_use_id"), ev.get("message") or {},
                            _time(ev.get("timestamp")))
    return agents, launches


def _agents_from_sessions(files: dict[str, str]) -> tuple[dict, dict]:
    """Claude Code's session logs: each subagent's transcript is its own file, whose .meta.json names the tool call
    that started it."""
    agents, launches = defaultdict(_new_agent, {None: _new_agent()}), {}
    for name in sorted(f for f in files if f.endswith(".jsonl")):
        meta = files.get(name.removesuffix(".jsonl") + ".meta.json")
        key = json.loads(meta)["toolUseId"] if meta else None
        if "/subagents/" in name and key is None:
            key = name
        for rec in _json_lines(files[name]):
            if rec.get("type") == "assistant":
                _record_message(agents, launches, key, rec.get("message") or {}, _time(rec.get("timestamp")))
    return agents, launches


def _subagent_run(run) -> dict:
    """One Claude Code run's subagents and repeated work, from its stream output (runs whose per-call records are
    stored requests) or its session logs (the others)."""
    run_key = run.run_key
    if run.format == "gateway":
        texts = _archive_texts(run_key, lambda n: n in STREAM_FILES)
        agents, launches = _agents_from_stream(next(texts[f] for f in STREAM_FILES if f in texts))
    else:
        texts = _archive_texts(run_key, lambda n: "sessions/projects/" in n and n.endswith((".jsonl", ".meta.json")))
        agents, launches = _agents_from_sessions(texts)
    for tool_id, info in launches.items():
        a = agents[tool_id]
        a.update(type=info["type"], prompt=info["prompt"], by=info["by"])
    subs = {k: a for k, a in agents.items() if k is not None}
    active = [a for a in subs.values() if a["calls"]]

    # Repeated work: a tool call whose input already ran earlier in the run, in time order across agents.
    never = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    events = sorted(((at or never, key, name, k) for key, a in agents.items() for at, name, k in a["tools"]),
                    key=lambda e: e[0])
    seen, read_by, rep = defaultdict(set), defaultdict(set), Counter()
    for _, key, name, k in events:
        if name in DELEGATION_TOOLS or name in POLL_TOOLS:
            continue
        who = "main" if key is None else "sub"
        rep[who + "_calls"] += 1
        rep[who + "_repeat_other"] += bool(seen[k] - {key})
        rep[who + "_repeat_self"] += key in seen[k]
        seen[k].add(key)
        if name == "Read":
            if who == "sub":
                rep["sub_reads"] += 1
                rep["sub_reads_other"] += bool(read_by[k[1]] - {key})
            read_by[k[1]].add(key)

    # Overlapping assignments: a subagent whose prompt shares at least 60% of its words with an earlier one's.
    never_end = dt.datetime.max.replace(tzinfo=dt.timezone.utc)
    order = sorted(subs.values(), key=lambda a: min(a["calls"].values(), default=None) or never_end)
    near_dup = sum(any(_jaccard(a["prompt"], b["prompt"]) >= 0.6 for b in order[:i]) for i, a in enumerate(order))
    tools_sub = Counter(name for a in subs.values() for _, name, _ in a["tools"])
    return {
        "launches_by_main": sum(v["by"] is None for v in launches.values()),
        "launches_nested": sum(v["by"] is not None for v in launches.values()),
        "calls_per_subagent": [len(a["calls"]) for a in active],
        "types": Counter(a["type"] or "unknown" for a in active),
        "type_calls": sum((Counter({a["type"] or "unknown": len(a["calls"])}) for a in active), Counter()),
        "writing": sum(any(n in WRITE_TOOLS for _, n, _ in a["tools"]) for a in active),
        "near_duplicates": near_dup,
        "tool_calls": sum(tools_sub.values()),
        "shell_or_read": sum(v for n, v in tools_sub.items() if n in SUBAGENT_READ_TOOLS or n == "Bash"),
        "repeats": rep,
    }


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@cache
def subagent_runs() -> pd.DataFrame:
    """Each Claude Code TB4 run with per-call records, read from its archive: subagents, their calls and tools."""
    runs = calls("tb4").query("harness == 'cc'").groupby("run_key", as_index=False)[["model", "format"]].first()
    rows = [dict(run_key=r.run_key, model=r.model, **found)
            for (_, r), found in zip(runs.iterrows(), data.map_runs(_subagent_run, runs))]
    return pd.DataFrame(rows).set_index("run_key")


def table_subagents() -> pd.DataFrame:
    """Table 24: Claude Code's subagents on TB4, by model: runs, runs with subagents, subagents per run, median calls
    per subagent, subagent calls per run, subagents' share of cost, and main-agent turns per run."""
    df, st, traced = calls("tb4").query("harness == 'cc'"), steps("tb4"), subagent_runs()
    rows = []
    for m in data.MODELS:
        d, t = df[df.model == m], traced[traced.model == m]
        per = [x for xs in t.calls_per_subagent for x in xs]
        rows.append({"model": m, "runs": d.run_key.nunique(),
                     "with_subagents": d[d.role == "subagent"].run_key.nunique(),
                     "subagents_per_run": len(per) / len(t),
                     "calls_per_subagent": statistics.median(per) if per else None,
                     "subagent_calls": st.loc[(m, "cc"), "subagent"],
                     "cost_share": d[d.role == "subagent"].cost.sum() / d.cost.sum(),
                     "turns": st.loc[(m, "cc"), "turns"]})
    out = pd.DataFrame(rows).set_index("model")
    body = "\n".join(f"{data.MODELS[m]} & {r.runs:.0f} & {r.with_subagents:.0f} & {r.subagents_per_run:.2f} & "
                     f"{r.calls_per_subagent:g} & {r.subagent_calls:.1f} & {100 * r.cost_share:.1f} & "
                     f"{r.turns:.1f} \\\\" for m, r in out.iterrows())
    style.write_table("table24_claude_code_subagents", f"""\\begin{{tabular}}{{lrrrrrrr}}
\\toprule
 & & Runs with & Subagents & Calls per & Subagent calls & Subagent share & Main-agent \\\\
Model & Runs & subagents & per run & subagent (median) & per run & of cost (\\%) & turns per run \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
""")
    return out


def table_subagent_behavior() -> pd.DataFrame:
    """Table 25: what Claude Code's subagents do on TB4 with GPT-5.6 Sol and Luna: how many and how long, what types,
    which tools, and how much of their work repeats another agent's."""
    traced = subagent_runs()
    out = {}
    for m in data.GPT:
        t = traced[traced.model == m]
        n = len(t)
        per = [x for xs in t.calls_per_subagent for x in xs]
        types, type_calls = sum(t.types, Counter()), sum(t.type_calls, Counter())
        rep = sum(t.repeats, Counter())
        out[m] = {
            "by_main": t.launches_by_main.sum() / n, "nested": t.launches_nested.sum() / n,
            "calls_median": statistics.median(per), "calls_mean": np.mean(per), "calls_max": max(per),
            "general": types["general-purpose"] / len(per), "explore": types["Explore"] / len(per),
            "plan": types["Plan"] / len(per), "general_calls": type_calls["general-purpose"] / sum(per),
            "shell_or_read": t.shell_or_read.sum() / t.tool_calls.sum(), "writing": t.writing.sum() / len(per),
            "reads_other": rep["sub_reads_other"] / rep["sub_reads"],
            "repeat_other": rep["sub_repeat_other"] / rep["sub_calls"],
            "near_duplicates": t.near_duplicates.sum() / len(per),
            "main_repeat_self": rep["main_repeat_self"] / rep["main_calls"],
        }
    out = pd.DataFrame(out)

    def pct(*keys):
        return " & ".join(" / ".join(f"{100 * out.loc[k, m]:.0f}" for k in keys) for m in data.GPT)

    calls_row = " & ".join(f"{out.loc['calls_median', m]:g} / {out.loc['calls_mean', m]:.0f} / "
                           f"{out.loc['calls_max', m]:.0f}" for m in data.GPT)
    started = " & ".join(f"{out.loc['by_main', m]:.1f} / {out.loc['nested', m]:.1f}" for m in data.GPT)
    style.write_table("table25_subagent_behavior", f"""\\begin{{tabular}}{{@{{}}lrr@{{}}}}
\\toprule
 & GPT-5.6 Sol & GPT-5.6 Luna \\\\
\\midrule
\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Count and call depth}}}} \\\\
Subagents started per run, by the main agent / by other subagents & {started} \\\\
Model calls per subagent: median / mean / maximum & {calls_row} \\\\
\\addlinespace
\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Subagent types}}}} \\\\
Subagent types (\\% of subagents): general-purpose / Explore / Plan & {pct('general', 'explore', 'plan')} \\\\
Calls made by general-purpose subagents (\\% of subagent calls) & {pct('general_calls')} \\\\
\\addlinespace
\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Tool usage}}}} \\\\
Subagent tool calls that run shell commands or read files (\\%) & {pct('shell_or_read')} \\\\
Subagents that edit or write a file (\\%) & {pct('writing')} \\\\
\\addlinespace
\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Repeated work}}}} \\\\
Subagent file reads of a file another agent has already read (\\%) & {pct('reads_other')} \\\\
Subagent tool calls that repeat another agent's call (\\%) & {pct('repeat_other')} \\\\
Subagents whose prompt shares $\\geq$60\\% of its words with an earlier subagent's (\\%) & {pct('near_duplicates')} \\\\
Baseline: main-agent tool calls that repeat its own earlier call (\\%) & {pct('main_repeat_self')} \\\\
\\bottomrule
\\end{{tabular}}
""")
    return out


# ------------------------------------------------------------------------------------------- numbers in the text


def _range(values, scale=100, digits=0) -> tuple[float, float]:
    values = [scale * v for v in values]
    return round(min(values), digits), round(max(values), digits)


def _numbers_runs() -> dict:
    """Appendix C.1 and the captions of Figure 12 and Table 27: the runs analyzed."""
    df = calls()
    tb4 = steps("tb4").runs
    priced = data.end_to_end().query("benchmark == 'tb4'")
    priced = priced[data.has_cost(priced)].groupby(["model", "harness"]).cost_usd.agg(["size", "mean"])
    return {"runs_analyzed": df.groupby("benchmark").run_key.nunique().to_dict(),
            "tb4_runs_per_pair": tb4.to_dict(),
            "tb4_priced_runs": priced["size"].to_dict(), "tb4_priced_mean_cost": priced["mean"].to_dict()}


def _numbers_calls() -> dict:
    """Section 6.1 and Appendix B.2.1: turns, calls and cost per call."""
    swe, tb2, tb4, first = steps("swe"), steps("tb2"), steps("tb4"), first_call("swe")
    n = {}
    for h in ("cc", "codex"):
        for column in ("calls", "cost", "input_per_call"):
            n[f"swe_fable_{h}_{column}_vs_pi"] = ratio_to_pi(swe, column, "fable", h)
    for b, t in (("swe", swe), ("tb2", tb2), ("tb4", tb4)):
        n[f"{b}_fable_cc_turns_vs_pi"] = ratio_to_pi(t, "turns", "fable")
        n[f"{b}_fable_cc_cost_vs_pi"] = ratio_to_pi(t, "cost", "fable")
    codex, pi = tb4.xs("codex", level="harness"), tb4.xs("pi", level="harness")
    more = codex.turns > pi.turns
    n["tb4_codex_more_turns_than_pi"] = int(more.sum())
    n["tb4_codex_not_more_turns_than_pi"] = sorted(more.index[~more])
    # Codex's extra turns priced at Pi's cost per turn, against its whole extra cost.
    extra_turns_cost = (codex.turns - pi.turns) * pi.cost / pi.turns
    extra_cost = codex.cost - pi.cost
    n["tb4_codex_extra_turns_explain_most"] = int((more & (extra_cost > 0) & (extra_turns_cost > extra_cost / 2)).sum())
    n["swe_cc_claude_first_call_k"] = _range([first.loc[(m, "cc"), "P"] for m in data.CLAUDE], 1e-3)
    n["swe_cc_claude_first_call_over_pi_k"] = _range(
        [first.loc[(m, "cc"), "P"] - first.loc[(m, "pi"), "P"] for m in data.CLAUDE], 1e-3)
    for m in ("fable", "sonnet", "haiku"):
        n[f"swe_{m}_cc_cost_per_call_vs_pi"] = ratio_to_pi(swe, "cost_per_call", m)
        n[f"swe_{m}_pi_input_per_call_k"] = swe.loc[(m, "pi"), "input_per_call"] / 1000
    return n


def _numbers_subagents() -> dict:
    """Section 6.1, Appendix B.2.2 and Appendix C.2: subagents."""
    swe = steps("swe")
    n = {}
    cc4 = calls("tb4").query("harness == 'cc'")
    with_subagents = cc4[cc4.role == "subagent"].groupby("model").run_key.nunique()
    n["tb4_cc_runs_with_subagents"] = with_subagents.reindex(list(data.MODELS), fill_value=0).to_dict()
    n["tb4_sol_cc_subagent_share_of_calls"] = (cc4[cc4.model == "sol"].role == "subagent").mean()
    df = calls()
    codex_subagents = df[(df.harness == "codex") & (df.role == "subagent")]
    n["codex_gpt_subagent_calls"] = int(codex_subagents.model.isin(data.GPT).sum())
    n["codex_runs_with_subagents"] = codex_subagents.run_key.nunique()
    cc = calls("swe").query("harness == 'cc'")
    sub = cc[cc.role == "subagent"].groupby("model").cost.sum()
    n["swe_cc_subagent_calls_per_run"] = swe.xs("cc", level="harness").subagent.to_dict()
    n["swe_cc_subagent_share_of_cost"] = (sub / cc.groupby("model").cost.sum()).fillna(0).to_dict()
    luna_extra = swe.loc[("luna", "cc"), "cost"] - swe.loc[("luna", "pi"), "cost"]
    n["swe_luna_subagent_share_of_extra_cost"] = sub["luna"] / swe.loc[("luna", "cc"), "runs"] / luna_extra
    scores = data.end_to_end().query("benchmark == 'tb4' and model == 'sol'").groupby("harness").score.sum()
    n["tb4_sol_tasks_solved"] = {"cc": int(scores["cc"]), "pi": int(scores["pi"])}
    return n


def _numbers_prefix() -> dict:
    """Section 6.2 and Appendix B.2.4: the first call and never-called tools."""
    u, first4, first2, first = unused_tools(), first_call("tb4"), first_call("tb2"), first_call("swe")
    n = {}
    f = first4.loc[("fable", "cc")]
    df = calls("tb4")
    starts = df[(df.role == "main") & (df.model == "fable") & (df.harness == "cc")].sort_values("idx")
    stored = starts.groupby("run_key").head(1).query("format == 'gateway'")  # runs whose records are stored requests
    n["tb4_fable_cc_first_call"] = {"total": f.P, "task": f.task, "instructions_stored": stored.tok_instructions.mean()}
    n["swe_fable_cc_first_call"] = first.loc[("fable", "cc"), "P"]
    r = u.loc[("swe", "fable", "cc")]
    n["swe_fable_cc_tools_called"] = sorted(r.called)
    n["swe_fable_cc_never_called_first_tokens"] = r.first_tokens
    for bench in ("swe", "tb4"):
        for h in ("cc", "codex"):
            share = 100 * u.xs((bench, h), level=["benchmark", "harness"]).share
            n[f"{bench}_{h}_never_called_share"] = (share.min(), share.max())
    pi = u.xs("pi", level="harness")
    n["pi_tools_declared_never_called"] = {k: (len(v.declared), len(v.never)) for k, v in pi.iterrows() if v.runs}
    # TB4 runs that declare tools the table does not list: in those runs, the tools that no other run of the pair
    # declares, how many are for a browser, and the largest share of cost of one that is never called.
    listed = {h: {t for _, tools in UNUSED_ROWS[h] for t in tools} for h in ("cc", "codex")}
    use = tool_use("tb4")
    n["tb4_unlisted_tools"] = {}
    for (m, h), r in u.loc["tb4"].iterrows():
        extra = r.never - listed.get(h, r.never)
        if extra:
            pair = use[(use.model == m) & (use.harness == h) & use.declared]
            runs = set(pair[pair.tool.isin(extra)].run_key)
            tools = set(pair[pair.run_key.isin(runs)].tool) - set(pair[~pair.run_key.isin(runs)].tool)
            n["tb4_unlisted_tools"][(m, h)] = dict(runs=len(runs), tools=len(tools),
                                                   browser=sum("browser" in t for t in tools),
                                                   largest_share=max(r.per_tool.get(t, 0.0) for t in extra))
    others = [m for m in data.CLAUDE if m != "opus55"]
    n["tb2_cc_first_call_k"] = _range([first2.loc[(m, "cc"), "P"] for m in others], 1e-3, 1)
    n["swe_cc_first_call_k"] = _range([first.loc[(m, "cc"), "P"] for m in others], 1e-3, 1)
    n["tb2_runs_calling_toolsearch"] = tool_use("tb2").query("tool == 'ToolSearch' and called").run_key.nunique()
    n["swe_cc_first_call_tools"] = {m: len(u.loc[("swe", m, "cc")].declared) for m in ("opus55", "opus48")}
    n["swe_first_call"] = {(m, h): first.loc[(m, h), "P"] for m in ("opus55", "opus48") for h in ("cc", "pi")}
    return n


def _numbers_gap() -> dict:
    """Section 6.2 and Appendix B.2.5: where the extra cost comes from, output and reasoning."""
    g, tb4 = gap(), steps("tb4")
    n = {}
    n["swe_fable_cc_prefix_share_of_extra"] = g.loc[("swe", "fable", "cc"), ["tool_defs", "other_prefix"]].sum()
    # The text adds the table's rounded shares of tool definitions and other prefix.
    prefix = (100 * g.tool_defs).round() + (100 * g.other_prefix).round()
    n["swe_prefix_share_fable_opus48"] = _range(prefix.loc[[("swe", "fable", "cc"), ("swe", "opus48", "cc")]], 1)
    n["swe_prefix_share_gpt"] = _range(prefix.loc[[("swe", m, "cc") for m in data.GPT]], 1)
    n["swe_tool_output_share_gpt"] = {m: g.loc[("swe", m, "cc"), "tool_outputs"] for m in data.GPT}
    shown = g.loc["tb4"][(g.loc["tb4"].ratio - 1).abs() >= 0.15]
    costs_more = shown[shown.extra > 0]
    for h in ("cc", "codex"):
        n[f"tb4_{h}_prefix_share"] = _range(prefix.loc["tb4"].loc[costs_more.xs(h, level="harness",
                                                                                drop_level=False).index], 1)
    cc_output = costs_more.xs("cc", level="harness").output
    n["tb4_cc_output_share"] = _range(cc_output)
    n["tb4_cc_output_share_highest"] = cc_output.idxmax()
    rest = shown.tool_outputs + shown.responses + shown.output
    n["tb4_prefix_exceeds_rest"] = sorted(shown.index[rest <= shown.tool_defs + shown.other_prefix])
    n["tb4_opus48_cc_prefix_share"] = g.loc[("tb4", "opus48", "cc"), ["tool_defs", "other_prefix"]].sum()
    n["tb4_fable_cc_resent_share"] = g.loc[("tb4", "fable", "cc"), ["tool_outputs", "responses"]].sum()
    n["tb4_fable_cc_output_share"] = g.loc[("tb4", "fable", "cc"), "output"]
    n["tb4_cc_output_per_turn_vs_pi"] = {m: ratio_to_pi(tb4, "output_per_turn", m) for m in data.MODELS}
    df = calls("tb4")
    reported = df[df.reason_out.notna()].groupby(["model", "harness"])
    reasoning = reported.reason_out.sum() / reported.O.sum()
    n["tb4_reported_reasoning_pairs"] = sorted(reasoning[reasoning > 0].index)
    n["tb4_reported_reasoning_share"] = _range(reasoning[reasoning > 0])
    fable = df[df.model == "fable"].groupby("harness")
    n["tb4_fable_resent_reasoning_share"] = (fable.gen_reasoning.sum() / fable.gen_total.sum())[["cc", "pi"]].to_dict()
    return n


def _numbers_crossover() -> dict:
    """Appendix C.3 and Appendix B.2.6: cache reads, runs past the crossover, growth per call, pairs."""
    runs, cx = crossover_runs()[0], crossover()
    n = {}
    for b in ("swe", "tb2", "tb4"):
        for h in data.MAIN_HARNESSES:
            r = runs[(runs.benchmark == b) & (runs.harness == h)]
            n[f"{b}_{h}_claude_runs_past"] = r[r.model.isin(data.CLAUDE)].passed.mean()
            n[f"{b}_{h}_runs_past"] = r.passed.mean()
    for b in ("swe", "tb4"):
        n[f"{b}_cc_new_per_call"] = cx.loc[b].xs("cc", level="harness").new_per_call.to_dict()
    n["paired_fable"] = {k: (int(v.pairs), v.prefix_share) for k, v in paired_crossover_gap().iterrows()}
    g = calls("swe").groupby(["model", "harness"])
    cache_share = g.cr.sum() / g.P.sum()
    n["swe_cache_read_share"] = _range(cache_share)
    n["swe_cache_read_share_without_pi_opus55"] = _range(cache_share.drop(("opus55", "pi")))
    n["swe_input_share_of_cost"] = _range(g.in_cost.sum() / g.cost.sum())
    return n


def _numbers_tools() -> dict:
    """Appendix B.2.7: exposure, and the tool families of the tool-output cost."""
    n = {"tb4_exposure": _range(exposure("tb4"), 1),
         "swe_tb2_exposure": _range(pd.concat([exposure("swe"), exposure("tb2")]), 1)}
    highest = exposure("tb4").unstack("harness").idxmax(axis=1)
    n["tb4_highest_exposure"] = {h: sorted(highest.index[highest == h]) for h in data.MAIN_HARNESSES}
    families = []
    for b in ("swe", "tb2", "tb4"):
        for _, t in tool_use(b).groupby(["model", "harness"]):
            out = t.groupby("tool").out_cost_main.sum()  # as the paper counts it: main-agent calls
            families.append((out[out.index.isin(SHELL_TOOLS | READ_TOOLS)].sum() / out.sum(),
                             out[out.index.isin(EDIT_TOOLS)].sum() / out.sum()))
    n["tool_output_pairs"] = len(families)
    n["shell_read_min_share"] = min(f[0] for f in families)
    n["edit_max_share"] = max(f[1] for f in families)
    return n


def _numbers_release() -> dict:
    """Appendix B.2.8: harness release and model."""
    swe, tb2, tb4 = steps("swe"), steps("tb2"), steps("tb4")
    cond = data.conditions().set_index(["benchmark", "model", "harness"]).release
    return {"swe_cc_release": {m: cond[("swe", m, "cc")] for m in data.CLAUDE},
            "swe_calls": {(m, h): swe.loc[(m, h), "calls"] for m in ("opus55", "opus48") for h in ("cc", "pi")},
            "opus55_cc_cost_vs_pi": {b: ratio_to_pi(t, "cost", "opus55") for b, t in
                                     (("swe", swe), ("tb2", tb2), ("tb4", tb4))}}


def text_numbers() -> dict:
    """Every other number that Section 6 and Appendices B.2 and C state, keyed by what it is."""
    return {**_numbers_runs(), **_numbers_calls(), **_numbers_subagents(), **_numbers_prefix(), **_numbers_gap(),
            **_numbers_crossover(), **_numbers_tools(), **_numbers_release()}
