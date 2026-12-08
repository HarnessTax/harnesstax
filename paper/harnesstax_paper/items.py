"""Every figure and table of the paper, by the number the paper prints, with the function that rebuilds it.

The numbers are those of the paper's first version on arXiv, arXiv:2612.05657v1 (December 3, 2026). If the paper adds
or moves a figure or table, the numbers here and the output names in the functions change together (tests/test_items.py
checks that they agree).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

PAPER_VERSION = "arXiv:2612.05657v1 (December 3, 2026)"


@dataclass(frozen=True)
class Item:
    kind: str  # "Figure" or "Table"
    number: int
    section: str  # where the paper prints it
    shows: str  # what it shows, in a few words
    builder: str | None = None  # "module.function" that rebuilds it, or None when there is nothing to rebuild
    outputs: tuple[str, ...] = ()  # the files it writes in out/
    status: str = "reproduced"  # "reproduced", "reproduced, with differences" or "not reproduced"
    note: str = ""  # the differences, or why it is not reproduced

    @property
    def name(self) -> str:
        return f"{self.kind} {self.number}"

    def function(self):
        module, function = self.builder.split(".")
        return getattr(importlib.import_module(f"harnesstax_paper.{module}"), function)

    def build(self):
        """Write the item's outputs into out/ and return its numbers."""
        return self.function()()


def _figure(number, section, shows, builder=None, *outputs, status="reproduced", note=""):
    return Item("Figure", number, section, shows, builder, outputs, status, note)


def _table(number, section, shows, builder=None, *outputs, status="reproduced", note=""):
    return Item("Table", number, section, shows, builder, outputs, status, note)


SCHEMATIC = "a diagram; it holds no data"
DESCRIPTIVE = "a description of the harnesses; it holds no measured values"

ITEMS = (
    _figure(1, "1", "Fable 5 in three harnesses on TB4: success rate, main-agent turns and cost per run",
            "harness_comparison.figure_teaser", "figure01_fable5_tb4.pdf"),
    _figure(2, "1, 4", "Success rate and cost of every model and harness, with the cost-success frontier",
            "harness_comparison.figure_pareto", "figure02_cost_success_frontier.pdf"),
    _figure(3, "2", "The parts of a coding-agent harness", status="not reproduced", note=SCHEMATIC),
    _figure(4, "4", "Spread of success rate and cost across harnesses and across models",
            "harness_comparison.figure_effects", "figure04_harness_vs_model_spread.pdf"),
    _figure(5, "6.1", "Main-agent turns, model calls by role and cost per run (three examples)",
            "cost_breakdown.figure_steps_main", "figure05_turns_calls_cost.pdf"),
    _figure(6, "6.2", "Where the cost of a TB4 run comes from (Fable 5 and GPT-5.6 Sol)",
            "cost_breakdown.figure_context_main", "figure06_cost_by_part.pdf"),
    _figure(7, "8", "Cost and success rate of each change to a Codex component",
            "component_studies.figure_pareto", "figure07_component_changes.pdf"),
    _figure(8, "A", "Wall-clock time per run", "dataset.figure_durations", "figure08_run_durations.pdf",
            status="reproduced, with differences",
            note="On SWE-bench Lite, runs of Codex and Pi come out 2-12% shorter at the lower percentiles: the release "
                 "does not record when the harness wrote its last output, so a run ends at its last model response. "
                 "Three TB4 runs have no duration in the release."),
    _figure(9, "B.1.1", "Cost per run and success rate of each model in each harness",
            "harness_comparison.figure_per_model", "figure09_cost_success_per_model.pdf"),
    _figure(10, "B.1.12", "Task-level success differences between harnesses",
            "comparison_statistics.figure_task_differences", "figure10_task_differences.pdf"),
    _figure(11, "B.1.13", "Figure 2 with Cursor CLI added", "cursor_cli.figure_cursor_pareto",
            "figure11_frontier_with_cursor_cli.pdf"),
    _figure(12, "B.2.1", "Turns, calls by role and cost per run of all eight models on TB4",
            "cost_breakdown.figure_steps_full_tb4", "figure12_turns_calls_cost_tb4.pdf"),
    _figure(13, "B.2.1", "The same on SWE-bench Lite (left) and TB2 (right)", "cost_breakdown.figure_steps_swe_tb2",
            "figure13_turns_calls_cost_swe.pdf", "figure13_turns_calls_cost_tb2.pdf"),
    _figure(14, "B.2.1", "Where the cost of a TB4 run comes from, all eight models",
            "cost_breakdown.figure_context_full", "figure14_cost_by_part_all_models.pdf"),
    _figure(15, "B.2.1", "Calls, cost per call and cost breakdown of every pair on SWE-bench Lite",
            "cost_breakdown.figure_swe_full", "figure15_swe_calls_and_cost.pdf"),
    _figure(16, "B.3.1", "Companion panels to Figure 7 (SWE-bench Lite, TB2 at max effort, GPT-5.6 Luna)",
            "component_studies.figure_pareto_more", "figure16_component_changes_more.pdf"),
    _figure(17, "B.3.5", "All twelve tool-set comparisons", "component_studies.figure_tool_interface",
            "figure17_tool_sets.pdf"),
    _figure(18, "B.3.7", "Success, cost and wall time when Claude Code compacts earlier or never",
            "component_studies.figure_compaction_ablation", "figure18_compaction_threshold.pdf"),
    _figure(19, "B.3.7", "How often the main agent compacts its context (TB4, TB-Science)",
            "component_studies.figure_compaction_frequency", "figure19_compaction_frequency.pdf"),
    _figure(20, "B.3.7", "Main-agent context at each model call, one run per compaction setting",
            "component_studies.figure_compaction_context", "figure20_context_per_call.pdf"),
    _figure(21, "D.2", "Tool execution paths in Codex and the two four-tool variants",
            status="not reproduced", note=SCHEMATIC),
    _figure(22, "D.4", "Tool-output handling in Codex and the three variants", status="not reproduced",
            note=SCHEMATIC),
    _table(1, "3", "Run settings of each benchmark", "harness_comparison.table_study", "table01_run_settings.tex"),
    _table(2, "4", "Selected comparisons of two harnesses running the same model",
           "harness_comparison.table_examples", "table02_selected_comparisons.tex"),
    _table(3, "7", "Safety refusals and reward-hacking passes by harness", "refusals.table_by_harness",
           "table03_refusals_by_harness.tex"),
    _table(4, "A", "The scored runs, their recorded cost and per-call records", "dataset.table_dataset",
           "table04_dataset.tex"),
    _table(5, "A", "Benchmarks and how their tasks were chosen", "dataset.table_workloads",
           "table05_benchmarks.tex"),
    _table(6, "B.1.1", "Success rate of every pair", "harness_comparison.table_success",
           "table06_success_rates.tex"),
    _table(7, "B.1.1", "Mean cost per run of every pair", "harness_comparison.table_costs", "table07_costs.tex"),
    _table(8, "B.1.2", "Passes that fetched benchmark material (reward hacking), by pair",
           "comparison_statistics.table_reward_hacking", "table08_reward_hacking.tex"),
    _table(9, "B.1.3", "Refused model responses by benchmark, harness and model", "refusals.table_by_benchmark",
           "table09_refusals_by_benchmark.tex"),
    _table(10, "B.1.5", "Tests of the two-harness comparisons per benchmark",
           "comparison_statistics.table_tests", "table10_tests_per_benchmark.tex"),
    _table(11, "B.1.5", "Two-harness comparisons counted by outcome", "harness_comparison.table_contrasts",
           "table11_comparison_outcomes.tex"),
    _table(12, "B.1.5", "Every statistically detectable success-rate gap", "harness_comparison.table_detectable",
           "table12_detectable_gaps.tex"),
    _table(13, "B.1.5", "Every comparison of two harnesses running the same model",
           "harness_comparison.table_all_comparisons", "table13_all_comparisons.tex"),
    _table(14, "B.1.6", "Pooled tests per benchmark, each pair of harnesses averaged over models",
           "comparison_statistics.table_pooled", "table14_pooled_over_models.tex"),
    _table(15, "B.1.7", "Spread of success rate and cost across harnesses and across models",
           "comparison_statistics.table_effects", "table15_harness_vs_model_spread.tex"),
    _table(16, "B.1.8", "The harness tax under stricter and looser rules for similar success rates",
           "harness_comparison.table_margins", "table16_similarity_rules.tex"),
    _table(17, "B.1.9", "The harness tax when both harnesses use the provider's own API format",
           "comparison_statistics.table_native_tax", "table17_native_api_formats.tex"),
    _table(18, "B.1.10", "How often each pair stays on the cost-success frontier when tasks are redrawn",
           "comparison_statistics.table_frontier", "table18_frontier_stability.tex"),
    _table(19, "B.1.11", "Published success rates compared with ours", "harness_comparison.table_published",
           "table19_published_scores.tex"),
    _table(20, "B.1.12", "Task-by-task differences between harnesses, against run-to-run noise",
           "comparison_statistics.table_task_differences", "table20_task_differences.tex"),
    _table(21, "B.1.13", "Success rate and cost of Cursor CLI beside the three harnesses", "cursor_cli.table_cursor",
           "table21_cursor_cli.tex"),
    _table(22, "B.1.13", "Cursor CLI compared with each harness running the same model",
           "cursor_cli.table_cursor_tests", "table22_cursor_cli_tests.tex"),
    _table(23, "B.1.13", "Cursor CLI's subagents by model", "cursor_cli.table_cursor_subagents",
           "table23_cursor_cli_subagents.tex", status="reproduced, with differences",
           note="The column \"Subagent share of cost\" needs the cost of each subagent's requests from Cursor's usage "
                "export; the release holds only each run's total tokens, so the column prints n.a."),
    _table(24, "B.2.2", "Claude Code's subagents on TB4, by model", "cost_breakdown.table_subagents",
           "table24_claude_code_subagents.tex"),
    _table(25, "B.2.2", "What Claude Code's subagents do on TB4 (GPT-5.6 Sol and Luna)",
           "cost_breakdown.table_subagent_behavior", "table25_subagent_behavior.tex"),
    _table(26, "B.2.4", "Tools that are defined but never called, and their share of cost",
           "cost_breakdown.table_unused_tools", "table26_unused_tools.tex"),
    _table(27, "B.2.5", "Where the extra cost over Pi comes from, by model", "cost_breakdown.table_gap",
           "table27_extra_cost_over_pi.tex"),
    _table(28, "B.2.5", "Output tokens per main-agent turn", "cost_breakdown.table_output",
           "table28_output_per_turn.tex"),
    _table(29, "B.2.6", "When the accumulated context overtakes the prefix in cumulative cost",
           "cost_breakdown.table_crossover", "table29_prefix_context_crossover.tex"),
    _table(30, "B.2.7", "Tool-output exposure by model and harness", "cost_breakdown.table_exposure",
           "table30_tool_output_exposure.tex"),
    _table(31, "B.3.1", "Every Codex component comparison against its own control", "component_studies.table_summary",
           "table31_component_comparisons.tex", status="reproduced, with differences",
           note="Two interval ends print as 0.0 where the paper prints 0 (the same table prints 0.0 elsewhere)."),
    _table(32, "B.3.2", "Change in success rate pooled within each Codex variant and across all seven",
           "component_studies.table_pooled_success", "table32_pooled_success.tex"),
    _table(33, "B.3.4", "TB-Science tasks where Codex with subagents and unmodified Codex differ",
           "component_studies.table_science_subagent_tasks", "table33_science_subagent_tasks.tex",
           status="reproduced, with differences",
           note="The last column (what the trajectories show) comes from reading the runs and is left out."),
    _table(34, "B.3.7", "Claude Code with Opus 5.5 on 15 TB4 tasks, by compaction threshold",
           "component_studies.table_compaction_ablation", "table34_compaction_threshold.tex"),
    _table(35, "E.1", "How each harness's TB-Science run ends with Opus 5.5", "trajectory_analysis.table_outcomes",
           "table35_science_opus55_endings.tex"),
    _table(36, "E.3", "Pi's four request-size crashes with Opus 5.5", "trajectory_analysis.table_crashes",
           "table36_request_size_crashes.tex", status="reproduced, with differences",
           note="duan-thesis, compaction at 167K: 13.81 MB where the paper prints 14.98. The paper estimated it from 40 "
                "evenly spaced calls of the run; every call is used here."),
    _table(37, "E.6", "How the TB4 runs with Opus 4.8 end", "trajectory_analysis.table_tb4",
           "table37_tb4_opus48_endings.tex", status="reproduced, with differences",
           note="Codex row: 55 runs ended by the model, 30.9% and 1.30 h where the paper prints 56, 30.4% and 1.31 h. "
                "The difference is the one Codex run that the release withholds (task live-database-cutover)."),
    _table(38, "F", "How Codex, Pi and Claude Code implement each harness component", status="not reproduced",
           note=DESCRIPTIVE),
    _table(39, "G.1", "Settings of each harness in our runs", status="not reproduced", note=DESCRIPTIVE),
    _table(40, "G.1", "Run conditions of each harness on each benchmark", "dataset.table_run_conditions",
           "table40_run_conditions.tex"),
    _table(41, "G.2", "Models and their fixed token prices", "dataset.table_prices", "table41_model_prices.tex"),
)


def find(kind: str, number: int) -> Item:
    """The item printed as `kind` `number`, such as find("figure", 5)."""
    for item in ITEMS:
        if item.kind.lower() == kind.lower() and item.number == number:
            return item
    raise KeyError(f"the paper has no {kind.lower()} {number}")


def built_by(function) -> Item:
    """The item that `function` rebuilds."""
    name = f"{function.__module__.rsplit('.', 1)[-1]}.{function.__name__}"
    for item in ITEMS:
        if item.builder == name:
            return item
    raise KeyError(f"{name} rebuilds no figure or table")


def readme_rows() -> list[str]:
    """The rows of README.md's table of figures and tables (tests/test_items.py checks that the README has them)."""
    rows = []
    for item in ITEMS:
        section = item.section if item.section[0].isdigit() else f"App. {item.section}"
        if not item.builder:
            rows.append(f"| {item.name} | {section} | {item.shows} | not reproduced: {item.note} | | |")
            continue
        shows = item.shows + (" (partly: see below)" if item.status != "reproduced" else "")
        outputs = "<br>".join(f"`out/{o}`" for o in item.outputs)
        command = f"`python run_all.py {item.kind.lower()} {item.number}`"
        rows.append(f"| {item.name} | {section} | {shows} | {command} | {outputs} | `{item.builder}` |")
    return rows
