"""The HarnessTax report of one session, as plain data (report.py prints it).

1. Where the cost goes: each part of the input, and the output.
2. The first request: its size and what it is made of.
3. Tools: how often the model called each, and what its definition, its calls and its outputs cost; the tools it
   never called; how often an output is sent again, and the most expensive ones.
4. Context growth: when the accumulated context overtakes the prefix.
5. Subagents: their calls and cost by type, and tool calls that repeat another agent's.
6. Calls by role: main agent, subagents, and compaction requests (the role "auxiliary").
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime

from .session import LABELS, PARTS, Session, group
from .split import Split

REPEAT_MIN_TOKENS = 100  # a repeated tool call counts only if its output has at least this many tokens


def analyze(session: Session, result: Split) -> dict:
    """The report of a session and its split: dicts, lists, strings and numbers, ready for JSON."""
    counted = [i for i, c in enumerate(session.calls) if c.usage.input or c.usage.output]
    total = sum(result.calls[i].total for i in counted)
    times = sorted(c.time for c in session.calls if c.time)
    return {
        "harness": session.harness,
        "session": session.id,
        "path": session.path,
        "cwd": session.cwd,
        "started": times[0] if times else "",
        "ended": times[-1] if times else "",
        "unit": result.unit,
        "models": _models(session, counted),
        "total": total,
        "parts": _parts(result, total),
        "roles": _roles(session, result, counted),
        "first_request": _first_request(session, result),
        "tools": _tools(session, result, total),
        "growth": _growth(session, result),
        "subagents": _subagents(session, result, total),
        "compactions": session.compactions,
        "days": _days(session, result),
        "unpriced": sorted(m for m in result.unpriced if m),
        "notes": session.notes + _usage_notes(session, result),
    }


def _days(session: Session, result: Split) -> dict:
    """Each day's cost by group, each call counted on the (local) day it was made."""
    days = defaultdict(lambda: defaultdict(float))
    for call, cost in zip(session.calls, result.calls):
        day = local_day(call.time)
        if day:
            for part, value in cost.parts.items():
                days[day][group(part)] += value
            days[day]["output"] += cost.output
    return {d: dict(g) for d, g in sorted(days.items())}


def local_day(time: str) -> str:
    """The local date of an ISO time ("2026-12-02"), or "" when it is not one."""
    try:
        return datetime.fromisoformat(time.replace("Z", "+00:00")).astimezone().date().isoformat()
    except ValueError:
        try:
            return date.fromisoformat(time[:10]).isoformat()
        except ValueError:
            return ""


def _models(session: Session, counted: list[int]) -> list[str]:
    """The models the session called, the most called first."""
    calls = defaultdict(int)
    for i in counted:
        if session.calls[i].model:
            calls[session.calls[i].model] += 1
    return sorted(calls, key=lambda m: (-calls[m], m))


def _parts(result: Split, total: float) -> list[dict]:
    """Each part's cost and share over the session, in the order of PARTS, and the output last."""
    cost = defaultdict(float)
    tokens = defaultdict(float)
    for c in result.calls:
        for part, value in c.parts.items():
            cost[part] += value
            tokens[part] += c.tokens.get(part, 0.0)
        cost["output"] += c.output
    reasoning = sum(c.reasoning for c in result.calls)
    rows = [{"part": p, "label": LABELS[p], "group": group(p), "cost": cost[p], "share": _fraction(cost[p], total)}
            for p in PARTS if cost.get(p)]
    rows.append({"part": "output", "label": "Output", "group": "output", "cost": cost["output"],
                 "share": _fraction(cost["output"], total), "reasoning": reasoning})
    return rows


def _roles(session: Session, result: Split, counted: list[int]) -> dict:
    """The calls and cost of each role: main, subagent, auxiliary."""
    roles = defaultdict(lambda: {"calls": 0, "cost": 0.0})
    for i in counted:
        r = roles[session.calls[i].role]
        r["calls"] += 1
        r["cost"] += result.calls[i].total
    return dict(roles)


def _first_request(session: Session, result: Split) -> dict | None:
    """The main agent's first request: its tokens by part, its tools by source, its instructions by source."""
    main = [i for i, c in enumerate(session.calls) if c.agent == "main" and c.role == "main" and c.usage.input]
    if not main:
        return None
    # The first call that starts a conversation: a log can begin mid-way, after a compaction or a resume.
    fresh = [i for i in main if session.calls[i].keep == 0
             and any(it.part == "user" for it in session.calls[i].new)
             and not any(it.part == "summary" for it in session.calls[i].new)]
    first = (fresh or main)[0]
    call = session.calls[first]
    tokens = {p: t for p, t in result.calls[first].tokens.items() if t}
    # The tools it declares, named as `_tools` keys them; Codex logs their definitions among the messages.
    tools = {it.name.lower() for it in call.prefix + call.new if it.part == "tool_defs" and it.name}
    sources = defaultdict(float)
    for it in call.prefix + call.new:
        stats = result.items.get(it)
        if stats and it.part == "tool_defs" and it.name:
            sources[_source(it.name)] += stats.first_tokens
    instructions = defaultdict(float)
    for it in call.new:
        stats = result.items.get(it)
        if stats and it.part == "instructions":
            instructions[it.name or "other"] += stats.first_tokens
    return {
        "tokens": call.usage.input,
        "by_part": tokens,
        "tools_declared": len(tools),
        "tool_tokens_by_source": dict(sorted(sources.items(), key=lambda kv: -kv[1])),
        "instructions_by_source": dict(sorted(instructions.items(), key=lambda kv: -kv[1])),
        "mid_conversation": not fresh,
    }


def _tools(session: Session, result: Split, total: float) -> dict:
    """Each tool: how often the model called it, and what it cost. That is its definition, which every request
    sends; its calls, which the model writes and later requests send again; and its outputs, which later requests
    send again."""
    rows, names, declared = _tool_rows(session, result)
    called = {k for k, r in rows.items() if r["calls"]}
    # The tools used (called, or with outputs in the log), then those declared but never used; the costliest first.
    used = sorted((k for k, r in rows.items() if r["calls"] or r["outputs_cost"]), key=lambda k: -rows[k]["cost"])
    never = sorted((k for k in declared if k not in used), key=lambda k: -rows[k]["cost"])
    cost = sum(r["cost"] for r in rows.values())
    never_cost = sum(rows[k]["cost"] for k in never)
    outputs = [(item, s) for item, s in result.items.items() if item.part == "tool_output"]
    costliest = sorted(outputs, key=lambda o: -o[1].cost)[:5]
    logged = session.tool_defs_logged
    return {
        "declared": len(declared) if logged else None,  # None: the log does not keep the tool definitions
        # The session's tools, the one count the report gives of them: those declared, and those called whose
        # definition the log does not hold (a tool loaded during the session, say).
        "count": len(set(declared) | called) if logged else None,
        "calls": len(session.tool_calls),
        "cost": cost,
        "share": _fraction(cost, total),
        "by_tool": [{"name": names[k], "source": _source(names[k]), **rows[k]} for k in used],
        "never_called": [{"name": names[k], "source": _source(names[k]), "cost": rows[k]["cost"], "tokens": declared[k]}
                         for k in never] if logged else None,
        "never_called_cost": never_cost,
        "never_called_share": _fraction(never_cost, total),
        "unused_servers": _unused_servers(rows, names, declared, used),
        "outputs": len(outputs),
        "mean_sends": sum(s.sends for _, s in outputs) / len(outputs) if outputs else 0.0,
        "costliest_outputs": [{"tool": item.name, "label": item.label, "tokens": s.first_tokens, "sends": s.sends,
                               "cost": s.cost} for item, s in costliest],
    }


def _tool_rows(session: Session, result: Split) -> tuple[dict[str, dict], dict[str, str], dict[str, float]]:
    """A row per tool: its calls, and what its definition, its calls and its outputs cost. Rows are keyed by the
    tool's name in lower case, since Pi declares "Bash" to some providers and logs "bash": one row for both. Also
    each tool's name as first seen (by key), and the tokens of each declared tool's definition."""
    rows = defaultdict(lambda: {"calls": 0, "definition_cost": 0.0, "calls_cost": 0.0, "outputs_cost": 0.0})
    names, declared = {}, {}

    def key(name: str) -> str:
        """The key of a tool's row; the name keeps the spelling it was first seen in."""
        names.setdefault(name.lower(), name)
        return name.lower()

    for item, s in result.items.items():
        if item.part == "tool_defs" and item.name:
            k = key(item.name)
            rows[k]["definition_cost"] += s.cost
            declared[k] = max(declared.get(k, 0.0), s.first_tokens)
        elif item.part == "tool_output":
            rows[key(item.name or "unknown")]["outputs_cost"] += s.cost
    for t in session.tool_calls:
        row = rows[key(t.name)]
        row["calls"] += 1
        s = result.items.get(t.request) if t.request else None
        if s:  # writing the call (output), and sending it again in later requests (input)
            row["calls_cost"] += s.output_cost + s.cost
    for row in rows.values():
        row["cost"] = row["definition_cost"] + row["calls_cost"] + row["outputs_cost"]
    return rows, names, declared


def _unused_servers(rows: dict[str, dict], names: dict[str, str], declared: dict[str, float],
                    used: list[str]) -> dict[str, dict]:
    """The MCP servers none of whose tools the session used, the costliest first: how many tools each declared,
    and what they cost."""
    servers = defaultdict(lambda: {"tools": 0, "cost": 0.0, "called": False})
    for k in declared:
        source = _source(names[k])
        if source != "built-in":
            servers[source]["tools"] += 1
            servers[source]["cost"] += rows[k]["cost"]
            servers[source]["called"] |= k in used
    return dict(sorted(((k, v) for k, v in servers.items() if not v["called"]), key=lambda kv: -kv[1]["cost"]))


def _growth(session: Session, result: Split) -> dict | None:
    """The main agent's prefix and accumulated context, summed call by call (paper, Appendix C.3)."""
    calls = [(c, result.calls[i]) for i, c in enumerate(session.calls)
             if c.agent == "main" and c.role == "main" and c.usage.input]
    if not calls:
        return None
    prefix = context = 0.0
    crossover = None
    for n, (_, cost) in enumerate(calls, 1):
        prefix += sum(v for p, v in cost.parts.items() if group(p) == "prefix")
        context += sum(v for p, v in cost.parts.items() if group(p) == "context")
        if crossover is None and context > prefix:
            crossover = n
    return {
        "calls": len(calls),
        "crossover_call": crossover,
        "prefix_cost": prefix,
        "context_cost": context,
        "first_input": calls[0][0].usage.input,
        "last_input": calls[-1][0].usage.input,
        "max_input": max(c.usage.input for c, _ in calls),
    }


def _subagents(session: Session, result: Split, total: float) -> dict:
    """The subagents by type, and the tool calls of theirs that repeat another agent's. In a session counted in
    dollars, a call with no price costs $0, which is not what it cost: each type counts its calls with no price, and
    the subagents of a type none of whose calls has a price are counted apart, with their models."""
    by_type = defaultdict(lambda: {"started": 0, "calls": 0, "cost": 0.0, "unpriced": 0})
    for agent in session.agents.values():
        if agent.id != "main":
            by_type[agent.type]["started"] += 1
    models = defaultdict(set)  # the models of each type's calls with no price
    for i, c in enumerate(session.calls):
        if c.role == "subagent" and (c.usage.input or c.usage.output):
            kind = session.agents[c.agent].type if c.agent in session.agents else "subagent"
            row = by_type[kind]
            row["calls"] += 1
            row["cost"] += result.calls[i].total
            if not result.calls[i].priced and result.unit == "$":  # (counting tokens, every call counts)
                row["unpriced"] += 1
                models[kind].add(c.model)
    unpriced = [k for k, r in by_type.items() if r["calls"] and r["unpriced"] == r["calls"]]
    cost = sum(r["cost"] for r in by_type.values())
    repeats = _repeated_calls(session, result)
    return {
        "started": sum(r["started"] for r in by_type.values()),
        "calls": sum(r["calls"] for r in by_type.values()),
        "cost": cost,
        "share": _fraction(cost, total),
        "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1]["cost"])),
        "repeated_tool_calls": len(repeats),
        "repeated_output_cost": sum(cost for cost, _ in repeats),
        "repeat_examples": [what for _, what in repeats[:3]],
        "unpriced": sum(by_type[k]["started"] for k in unpriced),  # subagents of a type whose calls have no price
        "unpriced_models": sorted({m for k in unpriced for m in models[k] if m}),
    }


def _repeated_calls(session: Session, result: Split) -> list[tuple[float, str]]:
    """The subagents' tool calls that repeat, with the same arguments, a call another agent already made, and whose
    output carries real content (at least REPEAT_MIN_TOKENS tokens): what each one's output cost, and the call
    ("Bash ls"). The costliest first."""
    first_by = {}  # the agent that first made each call: its tool and arguments
    repeats = []
    for t in session.tool_calls:
        key = (t.name, t.args)
        if key not in first_by:
            first_by[key] = t.agent
            continue
        stats = result.items.get(t.output) if t.output else None
        if first_by[key] != t.agent and t.agent != "main" and stats and stats.first_tokens >= REPEAT_MIN_TOKENS:
            repeats.append((stats.cost, f"{t.name} {t.label}".strip()))
    repeats.sort(reverse=True)
    return repeats


def _usage_notes(session: Session, result: Split) -> list[str]:
    """What the report's numbers leave out: calls without a price, input that no logged text accounts for."""
    notes = []
    if result.unpriced:
        named = sorted(m for m in result.unpriced if m)  # a call can carry no model name
        which = ", ".join(named) if named else "some calls (no model named)"
        notes.append(f"No price for {which}; those calls count as $0. Add prices in ~/.harnesstax/prices.json.")
    if result.unit == "tokens":
        notes.append("No model of this session has a price, so the report counts tokens instead of dollars.")
    unlogged = sum(c.parts.get("unlogged", 0.0) for c in result.calls)
    if unlogged:
        notes.append("Part of the input is not in the log: the harness sent text that its log does not keep.")
    return notes


def _source(tool: str) -> str:
    """Where a tool comes from: an MCP server (named mcp__<server>__<tool>) or the harness itself."""
    if tool.startswith("mcp__"):
        return "MCP " + tool.split("__")[1]
    return "built-in"


def _fraction(value: float, total: float) -> float:
    """`value` as a fraction of `total` (0 when the total is 0)."""
    return value / total if total else 0.0
