"""Claude Code: ~/.claude/projects/<project>/<session>.jsonl, with subagents in <session>/subagents/.

The log is a chain of entries (each names its parent): user messages, the model's responses, and
attachments (reminders, memory and other text the harness adds). Every response carries its usage. Claude Code
writes one entry per content block, so the entries of one request share a request id.

What the log keeps of the prefix depends on the release:
- request shapes (`api-request-shape`): every tool definition and the system prompt;
- prompt snapshots (`prompt_snapshot` attachments): the system prompt, and in newer releases the tool definitions;
- neither: the prefix is estimated as one piece, from the first call's input.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .. import prices
from ..formatting import dollars
from ..session import Agent, Call, Item, Session, ToolCall, Usage
from . import Interned, canonical, chars, label, read_json, read_jsonl

# Tags that open text Claude Code adds to a user message: what follows is the harness's, not the user's.
HARNESS_TAGS = {
    "system-reminder",
    "command-name",
    "command-message",
    "command-args",
    "local-command-stdout",
    "local-command-stderr",
    "local-command-caveat",
    "fork-boilerplate",
}
USER_ATTACHMENTS = {"queued_command", "file", "directory", "pdf", "image"}  # content the user asked to add
NAMES = {  # plain names for the kinds of text Claude Code adds
    "system-reminder": "reminders",
    "skill_listing": "skills list",
    "instructions": "CLAUDE.md files",
    "nested_memory": "CLAUDE.md files",
    "agent_listing_delta": "subagent list",
    "mcp_instructions_delta": "MCP server instructions",
    "deferred_tools_delta": "deferred tool names",
    "environment": "environment",
    "session_context": "session context",
    "model": "model identity",
    "meta": "command expansions",
    "fork-boilerplate": "fork instructions",
}


def config_dir() -> Path:
    """Claude Code's config folder: CLAUDE_CONFIG_DIR, or ~/.claude."""
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))


def sessions() -> list[Path]:
    """Every main session log, in the config folder and in any ~/.claude* folder: some people keep one per account."""
    roots = {config_dir().resolve()} | {d.resolve() for d in Path.home().glob(".claude*") if d.is_dir()}
    return sorted(f for root in roots for f in (root / "projects").glob("*/*.jsonl"))


def load(path: str | Path) -> Session:
    """Read a session log and its subagents' logs."""
    path = Path(path)
    session = Session("Claude Code", str(path), path.stem, [], {"main": Agent("main", "main")}, [])
    prefixes = _Prefixes()
    rows = read_jsonl(path)
    session.cwd = next((r["cwd"] for r in rows if r.get("cwd")), "")
    _load_agent(rows, "main", "main", session, prefixes)
    for f in sorted((path.parent / path.stem / "subagents").rglob("agent-*.jsonl")):
        agent_id = f.name[len("agent-") : -len(".jsonl")]
        meta = read_json(f.with_name(f"agent-{agent_id}.meta.json"))
        parent = meta.get("parentAgentId") or "main"
        session.agents[agent_id] = Agent(agent_id, meta.get("agentType", "subagent"), parent,
                                         meta.get("description", ""))
        _load_agent(read_jsonl(f), agent_id, "subagent", session, prefixes)
    session.tool_defs_logged = prefixes.tools_logged
    side = ("Claude Code does not log the usage of its own side requests (compaction summaries, session titles, web "
            "searches), so the total is below the bill")
    tally = _tally(rows, session)
    if tally is None:
        session.notes.append(f"{side}: by a few percent in a session without compactions, by more in one that "
                             "compacts often.")
    else:  # by as much as the tally says, which may be more than a few percent
        session.notes.append(f"{side}. Claude Code's own tally for this session, side requests included: "
                             f"{dollars(tally)}.")
    if not prefixes.tools_logged:
        what = "tool definitions" if prefixes.system_logged else "system prompt and tool definitions"
        session.notes.append(f"This log does not keep the {what}; their size is estimated from the first call.")
    return session


def _tally(rows: list[dict], session: Session) -> float | None:
    """Claude Code's own tally of the session's cost, side requests included, when it covers every call of the log;
    else None. When a run of Claude Code ends, it writes its running total (`cost-state`), which counts that run's
    calls and, if the run took up the tally of the run it resumed, theirs: a log that more than one run wrote can
    hold calls the tally leaves out (a run that started the tally anew, or a later one that wrote none). So a tally
    that counts fewer tokens of a kind than the log's calls hold, or costs less than they do, is not shown."""
    state = next((r for r in reversed(rows) if r.get("type") == "cost-state"), {})
    tally, models = state.get("totalCostUSD"), state.get("modelUsage")
    if not isinstance(tally, (int, float)) or not tally or not isinstance(models, dict):
        return None
    usage = [c.usage for c in session.calls]
    logged = {"inputTokens": sum(u.fresh for u in usage), "cacheReadInputTokens": sum(u.cache_read for u in usage),
              "cacheCreationInputTokens": sum(u.cache_write + u.cache_write_long for u in usage),
              "outputTokens": sum(u.output for u in usage)}
    counted = {k: sum(m.get(k) or 0 for m in models.values() if isinstance(m, dict)) for k in logged}
    if any(counted[k] < n for k, n in logged.items()):  # it leaves out calls of the log
        return None
    if round(tally, 2) < round(sum(map(_cost, session.calls)), 2):  # it costs less than the log's calls
        return None
    return tally


def _cost(call: Call) -> float:
    """A call's cost at the price table's prices: what the report counts for it ($0 for a model it has no price
    for)."""
    p, u = prices.price(call.model, call.usage.input), call.usage
    if p is None:
        return 0.0
    return (u.fresh * p.input + u.cache_read * p.cache_read + u.cache_write * p.cache_write
            + u.cache_write_long * p.cache_write_long + u.output * p.output) / 1e6


def _load_agent(rows: list[dict], agent: str, role: str, session: Session, prefixes: _Prefixes) -> None:
    """Add one agent's calls. Each call's input is the chain of entries leading to it, from the last compaction."""
    # What the log keeps of the requests' prefixes: each shape (tool definitions and system prompt) by its hash, the
    # shape each request sent, when each shape was recorded, and the prompt snapshots.
    shapes = {r["shapeHash"]: r["shape"] for r in rows if r.get("type") == "api-request-shape"}
    request_shape = {r["id"]: r.get("shapeHash") for r in rows if r.get("type") == "api-request"}
    shape_times = sorted((r.get("timestamp", ""), r["shapeHash"]) for r in rows if r.get("type") == "api-request-shape")
    # id(r) settles ties between snapshots of the same time, so that sorting never compares two dicts.
    snapshots = sorted((r.get("timestamp", ""), id(r), r["attachment"]) for r in rows
                       if r.get("type") == "attachment" and r["attachment"].get("type") == "prompt_snapshot")
    rendered = any("rendered" in r for r in rows if r.get("type") == "attachment")
    entries = {r["uuid"]: r for r in rows if r.get("uuid") and not (agent == "main" and r.get("isSidechain"))}
    session.compactions += sum(1 for r in entries.values() if r.get("subtype") == "compact_boundary")
    items, requests = _entry_items(entries, agent, session, rendered)
    chain = _Chain(entries, items)
    for blocks in sorted(requests.values(), key=lambda b: b[0].get("timestamp", "")):  # each request, in time order
        first = blocks[0]
        keep, new = chain.move(first.get("parentUuid"))  # the request sent the chain that leads to its response
        key = request_shape.get(first.get("requestRef")) or _nearest(shape_times, first)
        shape = shapes.get(key)
        prefix = prefixes.from_shape(key, shape) if shape else _snapshot(snapshots, first, prefixes)
        # The usage is on the last of the response's entries that has one.
        usage = _usage(next((b["message"] for b in reversed(blocks) if b["message"].get("usage")), first["message"]))
        call = Call(agent, first["message"].get("model", ""), usage, prefix, keep, new, role=role,
                    time=first.get("timestamp", ""))
        call.response = [it for b in blocks for it in items[b["uuid"]]]
        session.calls.append(call)


class _Chain:
    """The entries a call sends: the chain of entries that leads to it, from the last compaction. A call's chain
    shares a start with the previous call's: walking up from the call to the first entry they share finds what is
    new, without walking the whole chain again."""

    def __init__(self, entries: dict[str, dict], items: dict[str, list[Item]]) -> None:
        self.entries = entries  # every entry, by its uuid
        self.items = items  # the items each entry adds to the conversation
        self.path: list[str] = []  # the previous call's chain, its oldest entry first
        self.place: dict[str, int] = {}  # each entry's place in that chain
        self.counts = [0]  # the number of items in the chain's first k entries, for each k

    def move(self, parent: str | None) -> tuple[int, list[Item]]:
        """Go to the chain that ends with the entry `parent`. Return how the messages change from the previous
        call's: how many of them the call keeps, and the new ones."""
        added, uid = [], parent  # the entries from `parent` up to the first one the chain already holds
        seen = set()  # a broken log can name an entry as its own parent, or as its child's child: stop there
        while (uid in self.entries and uid not in self.place and uid not in seen
               and self.entries[uid].get("subtype") != "compact_boundary"):
            added.append(uid)
            seen.add(uid)
            uid = self.entries[uid].get("parentUuid")
        same = self.place[uid] + 1 if uid in self.place else 0  # how many entries the two chains share
        for u in self.path[same:]:
            del self.place[u]
        del self.path[same:]
        del self.counts[same + 1 :]
        for u in reversed(added):
            self.place[u] = len(self.path)
            self.path.append(u)
            self.counts.append(self.counts[-1] + len(self.items.get(u, ())))
        new = [it for u in self.path[same:] for it in self.items.get(u, ())]
        return self.counts[same], new


def _entry_items(entries: dict[str, dict], agent: str, session: Session,
                 rendered: bool) -> tuple[dict[str, list[Item]], dict[str, list[dict]]]:
    """The items each entry adds to the conversation, and the entries of each request's response (Claude Code
    writes an entry per content block). Responses go first, so that tool results can name the call they answer."""
    items: dict[str, list[Item]] = {}
    tools: dict[str, ToolCall] = {}
    requests: dict[str, list[dict]] = {}
    for r in sorted(entries.values(), key=lambda r: r.get("type") != "assistant"):
        kind = r.get("type")
        if kind == "assistant" and r["message"].get("model") != "<synthetic>":
            items[r["uuid"]] = list(_response_items(r["message"], agent, tools, session))
            requests.setdefault(r.get("requestId") or r["message"].get("id"), []).append(r)
        elif kind == "user":
            items[r["uuid"]] = list(_user_items(r, tools, from_agent=agent != "main"))
        elif kind == "attachment":
            item = _attachment_item(r, rendered)
            items[r["uuid"]] = [item] if item else []
    return items, requests


def _nearest(times: list[tuple[str, str]], call: dict) -> str | None:
    """The shape recorded last before the call (or the first one), for a call whose own record is missing."""
    before = [h for t, h in times if t <= call.get("timestamp", "")]
    if before:
        return before[-1]
    return times[0][1] if times else None  # a call older than every shape: the first one


def _snapshot(snapshots: list, call: dict, prefixes: _Prefixes) -> list[Item]:
    """The prefix from the latest prompt snapshot before the call, if the log has one. Newer releases also keep the
    tool definitions in a snapshot, though not in every one: a snapshot without them borrows them from the latest
    earlier snapshot that has them, else from the first later one."""
    before = [s for t, _, s in snapshots if t <= call.get("timestamp", "")] or [s for _, _, s in snapshots[:1]]
    if not before:
        return prefixes.unknown()
    snapshot = before[-1]
    if not snapshot.get("tools"):
        with_tools = [s for s in before if s.get("tools")] or [s for _, _, s in snapshots if s.get("tools")][:1]
        if with_tools:
            snapshot = {"cliPrefix": with_tools[-1].get("cliPrefix"), **snapshot, "tools": with_tools[-1]["tools"]}
    return prefixes.from_snapshot(snapshot)


def _usage(message: dict) -> Usage:
    """The tokens of a response, from its `usage`."""
    u = message.get("usage") or {}
    usage = Usage()
    for part in u.get("iterations") or [u]:  # a request that samples more than once bills each iteration
        cache = part.get("cache_creation") or {}
        usage.fresh += part.get("input_tokens") or 0
        usage.cache_read += part.get("cache_read_input_tokens") or 0
        written = part.get("cache_creation_input_tokens") or 0
        short, long = cache.get("ephemeral_5m_input_tokens") or 0, cache.get("ephemeral_1h_input_tokens") or 0
        # The breakdown by lifetime, when it accounts for every token written; else (a gateway that fills it with
        # zeros, say) the total, its unexplained part at the default lifetime.
        usage.cache_write += short + max(0, written - short - long)
        usage.cache_write_long += long
        usage.output += part.get("output_tokens") or 0
    thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    if thinking is not None and u.get("output_tokens"):
        usage.reasoning = thinking
    return usage


def _response_items(message: dict, agent: str, tools: dict[str, ToolCall], session: Session):
    """The items of a response, one per content block; each tool call also goes into `tools` and the session."""
    for block in message.get("content") or []:
        kind = block.get("type")
        if kind in ("thinking", "redacted_thinking"):
            yield Item("reasoning", len(block.get("thinking") or ""))
        elif kind == "text":
            yield Item("response", len(block.get("text") or ""), "text")
        elif kind == "tool_use":
            args = block.get("input") or {}
            call = ToolCall(agent, block.get("name", ""), canonical(args), label(args))
            tools[block.get("id")] = call
            session.tool_calls.append(call)
            call.request = Item("response", len(json.dumps(args, ensure_ascii=False)), call.name, call.label)
            yield call.request
        else:  # server tool calls and their results
            yield Item("response", chars(block), kind)


def _user_items(r: dict, tools: dict[str, ToolCall], from_agent: bool = False):
    """The items of a user entry: what the user wrote, text the harness adds, and tool results. In a subagent's log
    (`from_agent`), what stands in the user's place is the task, or a message, from the agent that started it."""
    said = "agent_message" if from_agent else "user"
    content = r["message"].get("content")
    if r.get("isCompactSummary"):
        yield Item("summary", chars(content))
        return
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
    for block in blocks:
        kind = block.get("type")
        if kind == "tool_result":
            call = tools.get(block.get("tool_use_id"))
            item = Item("tool_output", chars(block.get("content")), call.name if call else "",
                        call.label if call else "")
            if call:
                call.output = item
            yield item
        elif kind == "text":
            text = block.get("text") or ""
            tag = re.match(r"\s*<([a-z-]+)>", text)
            if r.get("isMeta"):
                yield Item("instructions", len(text), NAMES["meta"])
            elif tag and tag.group(1) == "task-notification":
                yield _notification(text, tools)
            elif tag and tag.group(1) in HARNESS_TAGS:
                yield Item("instructions", len(text), NAMES.get(tag.group(1), tag.group(1).replace("-", " ")))
            else:
                yield Item(said, len(text))
        else:
            yield Item(said, chars(block), kind)


def _notification(text: str, tools: dict[str, ToolCall]) -> Item:
    """A background task's notification (a subagent's result, the end of a command, a monitor's event): output of
    the tool call that started the task, when the notification names that call."""
    found = re.search(r"<tool-use-id>([^<]+)</tool-use-id>", text)
    call = tools.get(found.group(1).strip()) if found else None
    return Item("tool_output", len(text), call.name if call else "", call.label if call else "")


def _attachment_item(r: dict, rendered: bool) -> Item | None:
    """Text the harness adds to the conversation. Releases that record `rendered` keep exactly what is sent."""
    kind = r["attachment"].get("type", "")
    if rendered and "rendered" not in r:
        return None  # kept in the log, not sent to the model
    size = chars(r["rendered"]) if rendered else chars(r["attachment"])
    name = NAMES.get(kind, kind.replace("_", " "))
    return Item("user" if kind in USER_ATTACHMENTS else "instructions", size, name) if size else None


class _Prefixes:
    """The prefix of each call (tool definitions and system prompt) from what the log keeps of it, and whether the
    log keeps the tool definitions and the system prompt."""

    def __init__(self) -> None:
        self.items = Interned()
        self.shapes: dict[str, list[Item]] = {}
        self.tools_logged = False
        self.system_logged = False

    def unknown(self) -> list[Item]:
        """A prefix the log does not keep: one item of unknown size."""
        return [self.items.get("harness_prompt", "", None)]

    def from_snapshot(self, snapshot: dict) -> list[Item]:
        """The prefix a prompt snapshot describes: the system prompt, and the tool definitions when it keeps them (else
        one item of unknown size)."""
        self.system_logged = True
        texts = [snapshot.get("cliPrefix")] + list(snapshot.get("systemPrompt") or [])
        system = [self.items.get("system", "", text) for text in texts if isinstance(text, str) and text]
        tools = [t for t in snapshot.get("tools") or [] if isinstance(t, dict) and t.get("name")]
        if not tools:
            return [self.items.get("tool_defs", "", None)] + system
        self.tools_logged = True
        return [self.items.get("tool_defs", t["name"], json.dumps(t.get("schema") or t, sort_keys=True))
                for t in tools] + system

    def from_shape(self, key: str, shape: dict) -> list[Item]:
        """The prefix a request shape describes; `key` is the shape's hash, which names the same shape every time."""
        if key not in self.shapes:
            self.tools_logged = self.system_logged = True
            tools = [self.items.get("tool_defs", t.get("name", ""), json.dumps(t, sort_keys=True))
                     for t in shape.get("tools") or []]
            system = [self.items.get("system", "", b.get("text", "")) for b in shape.get("system") or []]
            self.shapes[key] = tools + system
        return self.shapes[key]
