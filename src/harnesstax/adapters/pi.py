"""Pi: sessions in ~/.pi/agent/sessions/--<cwd>--/<time>_<id>.jsonl.

A Pi session is a tree of entries (each names its parent). A request sends the path from the root to the current
entry, from the latest compaction on it; the user can go back to any entry (/tree) and continue from there.
Assistant messages carry their usage and Pi's own cost. A compaction entry, and the summary of a branch the user
left, hold the summary and, when Pi generated it with a model, that request's usage.

The log keeps neither the system prompt nor the tool definitions. The harnesstax extension for Pi records them
in ~/.harnesstax/pi/<session id>.jsonl; without it their size is estimated from the first call.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .. import prices
from ..session import Agent, Call, Item, Price, Session, ToolCall, Usage
from . import Interned, canonical, chars, label, read_json, read_jsonl


def sessions_dir() -> Path:
    """Where Pi keeps its sessions, a folder per project: under PI_CODING_AGENT_DIR (when set and not empty, with
    ~ for the home folder), or ~/.pi/agent."""
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or "~/.pi/agent").expanduser() / "sessions"


def own_sessions_dir() -> Path | None:
    """The folder Pi was told to keep sessions in instead, every project's side by side: PI_CODING_AGENT_SESSION_DIR,
    else an absolute (or ~) `sessionDir` in Pi's settings. A relative `sessionDir` names a folder in each project,
    which is not searched."""
    value = os.environ.get("PI_CODING_AGENT_SESSION_DIR") or read_json(sessions_dir().parent / "settings.json").get(
        "sessionDir")
    folder = Path(value).expanduser() if isinstance(value, str) and value else None
    return folder if folder and folder.is_absolute() else None


def sessions() -> list[Path]:
    """Every session log."""
    own = own_sessions_dir()
    return sorted(sessions_dir().glob("*/*.jsonl")) + (sorted(own.glob("*.jsonl")) if own else [])


def find(cwd: str) -> Path | None:
    """The most recent session started in `cwd`. Pi names a project's folder after its absolute path, without the
    first separator and with every other separator and colon made a dash (getDefaultSessionDir); in a folder of its
    own, the session's header names the project."""
    cwd = os.path.abspath(cwd)
    name = re.sub(r"[/\\:]", "-", re.sub(r"^[/\\]", "", cwd))
    files = list((sessions_dir() / f"--{name}--").glob("*.jsonl"))
    own = own_sessions_dir()
    files += [f for f in (own.glob("*.jsonl") if own else []) if _header(f).get("cwd") == cwd]
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def _header(path: Path) -> dict:
    """The first entry of a session log: its header, which names the session's folder (cwd)."""
    try:
        with open(path) as f:
            row = json.loads(f.readline())
    except (OSError, ValueError):
        return {}
    return row if isinstance(row, dict) else {}


def shapes_file(session_id: str) -> Path:
    """Where the extension for Pi records a session's system prompt and tool definitions."""
    return prices.home() / "pi" / f"{session_id}.jsonl"


def load(path: str | Path) -> Session:
    """Read a session log, and what the extension recorded of its prompts."""
    path = Path(path)
    rows = read_jsonl(path)
    header = next((r for r in rows if r.get("type") == "session"), {})
    session = Session("Pi", str(path), header.get("id", path.stem), [], {"main": Agent("main", "main")}, [])
    session.cwd = header.get("cwd") or ""
    shapes = sorted(read_jsonl(shapes_file(session.id)) if shapes_file(session.id).exists() else [],
                    key=lambda s: s.get("time", ""))
    prefixes = Interned()
    unknown = [Item("harness_prompt", None)]
    tree = _Tree()
    tools: dict[str, ToolCall] = {}
    for r in rows:
        kind, uid, time = r.get("type"), r.get("id"), r.get("timestamp", "")
        if uid is None or kind == "session":
            continue
        message = r.get("message") or {}
        if kind == "message" and message.get("role") == "assistant":
            keep, new = tree.move(r.get("parentId"))  # the request sent the path that leads to its response
            call = Call("main", message.get("model", ""), _usage(message.get("usage")),
                        _prefix(shapes, time, prefixes) or unknown, keep, new, time=time, price=_price(message))
            session.calls.append(call)
            call.response = list(_response_items(message, tools, session))
            items = call.response
        elif kind == "message":
            items = list(_message_items(message, tools, session, time))
        elif kind == "compaction":
            _summary_call(r, session, len(tree.messages))
            session.compactions += 1
            items = _compaction(r, tree, tools)
        elif kind == "branch_summary":  # the summary of a branch the user left (/tree), sent only if not empty
            _summary_call(r, session, len(tree.messages))
            items = [Item("summary", len(r["summary"]))] if r.get("summary") else []
        elif kind == "custom_message":
            items = [Item("instructions", chars(r.get("content")), r.get("customType", ""))]
        else:  # a change of model or thinking level, a label, an extension's own data: nothing the model reads
            items = []
        tree.add(r, items)
    session.tool_defs_logged = any(tools or system for tools, system in map(_recorded, shapes))
    if not shapes:  # (the extension may run elsewhere, or later: this says only what it did here)
        session.notes.append("Pi does not log its system prompt and tool definitions, and the harnesstax extension "
                             "for Pi did not record them in this session; their size is estimated from the first "
                             "call.")
    elif not session.tool_defs_logged:
        session.notes.append("The harnesstax extension for Pi found no system prompt or tool definitions in this "
                             "session's requests; their size is estimated from the first call.")
    return session


class _Tree:
    """A session's entries, and the messages Pi sends from one of them (buildSessionContext): those of the path from
    the root to it, from the latest compaction on the path. That is the compaction's summary, the messages it keeps
    (those it retains itself, or the entries from its first kept one to it), and the entries after it."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.parent: dict[str, str | None] = {}
        self.items: dict[str, list[Item]] = {}  # the messages each entry adds
        self.path: list[str] = []  # the entries from the root to where the session last was
        self.place: dict[str, int] = {}  # where each entry of the path is in it
        self.messages: list[Item] = []  # the messages Pi sends from there

    def add(self, r: dict, items: list[Item]) -> None:
        """Add an entry, under its parent if the log holds that before it (else the entry starts a tree)."""
        uid, parent = r["id"], r.get("parentId")
        if uid not in self.rows:  # (an id seen twice keeps its first entry, so that no walk up the tree loops)
            self.rows[uid], self.items[uid] = r, items
            self.parent[uid] = parent if parent in self.parent else None

    def move(self, leaf: str | None) -> tuple[int, list[Item]]:
        """Go to the entry `leaf`. Return how the messages Pi sends change: how many it keeps, and the new ones."""
        added = []  # from `leaf` up to the first entry the path already holds
        while leaf in self.parent and leaf not in self.place:
            added.append(leaf)
            leaf = self.parent[leaf]
        same = self.place[leaf] + 1 if leaf in self.place else 0
        grows = same == len(self.path) and not any(self.rows[u].get("type") == "compaction" for u in added)
        for u in self.path[same:]:
            del self.place[u]
        del self.path[same:]
        for u in reversed(added):
            self.place[u] = len(self.path)
            self.path.append(u)
        if grows:  # the session went on from where it was: its messages only grew
            keep = len(self.messages)
            self.messages += [it for u in reversed(added) for it in self.items[u]]
            return keep, self.messages[keep:]
        before, self.messages = self.messages, self._messages()  # another branch, or a new compaction
        keep = 0  # how many messages the two share at their start
        while keep < min(len(before), len(self.messages)) and before[keep] is self.messages[keep]:
            keep += 1
        return keep, self.messages[keep:]

    def _messages(self) -> list[Item]:
        """The messages of the path, from its latest compaction on (Pi's buildContextEntries). An earlier compaction
        among the entries that one keeps sends only its summary."""
        latest, entries = None, self.path
        for i in range(len(self.path) - 1, -1, -1):  # from the end of the path back, to its latest compaction
            r = self.rows[self.path[i]]
            if r.get("type") == "compaction":
                latest = self.path[i]
                first = self.place.get(r.get("firstKeptEntryId"), i)  # not on the path: nothing kept
                kept = self.path[first:i] if r.get("retainedTail") is None else []
                entries = [latest] + kept + self.path[i + 1 :]
                break
        messages = []
        for u in entries:
            if u != latest and self.rows[u].get("type") == "compaction":
                messages += self.items[u][:1]  # an earlier compaction: its summary alone
            else:
                messages += self.items[u]
        return messages

    def holding(self, message: dict, leaf: str | None) -> str | None:
        """The nearest entry, from `leaf` up, that holds `message`; None if none does."""
        while leaf in self.parent:
            if self.rows[leaf].get("message") == message:
                return leaf
            leaf = self.parent[leaf]
        return None


def _last_model(session: Session) -> str:
    """The model of the latest call: Pi's compaction and branch summary entries do not name the model that wrote
    the summary."""
    return next((c.model for c in reversed(session.calls) if c.model), "")


def _summary_call(r: dict, session: Session, keep: int) -> None:
    """The request that wrote the summary of a compaction or of a branch left, if Pi logged its usage. It is not
    split, and leaves the `keep` messages of the main agent as they are."""
    if r.get("usage"):
        model = r.get("model") or _last_model(session)
        session.calls.append(Call("main", model, _usage(r["usage"]), [], keep, [], role="auxiliary",
                                  time=r.get("timestamp", ""), price=_price({"model": model, "usage": r["usage"]})))


def _compaction(r: dict, tree: _Tree, tools: dict[str, ToolCall]) -> list[Item]:
    """What a compaction puts in the context: its summary, and the messages it retains, if it holds them
    (retainedTail). A retained message is the message of an entry before the compaction, which earlier requests
    sent: it is that entry's items. Either way it adds no call and no tool call, which its entry did."""
    retained, above = [], r.get("parentId")
    for message in reversed(r.get("retainedTail") or []):  # the last first: each is held above the next one's entry
        entry = tree.holding(message, above)
        if entry is not None:
            retained.append(tree.items[entry])
            above = tree.parent[entry]
        elif message.get("role") == "assistant":
            retained.append(list(_response_items(message, tools, None)))
        else:
            retained.append(list(_message_items(message, tools, None)))
    return [Item("summary", len(r.get("summary") or ""))] + [it for items in reversed(retained) for it in items]


def _usage(u: dict | None) -> Usage:
    """The tokens of a call, from Pi's `usage`."""
    u = u or {}
    return Usage(fresh=u.get("input") or 0, cache_read=u.get("cacheRead") or 0, cache_write=u.get("cacheWrite") or 0,
                 output=u.get("output") or 0)


def _price(message: dict) -> Price | None:
    """Pi's own price, from the cost it records, for a model that is not in the price table."""
    if prices.price(message.get("model", "")):
        return None
    u = message.get("usage") or {}
    cost = u.get("cost") or {}
    if not cost.get("total"):
        return None

    def rate(tokens: str, dollars: str) -> float:
        """Dollars per million tokens, from what Pi says the call's `tokens` cost."""
        return 1e6 * (cost.get(dollars) or 0) / u[tokens] if u.get(tokens) else 0.0

    write = rate("cacheWrite", "cacheWrite")
    return Price(rate("input", "input"), rate("cacheRead", "cacheRead"), write, write, rate("output", "output"))


def _response_items(message: dict, tools: dict[str, ToolCall], session: Session | None):
    """The items of an assistant message, one per content block. Each tool call also goes into `tools` and the
    session, unless `session` is None: a copy of a message, whose own entry did that."""
    for block in message.get("content") or []:
        kind = block.get("type")
        if kind == "thinking":
            yield Item("reasoning", len(block.get("thinking") or ""))
        elif kind == "text":
            yield Item("response", len(block.get("text") or ""), "text")
        elif kind == "toolCall":
            args = block.get("arguments") or {}
            item = Item("response", len(json.dumps(args, ensure_ascii=False)), block.get("name", ""), label(args))
            if session is not None:
                tools[block.get("id")] = ToolCall("main", item.name, canonical(args), item.label, request=item)
                session.tool_calls.append(tools[block.get("id")])
            yield item


def _message_items(message: dict, tools: dict[str, ToolCall], session: Session | None, time: str = ""):
    """The items of any other message: the user's, a tool result, a shell command the user ran, a summary. A tool
    result is its call's output, and a tool that called a model itself adds that call to the session, as a
    subagent's; not when `session` is None: a copy of a message, whose own entry did that."""
    role = message.get("role")
    if role == "user":
        yield Item("user", chars(message.get("content")))
    elif role == "toolResult":
        call = tools.get(message.get("toolCallId"))
        item = Item("tool_output", chars(message.get("content")), message.get("toolName", ""),
                    call.label if call else "")
        if call and session is not None:
            call.output = item
        yield item
        if message.get("usage") and session is not None:  # a tool that called a model itself
            agent = f"tool-{len(session.agents)}"
            session.agents[agent] = Agent(agent, message.get("toolName", "tool"), "main")
            model = message.get("model") or _last_model(session)
            session.calls.append(Call(agent, model, _usage(message["usage"]), [], 0, [], role="subagent", time=time,
                                      price=_price({"model": model, "usage": message["usage"]})))
    elif role == "bashExecution" and not message.get("excludeFromContext"):
        yield Item("user", len(message.get("command") or "") + len(message.get("output") or ""), "shell")
    elif role == "custom":
        yield Item("instructions", chars(message.get("content")), message.get("customType", ""))
    elif role in ("branchSummary", "compactionSummary"):
        yield Item("summary", len(message.get("summary") or ""))


def _prefix(shapes: list[dict], time: str, items: Interned) -> list[Item] | None:
    """The tool definitions and system prompt the extension recorded last before `time`. None if it recorded
    neither, as for a provider whose requests it cannot read: the prefix is then unknown, not empty."""
    shape = None
    for s in shapes:
        if s.get("time", "") <= time:
            shape = s
    tools, system = _recorded(shape)
    if not tools and not system:
        return None
    return [items.get("tool_defs", _tool_name(t), json.dumps(t, sort_keys=True)) for t in tools] + [
        items.get("system", "", system)]


def _recorded(shape: dict | None) -> tuple[list[dict], str]:
    """The tool definitions and the system prompt of what the extension recorded."""
    shape = shape or {}
    system = shape.get("system")
    return [t for t in shape.get("tools") or [] if isinstance(t, dict)], system if isinstance(system, str) else ""


def _tool_name(tool: dict) -> str:
    """The name of a recorded tool definition, in the provider's own shape: at its top (Anthropic, OpenAI
    Responses, Google, Pi's own protocol), or in `function` or `custom` (OpenAI chat completions, Mistral) or
    `toolSpec` (Bedrock)."""
    nested = next((tool[k] for k in ("function", "custom", "toolSpec") if isinstance(tool.get(k), dict)), {})
    return tool.get("name") or nested.get("name") or ""
