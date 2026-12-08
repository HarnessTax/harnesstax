"""Codex CLI: rollouts in ~/.codex/sessions/YYYY/MM/DD/rollout-<time>-<id>.jsonl; Codex compresses older ones
(.jsonl.zst).

A rollout lists what enters the conversation in order: the instructions, messages, the model's reasoning, tool
calls and their outputs, and the messages agents send each other (`agent_message`). After each model call, a
`token_count` event gives that call's usage. A local compaction appears as a call whose answer is the summary,
followed by a `compacted` record with the new history. In a remote one, the provider writes the summary (an
encrypted `compaction` item of the new history) and no call appears: releases that also log each response's usage
(`token_usage_record`) log its request by that record alone, older ones log nothing of it.
Each subagent writes its own rollout, which names its parent thread; a forked one starts with a copy of its
parent's records.

The rollout keeps the system prompt (`base_instructions`). Releases from 0.170 on also record the tool
definitions (`additional_tools`); for older ones their size is estimated from the first call's input.
"""

from __future__ import annotations

import json
import os
import re
from functools import cache
from pathlib import Path

from ..formatting import plural
from ..session import Agent, Call, Context, Item, Session, ToolCall, Usage
from . import canonical, chars, label, open_log, read_jsonl

OUTPUT_TYPES = {"reasoning", "function_call", "custom_tool_call", "local_shell_call", "web_search_call"}
CALL_TYPES = {"function_call", "custom_tool_call", "local_shell_call"}
RESULT_TYPES = {"function_call_output", "custom_tool_call_output", "local_shell_call_output"}
SUMMARY_START = "Another language model started to solve this problem"  # how Codex opens a compaction summary
QUIET = {"world_state", "turn_context"}  # records that may come between the call that wrote a summary and `compacted`
STARTS = {"task_started", "turn_started"}  # a turn starts
TURN_EVENTS = STARTS | {"task_complete", "turn_complete", "turn_aborted"}  # a call ends with its turn
USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens",
              "reasoning_output_tokens")
RECENT = 200  # how many of the latest rollouts `logs.latest` looks through
TERMINAL_APP = "codex-tui"  # the originator Codex's terminal app writes in a rollout
COLORED_MESSAGES = (0, 162)  # the first release whose terminal app shows a hook's message in its colors
NAMES = {  # plain names for the kinds of text Codex adds
    "environment_context": "environment",
    "permissions instructions": "permissions",
    "skills_instructions": "skills list",
    "user_instructions": "AGENTS.md files",
    "apps_instructions": "apps",
    "plugins_instructions": "plugins list",
    "tools": "deferred tool names",
    "collaboration_mode": "collaboration mode",
    "multi_agent_role": "multi-agent role",
    "multi_agent_mode": "multi-agent mode",
}


def sessions_dir() -> Path:
    """Where Codex keeps its rollouts: the `sessions` folder of CODEX_HOME, or of ~/.codex."""
    return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "sessions"


def sessions() -> list[Path]:
    """Every main rollout, archived ones included, in Codex's home and in any ~/.codex* folder: some people keep
    one per account."""
    homes = {sessions_dir().parent.resolve()} | {d.resolve() for d in Path.home().glob(".codex*") if d.is_dir()}
    return sorted(f for home in homes for f in _rollouts_of(home) if not is_subagent(f))


def _rollouts_of(home: Path) -> list[Path]:
    """The rollouts of a Codex home folder, archived ones included."""
    return list(_listing(home))


@cache
def _listing(home: Path) -> tuple[Path, ...]:
    """The rollouts of a Codex home folder, listed once per process: finding each session's subagents asks for them
    again and again."""
    return tuple(rollouts(home / "sessions") + rollouts(home / "archived_sessions"))


def rollouts(folder: Path) -> list[Path]:
    """The rollouts in a folder and below it, compressed or not."""
    return [f for pattern in ("rollout-*.jsonl", "rollout-*.jsonl.zst") for f in folder.rglob(pattern)]


def is_subagent(path: Path) -> bool:
    """Whether a rollout is a subagent's: its thread names a parent thread."""
    return bool(_meta(path).get("parent_thread_id"))


def load(path: str | Path) -> Session:
    """Read a rollout and the rollouts of the subagents it spawned."""
    path = Path(path)
    meta = _meta(path)
    session = Session("Codex", str(path), meta.get("id", path.stem), [], {"main": Agent("main", "main")}, [])
    session.cwd = meta.get("cwd") or ""
    unlogged = _load_thread(read_jsonl(path), "main", "main", session)
    threads = {meta.get("id"): "main"}
    for f in _subagent_rollouts(path, threads):
        sub = _meta(f)
        agent_id = sub["id"]
        threads[agent_id] = agent_id
        kind, description = _kind(sub)
        session.agents[agent_id] = Agent(agent_id, kind, threads.get(sub.get("parent_thread_id"), "main"), description)
        unlogged += _load_thread(read_jsonl(f), agent_id, "subagent", session)
    if not session.tool_defs_logged:
        session.notes.append("This Codex release does not log its tool definitions; their size is estimated from the "
                             "first call.")
    if unlogged:
        session.notes.append(f"Codex does not log the usage of {plural(unlogged, 'remote compaction')} in this "
                             f"session; {'its' if unlogged == 1 else 'their'} cost is not counted.")
    return session


def _kind(meta: dict) -> tuple[str, str]:
    """A subagent's type and description, from what started its thread (`source.subagent`): a thread the model
    spawned, with its role ("subagent" when it has none) and its path; Codex's auto-review of an action the agent
    plans (the "guardian", which runs on a model of its own); or another kind Codex names, such as "review"."""
    source = meta.get("source")
    origin = source.get("subagent") if isinstance(source, dict) else None
    if isinstance(origin, str) and origin:
        return origin.replace("_", " "), ""
    origin = origin if isinstance(origin, dict) else {}
    other = origin.get("other")
    if isinstance(other, str) and other:
        return ("auto-review" if other == "guardian" else other.replace("_", " ")), ""
    spawn = origin.get("thread_spawn") or {}
    return spawn.get("agent_role") or "subagent", spawn.get("agent_path") or spawn.get("agent_nickname") or ""


@cache
def _meta(path: Path) -> dict:
    """The rollout's first record: its thread id, folder, parent thread. (Read once: every load looks for
    subagents among all rollouts.)"""
    try:
        with open_log(path) as f:
            line = f.readline()
    except OSError:
        return {}
    if '"session_meta"' not in line:
        return {}
    try:
        return json.loads(line).get("payload") or {}
    except ValueError:
        return {}


def shows_colors(path: Path) -> bool:
    """Whether the session runs in Codex's terminal app, from the release on that shows the colors of a hook's
    message (systemMessage), with no phone that may follow it. Its rollout's first record says which app started it,
    and in which release. Codex's editor extension and desktop app write other names there, and may show the escape
    codes as text, as may the ChatGPT app, which follows the sessions of this host while remote control is on."""
    meta = _meta(Path(path))
    release = tuple(int(n) for n in re.findall(r"\d+", str(meta.get("cli_version") or ""))[:2])
    return meta.get("originator") == TERMINAL_APP and release >= COLORED_MESSAGES and not _remote_control()


def _remote_control() -> bool:
    """Whether Codex's server on this host lets the ChatGPT app follow its sessions (`codex remote-control`), as its
    settings say."""
    settings = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "app-server-daemon" / "settings.json"
    try:
        return json.loads(settings.read_text()).get("remoteControlEnabled") is True
    except (OSError, ValueError, AttributeError):
        return False


def subagent_logs(path: Path) -> list[Path]:
    """The rollouts of the threads a main rollout's thread spawned, directly or not: the files `load` reads with it.
    Only their first lines are read, once per process, so this is cheap enough to ask of every session."""
    path = Path(path)
    return _subagent_rollouts(path, {_meta(path).get("id"): "main"})


def _subagent_rollouts(main: Path, threads: dict[str, str]) -> list[Path]:
    """Rollouts of threads spawned (directly or not) by the main thread: written after it started, in the same tree."""
    if len(main.parents) > 3 and main.parents[3].name == "sessions":  # sessions/YYYY/MM/DD
        everyone = _rollouts_of(main.parents[4])
    elif main.parent.name == "archived_sessions":  # a subagent's rollout may be archived or not
        everyone = _rollouts_of(main.parent.parent)
    else:
        everyone = rollouts(main.parent)
    start = main.name[len("rollout-") :][: len("YYYY-MM-DDThh-mm-ss")]  # the time in the main rollout's name
    candidates = sorted(f for f in everyone if f.name[len("rollout-") :] >= start and f != main)
    metas = {}  # the subagents' rollouts among them, and their first records
    for f in candidates:
        meta = _meta(f)
        if meta.get("parent_thread_id") and meta.get("id"):
            metas[f] = meta
    found, changed = {}, True  # a dict keeps the order they are found in
    while changed:  # parents come before their children, but repeat in case they do not
        changed = False
        for f, m in metas.items():
            if f not in found and m["parent_thread_id"] in threads:
                found[f] = True
                threads[m["id"]] = m["id"]
                changed = True
    return list(found)


def _load_thread(rows: list[dict], agent: str, role: str, session: Session) -> int:
    """Add one thread's calls; return how many of its compactions Codex logged no usage for. A call starts with the
    first output item after its input, and ends with the `token_count` event that gives its usage.

    Some billed calls have no such pair. A response with no output items is logged by its usage alone
    (`token_usage_record`, in releases that log it) before its token_count. A call whose turn ends first (the user
    aborts it while its tools run) gets no token_count: Codex adds its usage to the session's total, which the next
    token_count gives, so that call gets what the total gained besides the next call's own usage.

    A thread's rollout may start with the history the thread starts from (see `_own_start`): context of its first
    call, not calls, compactions or tool calls of its own."""
    meta = next((r.get("payload") or {} for r in rows if r.get("type") == "session_meta"), {})
    base = (meta.get("base_instructions") or {}).get("text") or ""  # the system prompt
    prefix, tools_logged = _prefix(rows, base)
    if agent == "main":
        session.tool_defs_logged = tools_logged
    # What the loop below keeps track of as it reads the records in order.
    context = Context()
    model = ""
    tools: dict[str, ToolCall] = {}
    call: Call | None = None  # the call whose response is being logged
    ended: Call | None = None  # a call whose turn ended before a token_count gave its usage
    closed: Call | None = None  # the call the last token_count closed, if only turn context was logged since
    record = None  # the last response's usage (token_usage_record), until a token_count or a compaction takes it
    # The session's total usage, as the last token_count gave it. A forked thread starts from its parent's total,
    # which its rollout need not give: unknown until its first token_count.
    last_total = None if meta.get("forked_from_id") else {}
    unlogged = 0  # remote compactions whose request has no usage in the log
    start = _own_start(rows, meta)
    for i, r in enumerate(rows):
        kind, p = r.get("type"), r.get("payload") or {}
        copied = i < start  # history the thread starts from
        quiet = kind in QUIET
        if call is not None and (kind == "compacted" or kind == "event_msg" and p.get("type") in TURN_EVENTS):
            # Its turn ended, or a compaction cut it short, before a token_count gave its usage.
            if ended is not None:  # an earlier such call, which got none: what it logged is only context
                ended.response.clear()
            ended, call = call, None
        if kind == "turn_context":
            model = p.get("model") or model
        elif kind == "token_usage_record" and not copied and p.get("thread_id") in (None, meta.get("id")):
            record = (p.get("usage") or {}, r.get("timestamp", ""))
        elif kind == "compacted":
            history = p.get("replacement_history")
            if copied:  # the parent's compaction, or the history the thread starts from
                pass
            elif record:  # the compaction request, logged by its usage alone
                keep, new = context.take()
                session.calls.append(Call(agent, model, _usage(record[0]), prefix, keep, new, role="auxiliary",
                                          time=r.get("timestamp", "")))
            elif closed and not _remote(history) and all(it.part != "response" or it.name == "text"
                                                         for it in closed.response):
                closed.role = "auxiliary"  # the call that wrote the summary, right before
            elif _remote(history):  # releases before token_usage_record log nothing of its request
                unlogged += 1
            record = None
            context.cut(0)
            if not copied:
                session.compactions += 1
            for h in history or []:
                for item in _items(h, agent, tools, [] if copied else session.tool_calls, base):
                    context.append(item)
            if not history:
                context.append(Item("summary", len(p.get("message") or "")))
        elif kind == "response_item":
            output = not copied and _is_output(p)
            if output and call is None:
                keep, new = context.take()
                call = Call(agent, model, Usage(), prefix, keep, new, role=role, time=r.get("timestamp", ""))
                session.calls.append(call)
            for item in _items(p, agent, tools, [] if copied else session.tool_calls, base):
                context.append(item)
                if output:
                    call.response.append(item)
        elif kind == "event_msg" and p.get("type") == "token_count":
            info = p.get("info") or {}
            total, last = info.get("total_token_usage"), info.get("last_token_usage")
            if not total or total == last_total:
                continue  # Codex repeats the event, or gives only rate limits: nothing new
            hidden = _hidden(last_total, total, last or {})
            last_total = total
            done = None  # the call whose usage this token_count gives
            if last and call is not None:
                done, call = call, None
            elif last and record:  # a response that logged no items
                keep, new = context.take()
                done = Call(agent, model, Usage(), prefix, keep, new, role=role, time=record[1])
                session.calls.append(done)
            elif last and ended is not None:  # the token_count of a call whose turn had just ended
                done, ended = ended, None
            # Otherwise the usage of calls this thread did not make: copied from the thread it was forked from.
            if done is not None:
                done.usage = _usage(last)
                record = None
                if hidden and ended is not None:  # what the total gained besides is the ended call's usage
                    ended.usage = _usage(hidden)
                    ended = None
                elif hidden:  # a billed call the log does not show: it re-sent at least the context so far
                    session.calls.insert(session.calls.index(done), Call(agent, done.model, _usage(hidden), prefix,
                                                                         done.keep, [], role=role, time=done.time))
                if ended is not None:  # it was cut short, unbilled: what it logged is context of the next call
                    ended.response.clear()
                    ended = None
                closed, quiet = done, True  # (quiet: this record does not reset `closed` below)
        if not quiet:
            closed = None
    return unlogged


def _prefix(rows: list[dict], base: str) -> tuple[list[Item], bool]:
    """What a thread's calls send before their messages, as far as the log does not show it as items: the tool
    definitions (releases before 0.170 log none) and the system prompt `base` (releases that do not repeat it as a
    developer message). Also whether the log keeps the tool definitions."""
    payloads = [r.get("payload") or {} for r in rows if r.get("type") == "response_item"]
    tools_logged = any(p.get("type") == "additional_tools" for p in payloads)
    base_in_messages = any(c.get("text") == base for p in payloads if p.get("role") == "developer"
                           for c in p.get("content") or [])
    prefix = []
    if not tools_logged:
        prefix.append(Item("tool_defs", None))
    if base and not base_in_messages:
        prefix.append(Item("system", len(base)))
    return prefix, tools_logged


def _own_start(rows: list[dict], meta: dict) -> int:
    """Where a thread's own records start. Before them, its rollout may hold the history it starts from: a forked
    thread's copy of its parent's records (with their calls, compactions and usage), a subagent's compacted history and
    the usage so far. A thread's own records start with its first turn; in a forked thread, its own turns are the
    ones newer than the thread (thread and turn ids are UUIDv7: ordered by time). When a call comes before any turn
    event (releases that log none), nothing is inherited; when ids are not UUIDv7, a forked thread's copied turns
    cannot be told from its own."""
    forked, born, seen = bool(meta.get("forked_from_id")), _uuid_time(meta.get("id")), False
    for i, r in enumerate(rows):
        p = r.get("payload") or {}
        if r.get("type") == "event_msg" and p.get("type") in STARTS:
            started = _uuid_time(p.get("turn_id"))
            if not forked or born is None or started is None or started >= born:
                return i
            seen = True
        elif not forked and r.get("type") == "response_item" and _is_output(p):
            return 0
    return len(rows) if seen else 0  # a forked thread that never ran a turn of its own


def _uuid_time(value) -> int | None:
    """The time (in milliseconds) a UUIDv7 starts with; None for another kind of id."""
    digits = value.replace("-", "") if isinstance(value, str) else ""
    if len(digits) != 32 or digits[12] != "7":
        return None
    try:
        return int(digits[:12], 16)
    except ValueError:
        return None


def _is_output(p: dict) -> bool:
    """Whether a response item is the model's output (which starts a call), rather than its input."""
    return p.get("type") in OUTPUT_TYPES or (p.get("type") == "message" and p.get("role") == "assistant")


def _hidden(before: dict | None, after: dict, last: dict) -> dict | None:
    """What the session's total usage gained besides the call's own: the usage of calls that got no token_count.
    None if it gained nothing more, or if the earlier total is unknown."""
    if before is None:
        return None
    gained = {k: (after.get(k) or 0) - (before.get(k) or 0) - (last.get(k) or 0) for k in USAGE_KEYS}
    if min(gained.values()) < 0 or not (gained["input_tokens"] or gained["output_tokens"]):
        return None  # nothing more, or a total that went down (a thread that started over)
    return gained


def _remote(history: list | None) -> bool:
    """Whether a compaction's new history holds an encrypted `compaction` item: the server compacted the history, and
    no call of the rollout wrote the summary."""
    return any(isinstance(h, dict) and h.get("type") == "compaction" for h in history or [])


def _usage(u: dict) -> Usage:
    """OpenAI counts cached and cache-written tokens inside input_tokens, and reasoning inside output_tokens."""
    total = u.get("input_tokens") or 0
    read = u.get("cached_input_tokens") or 0
    write = u.get("cache_write_input_tokens") or 0
    return Usage(fresh=max(0, total - read - write), cache_read=read, cache_write=write,
                 output=u.get("output_tokens") or 0, reasoning=u.get("reasoning_output_tokens"))


def _items(p: dict, agent: str, tools: dict[str, ToolCall], calls: list[ToolCall], base: str = ""):
    """The items of a rollout's response item. A tool call is added to `calls`; `base` is the system prompt, recognized
    when it is a message."""
    kind = p.get("type")
    if kind == "additional_tools":  # tool definitions, grouped in namespaces
        for namespace in p.get("tools") or []:
            for tool in namespace.get("tools") or [namespace]:
                yield Item("tool_defs", len(json.dumps(tool, ensure_ascii=False)), tool.get("name", ""),
                           namespace.get("name", ""))
    elif kind == "message":
        role = p.get("role")
        for c in p.get("content") or []:
            text = c.get("text") or ""
            if c.get("type") in ("input_image", "image"):
                yield Item("user", chars(c), "image")
            elif role == "assistant":
                yield Item("response", len(text), "text")
            elif role in ("developer", "system") and base and text == base:
                yield Item("system", len(text))
            elif role in ("developer", "system"):
                yield Item("instructions", len(text), _tag(text) or role)
            elif text.startswith(SUMMARY_START):
                yield Item("summary", len(text))
            elif _tag(text):
                yield Item("instructions", len(text), _tag(text))
            else:
                yield Item("user", len(text))
    elif kind == "agent_message":  # a task, a report or a note from one agent to another (its text may be encrypted)
        yield Item("agent_message", chars(p.get("content")), p.get("author") or "")
    elif kind == "reasoning":
        yield Item("reasoning", chars(p.get("summary")) + chars(p.get("content")))
    elif kind == "compaction":  # the summary, encrypted
        yield Item("summary", len(p.get("encrypted_content") or ""))
    elif kind in CALL_TYPES:
        # A function call's arguments, a custom tool call's input, or a local shell call's action.
        args = p.get("arguments") if "arguments" in p else p.get("input", p.get("action"))
        call = ToolCall(agent, p.get("name") or kind, canonical(args), label(args))
        tools[p.get("call_id")] = call
        calls.append(call)
        call.request = Item("response", chars(args), call.name, call.label)
        yield call.request
    elif kind in RESULT_TYPES:
        call = tools.get(p.get("call_id"))
        item = Item("tool_output", chars(p.get("output")), call.name if call else "", call.label if call else "")
        if call:
            call.output = item
        yield item
    else:  # web searches, and settings the harness passes on (configuration_update)
        yield Item("response" if kind in OUTPUT_TYPES else "instructions", chars(p), kind or "")


def _tag(text: str) -> str:
    """The kind of harness text, from its opening tag or heading: <environment_context>, # AGENTS.md ..."""
    m = re.match(r"\s*<([A-Za-z_ -]+)>", text)
    if m:
        return NAMES.get(m.group(1), m.group(1).replace("_", " "))
    return "AGENTS.md files" if text.startswith("# AGENTS.md") else ""
