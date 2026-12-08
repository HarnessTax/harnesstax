"""Pi: where it keeps sessions, the tree of a session's entries, its summaries, and the extension: what it records
of each provider's requests, and how it runs HarnessTax."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from make_logs import pi_message, pi_reply, pi_usage, pi_user, write
from test_report import every_kind_of_row

from harnesstax import logs, report
from harnesstax.adapters import pi
from harnesstax.analysis import analyze
from harnesstax.formatting import BOLD, END, PALETTES, foreground
from harnesstax.split import split

HEADER = {"type": "session", "version": 3, "id": "p", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/w"}
EXTENSION = Path(__file__).resolve().parent.parent / "integrations" / "pi" / "harnesstax.ts"


def contexts(session):
    """The messages each main call sent after its prefix, rebuilt from the calls' changes."""
    messages, calls = [], []
    for c in session.calls:
        if c.agent == "main":
            del messages[c.keep :]
            messages.extend(c.new)
            if c.role == "main":
                calls.append(list(messages))
    return calls


def sent(session):
    """The lengths of the messages each main call sent after its prefix."""
    return [[it.chars for it in messages] for messages in contexts(session)]


def adds_up(session):
    """Whether each call's parts add up to its input tokens."""
    return all(abs(sum(c.tokens.values()) - s.usage.input) < 1e-6 for c, s in zip(split(session).calls, session.calls)
               if s.usage.input)


def test_find_names_the_project_folder_as_pi_does(tmp_path, monkeypatch):
    """Pi drops the first separator of the absolute path, and makes every other separator and colon a dash."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "~/agent")
    log = write(tmp_path / "agent" / "sessions" / "--w-a-b-c-d--" / "2026_p.jsonl", [{"type": "session", "id": "p"}])
    assert pi.find("/w/a:b/c\\d/") == log
    assert pi.find("/w/a:b/x/../c\\d") == log
    assert pi.find("/w/a/b/c/d/e") is None
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "")  # empty: Pi's own folder
    assert pi.sessions_dir() == tmp_path / ".pi" / "agent" / "sessions"


def test_going_back_to_an_entry_of_another_branch_sends_its_path(tmp_path):
    """/tree back to the end of a branch left earlier: the request sends that branch, not the one just left."""
    rows = [HEADER,
            pi_user("e1", None, "a" * 1000), pi_reply("e2", "e1", "b", pi_usage(400)),
            pi_user("e3", "e2", "c" * 900), pi_reply("e4", "e3", "dd", pi_usage(300, 400)),  # branch A
            pi_user("e5", "e2", "e" * 1500), pi_reply("e6", "e5", "fffff", pi_usage(500, 400)),  # branch B
            pi_user("e7", "e4", "g" * 30), pi_reply("e8", "e7", "h", pi_usage(20, 700))]  # back on A
    s = pi.load(write(tmp_path / "2026_p.jsonl", rows))
    assert sent(s) == [[1000], [1000, 1, 900], [1000, 1, 1500], [1000, 1, 900, 2, 30]]
    last = s.calls[3]
    assert last.keep == 2 and last.new[0] is s.calls[1].new[1]  # branch A's message, as its first request sent it
    assert split(s).items[last.new[0]].sends == 2 and adds_up(s)


def test_a_compaction_can_keep_entries_from_before_the_previous_one(tmp_path):
    """A second compaction keeps entries from its first kept one on, here from before the first compaction: the
    context then holds them, the first summary, and what came after it, as Pi builds it."""
    def compaction(uid, parent, first, summary):
        return {"type": "compaction", "id": uid, "parentId": parent, "timestamp": "2026-01-01T00:00:00Z",
                "summary": summary, "firstKeptEntryId": first, "tokensBefore": 0, "usage": pi_usage(300, out=50)}
    rows = [HEADER,
            pi_user("e1", None, "a" * 100), pi_reply("e2", "e1", "b" * 10, pi_usage(100)),
            pi_user("e3", "e2", "c" * 200), pi_reply("e4", "e3", "d" * 20, pi_usage(100, 100)),
            compaction("c5", "e4", "e3", "s" * 50),
            pi_user("e6", "c5", "e" * 300), pi_reply("e7", "e6", "f" * 30, pi_usage(200, 100)),
            compaction("c8", "e7", "e4", "t" * 60),
            pi_user("e9", "c8", "g" * 400), pi_reply("e10", "e9", "h", pi_usage(300))]
    s = pi.load(write(tmp_path / "2026_p.jsonl", rows))
    assert [c.role for c in s.calls] == ["main", "main", "auxiliary", "main", "auxiliary", "main"]
    assert sent(s)[-2:] == [[50, 200, 20, 300], [60, 20, 50, 300, 30, 400]]
    assert s.compactions == 2 and adds_up(s)


def test_the_summary_of_a_branch_left_is_a_call_of_its_own(tmp_path):
    """/tree with a summary: Pi asks the model to summarize the branch left, and logs that request's usage in the
    branch_summary entry; the summary then opens the new branch's context."""
    rows = [HEADER,
            pi_user("e1", None, "a" * 3000), pi_reply("e2", "e1", "b" * 300, pi_usage(1000)),
            pi_user("e3", "e2", "c" * 3000), pi_reply("e4", "e3", "d" * 300, pi_usage(1100, 1000)),
            {"type": "branch_summary", "id": "e5", "parentId": "e2", "timestamp": "2026-01-01T00:00:05Z",
             "fromId": "e4", "summary": "s" * 200, "usage": pi_usage(2200, out=400)},
            pi_user("e6", "e5", "e" * 3000), pi_reply("e7", "e6", "f" * 300, pi_usage(1100, 1200))]
    s = pi.load(write(tmp_path / "2026_p.jsonl", rows))
    assert [c.role for c in s.calls] == ["main", "main", "auxiliary", "main"]
    summary = s.calls[2]
    assert summary.model == "claude-opus-4-8" and (summary.usage.input, summary.usage.output) == (2200, 400)
    assert sent(s)[-1] == [3000, 300, 200, 3000]
    assert sum(c.usage.input for c in s.calls) == 1000 + 2100 + 2200 + 2300 and adds_up(s)


def test_the_messages_a_compaction_retains_are_those_sent_before(tmp_path):
    """A compaction can hold the messages it keeps (retainedTail): those of the entries before it. They are the
    items earlier requests sent, sent again, and a tool that called a model itself does not call it again."""
    result = {"role": "toolResult", "toolCallId": "t1", "toolName": "subagent",
              "content": [{"type": "text", "text": "found it"}], "usage": pi_usage(5000, out=800)}
    copied = {"role": "assistant", "content": [{"type": "toolCall", "id": "t9", "name": "bash",
                                                "arguments": {"command": "ls"}}]}  # held by no entry
    rows = [HEADER,
            pi_user("e1", None, "go"),
            pi_message("e2", "e1", {"role": "assistant", "model": "claude-opus-4-8", "usage": pi_usage(1000),
                                    "content": [{"type": "toolCall", "id": "t1", "name": "subagent",
                                                 "arguments": {"task": "find it"}}]}),
            pi_message("e3", "e2", result),
            {"type": "compaction", "id": "c4", "parentId": "e3", "timestamp": "2026-01-01T00:00:04Z",
             "summary": "s" * 100, "firstKeptEntryId": "e3", "tokensBefore": 0, "retainedTail": [result, copied],
             "usage": pi_usage(1200, out=100)},
            pi_user("e5", "c4", "and now?"), pi_reply("e6", "e5", "done", pi_usage(300, 1000))]
    s = pi.load(write(tmp_path / "2026_p.jsonl", rows))
    assert [(c.agent, c.role) for c in s.calls] == [
        ("main", "main"), ("tool-1", "subagent"), ("main", "auxiliary"), ("main", "main")]
    after = s.calls[3]
    assert [it.part for it in after.new] == ["summary", "tool_output", "response", "user"]
    assert after.new[1] is s.tool_calls[0].output and len(s.tool_calls) == 1
    assert sum(c.usage.input for c in s.calls) == 1000 + 5000 + 1200 + 1300 and adds_up(s)


def test_a_retained_message_is_sent_once(tmp_path):
    """Two equal messages a compaction retains are two entries, not one twice. A later compaction of the older kind,
    which keeps entries from before it, sends it as its summary only, as Pi does: its retained messages are among
    the entries kept."""
    def compaction(uid, parent, summary, **fields):
        return {"type": "compaction", "id": uid, "parentId": parent, "timestamp": "2026-01-01T00:00:00Z",
                "summary": summary, "tokensBefore": 0, "usage": pi_usage(400, out=50), **fields}
    rows = [HEADER, pi_user("e1", None, "q" * 5), pi_reply("e2", "e1", "r" * 3, pi_usage(300)),
            pi_user("e3", "e2", "q" * 5)]  # the same message as e1
    tail = [r["message"] for r in rows[1:]]
    rows += [compaction("c4", "e3", "s" * 40, firstKeptEntryId="e1", retainedTail=tail),
             pi_user("e5", "c4", "t" * 7), pi_reply("e6", "e5", "u" * 2, pi_usage(200, 300)),
             compaction("c7", "e6", "v" * 60, firstKeptEntryId="e3"),
             pi_user("e8", "c7", "w" * 9), pi_reply("e9", "e8", "x", pi_usage(300, 200))]
    s = pi.load(write(tmp_path / "2026_p.jsonl", rows))
    assert sent(s)[1:] == [[40, 5, 3, 5, 7], [60, 5, 40, 7, 2, 9]]
    assert all(len(set(map(id, messages))) == len(messages) for messages in contexts(s)) and adds_up(s)


def one_call(tmp_path, session_id, year=2026):
    """A session with one call, in `year`: after what the extension recorded at the start of 2026, or now."""
    rows = [{**HEADER, "id": session_id}, pi_user("e1", None, "list the files", f"{year}-06-01T00:00:01Z"),
            pi_reply("e2", "e1", "a.py", pi_usage(2000), f"{year}-06-01T00:00:02Z")]
    return pi.load(write(tmp_path / f"2026_{session_id}.jsonl", rows))


def test_a_recorded_tool_is_named_in_any_provider_shape_and_an_empty_record_is_unknown(tmp_path, monkeypatch):
    """Tools keep each provider's shape, whose name may sit inside `function`, `custom` or `toolSpec`. A record with
    neither tools nor a system prompt (a request the extension could not read) leaves the prefix unknown: it does
    not mean that the session declared no tools."""
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    tools = [{"type": "function", "function": {"name": "read"}}, {"type": "custom", "custom": {"name": "apply_patch"}},
             {"toolSpec": {"name": "bash"}}, {"type": "function", "name": "edit"}]
    write(tmp_path / "home" / "pi" / "p.jsonl", [{"time": "2026-01-01T00:00:00Z", "system": "Be brief.",
                                                  "tools": tools}])
    s = one_call(tmp_path, "p")
    assert [(it.part, it.name) for it in s.calls[0].prefix] == [("tool_defs", name) for name in (
        "read", "apply_patch", "bash", "edit")] + [("system", "")]
    assert analyze(s, split(s))["tools"]["declared"] == 4

    write(tmp_path / "home" / "pi" / "q.jsonl", [{"time": "2026-01-01T00:00:00Z", "system": "", "tools": []}])
    s = one_call(tmp_path, "q")
    r = analyze(s, split(s))
    assert [it.part for it in s.calls[0].prefix] == ["harness_prompt"]
    assert r["tools"]["declared"] is None and "found no system prompt" in r["notes"][0]


@pytest.fixture(scope="module")
def node(tmp_path_factory):
    """A command that runs the extension in Node, as Pi would, for a list of actions (see drive.mjs); skipped
    without a Node that runs TypeScript (22.6 on). The extension's one import that is not Node's own, Pi's
    terminal kit, gets a stub (pi-tui.mjs), whose text is one column a character, escape codes aside, as in Pi.
    /ht shows its panel `width` columns wide (1,000 unless an action gives one), with Pi's theme named `theme`
    (none unless an action gives one)."""
    node = shutil.which("node")
    folder = tmp_path_factory.mktemp("node")
    (folder / "probe.ts").write_text("const n: number = 1;\n")
    probe = [str(folder / "probe.ts")]
    flags = next((f for f in ([], ["--experimental-strip-types"])
                  if node and subprocess.run([node, *f, *probe], capture_output=True).returncode == 0), None)
    if flags is None:
        pytest.skip("no Node that runs TypeScript")
    (folder / "pi-tui.mjs").write_text(r"""
export const Key = { enter: "enter", escape: "escape" };
export const matchesKey = (data, key) => data === key;
const COLOR = /\x1b\[[0-9;]*m/g;
export const visibleWidth = (text) => text.replace(COLOR, "").length;
export function truncateToWidth(text, width, ellipsis) { // its escape codes kept
  if (visibleWidth(text) <= width) return text;
  let out = "", n = 0;
  for (const piece of text.split(/(\x1b\[[0-9;]*m)/)) {
    if (piece.startsWith("\x1b[")) out += piece;
    else for (const ch of piece) if (n < width - ellipsis.length) { out += ch; n++; }
  }
  return out + ellipsis;
}
""")
    (folder / "hooks.mjs").write_text(
        "export async function resolve(specifier, context, next) {\n"
        "  if (specifier === '@earendil-works/pi-tui')\n"
        "    return { shortCircuit: true, url: new URL('./pi-tui.mjs', import.meta.url).href };\n"
        "  return next(specifier, context);\n}\n")
    (folder / "register.mjs").write_text("import { register } from 'node:module';\n"
                                         "register('./hooks.mjs', import.meta.url);\n")
    (folder / "drive.mjs").write_text("""\
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [extension, actions] = process.argv.slice(2);
const { default: factory } = await import(pathToFileURL(extension).href);
const handlers = {}, commands = {};
factory({ on: (event, handler) => { handlers[event] = handler; },
          registerCommand: (name, command) => { commands[name] = command; } });
const print = (value) => console.log(JSON.stringify(value));
let width = 1000;
const ui = { notify: () => {}, setStatus: (_key, text) => print({ status: text }),
  custom: async (make) => print({ shown: make(null, { fg: (_color, text) => text }, null, () => {}).render(width) }) };
for (const a of JSON.parse(readFileSync(actions, "utf8"))) {
  width = a.width ?? 1000;
  ui.theme = a.theme === undefined ? undefined : { name: a.theme };
  const ctx = { hasUI: true, ui, sessionManager: { getSessionId: () => a.session, getSessionFile: () => a.file } };
  if (a.payload) await handlers.before_provider_request({ type: "before_provider_request", payload: a.payload }, ctx);
  else if (a.command) await commands[a.command].handler(a.args ?? "", ctx);
  else await handlers[a.event]({ type: a.event, reason: a.reason }, ctx);
}
setTimeout(() => print({ alive: true }), 300); // what failed to start in the background has failed by then
""")

    def run(actions, env, cwd=None, extension=EXTENSION):
        (folder / "actions.json").write_text(json.dumps(actions))
        out = subprocess.run([node, *flags, "--no-warnings", "--import", str(folder / "register.mjs"),
                              str(folder / "drive.mjs"), str(extension), str(folder / "actions.json")],
                             capture_output=True, text=True, env=env, cwd=cwd, timeout=120)
        return out.returncode, [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    return run


SYSTEM = "You are Pi, a coding agent."
NAMES = ["read", "bash"]
SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}}
OPENAI_TOOLS = [{"type": "function", "function": {"name": n, "parameters": SCHEMA}} for n in NAMES]
RESPONSES_TOOLS = [{"type": "function", "name": n, "parameters": SCHEMA} for n in NAMES]
USER = {"role": "user", "content": "list the files"}
# A request of each of Pi's provider APIs, as Pi builds it, with the system prompt and the tools read and bash.
PAYLOADS = {
    "anthropic": {"system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                  "messages": [USER], "tools": [{"name": n, "input_schema": SCHEMA} for n in NAMES]},
    "openai-completions": {"messages": [{"role": "system", "content": SYSTEM}, USER], "tools": OPENAI_TOOLS},
    "mistral": {"messages": [{"role": "system", "content": SYSTEM}, USER], "tools": OPENAI_TOOLS},
    "openai-responses": {"input": [{"role": "developer", "content": SYSTEM}, USER], "tools": RESPONSES_TOOLS},
    "codex": {"instructions": SYSTEM, "input": [USER], "tools": RESPONSES_TOOLS},
    "google": {"contents": [{"role": "user", "parts": [{"text": "list the files"}]}],
               "config": {"systemInstruction": SYSTEM,
                          "tools": [{"functionDeclarations": [{"name": n, "parametersJsonSchema": SCHEMA}
                                                              for n in NAMES]}]}},
    "bedrock": {"system": [{"text": SYSTEM}, {"cachePoint": {"type": "default"}}], "messages": [USER],
                "toolConfig": {"tools": [{"toolSpec": {"name": n, "inputSchema": {"json": SCHEMA}}} for n in NAMES]}},
    "pi-messages": {"context": {"systemPrompt": SYSTEM, "messages": [USER],
                                "tools": [{"name": n, "parameters": SCHEMA} for n in NAMES]}},
    "deferred": {"input": [{"role": "developer", "content": SYSTEM}, USER,  # bash loaded during the session
                           {"type": "additional_tools", "role": "developer", "tools": RESPONSES_TOOLS[1:]}],
                 "tools": RESPONSES_TOOLS[:1]},
}


def test_the_extension_records_the_prompt_of_each_providers_requests(tmp_path, monkeypatch, node):
    """Whichever provider Pi calls, the record holds the system prompt and each tool, which the report then names."""
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    code, _ = node([{"session": name, "payload": payload} for name, payload in PAYLOADS.items()],
                   {"HARNESSTAX_HOME": str(tmp_path / "home")})
    assert code == 0
    for name in PAYLOADS:
        prefix = one_call(tmp_path, name, year=2999).calls[0].prefix
        assert [it.name for it in prefix[:-1]] == NAMES and prefix[-1].chars == len(SYSTEM), name


def test_only_you_may_read_what_the_extension_records(tmp_path, node):
    """The record holds your system prompt and tools: the extension makes its folders for you alone."""
    home = tmp_path / "home"
    code, _ = node([{"session": "s", "payload": PAYLOADS["anthropic"]}], {"HARNESSTAX_HOME": str(home)})
    assert code == 0 and (home / "pi" / "s.jsonl").exists()
    assert [folder.stat().st_mode & 0o777 for folder in (home, home / "pi")] == [0o700, 0o700]


def test_the_extension_runs_this_repository_from_the_users_project(tmp_path, node):
    """/ht runs the repository's code through its launcher, in Pi's working directory: the user's project, whose own
    json.py must not take the place of Python's."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "json.py").write_text("raise SystemExit('the project json.py ran')\n")
    log = write(tmp_path / "2026_p.jsonl", [HEADER, pi_user("e1", None, "hi"),
                                            pi_reply("e2", "e1", "hello", pi_usage(900))])
    code, out = node([{"command": "ht", "file": str(log)}],
                     {"PATH": os.environ["PATH"], "HARNESSTAX_HOME": str(tmp_path / "home")}, cwd=project)
    assert code == 0 and "Where the cost goes" in "\n".join(out[0]["shown"])


def test_the_extension_does_not_end_pi_when_it_cannot_run_harnesstax(tmp_path, node):
    """With no python3 (and no harnesstax) to run: /ht shows why, the footer stays as it was, and the reports that
    run in the background after a compaction and at exit fail quietly, where an unheard error would end Pi."""
    (tmp_path / "bin").mkdir()  # the only folder on PATH: nothing to run
    log = write(tmp_path / "2026_p.jsonl", [HEADER, pi_user("e1", None, "hi"),
                                            pi_reply("e2", "e1", "hello", pi_usage(900))])
    code, out = node([{"command": "ht", "file": str(log)}, {"event": "agent_end", "file": str(log)},
                      {"event": "session_compact", "file": str(log)},
                      {"event": "session_shutdown", "reason": "quit", "file": str(log)}],
                     {"PATH": str(tmp_path / "bin"), "HARNESSTAX_HOME": str(tmp_path / "home")})
    assert code == 0 and out[-1] == {"alive": True}
    assert "ENOENT" in out[0]["shown"][0] and not any("status" in o for o in out)


def test_sessions_in_a_folder_pi_was_told_to_use_are_found(tmp_path, monkeypatch):
    agent, flat = tmp_path / "agent", tmp_path / "flat"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent))
    monkeypatch.delenv("PI_CODING_AGENT_SESSION_DIR", raising=False)
    agent.mkdir()
    (agent / "settings.json").write_text(json.dumps({"sessionDir": str(flat)}))
    log = write(flat / "2026-01-01T00-00-00-000Z_abc.jsonl", [
        {"type": "session", "id": "abc", "cwd": "/w", "timestamp": "2026-01-01T00:00:00Z"},
        pi_user("u1", None, "hi"),
    ])
    assert pi.sessions() == [log]
    assert pi.find("/w") == log and pi.find("/elsewhere") is None
    assert logs.find_id("abc", "pi") == [log]  # what --session-id finds
    (agent / "settings.json").write_text(json.dumps({"sessionDir": "relative/folder"}))  # one per project: not searched
    assert pi.sessions() == []


def test_a_session_the_extension_did_not_record_says_only_that(tmp_path, monkeypatch):
    """The extension may run in other sessions, or later: the note says what it did in this one."""
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    [note] = one_call(tmp_path, "unrecorded").notes
    assert note == ("Pi does not log its system prompt and tool definitions, and the harnesstax extension for Pi did "
                    "not record them in this session; their size is estimated from the first call.")


# The end of an overview as `harnesstax all` prints it: where its dashboard is, on lines it never wraps.
DASHBOARD = ["Dashboard", "  Link: http://127.0.0.1:4829/aVeryLongSecretTokenToOpenTheDashboard/",
             "  File: /home/me/dashboard.html",
             "    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:4829:127.0.0.1:4829 me@10.0.0.1"]
# Rows of a report, as it wraps them at 64 columns.
REPORT = ["$161.83 at API prices · 1,071 model calls · 11 subagents ·", "  2 compactions", "",
          "Where the cost goes                                 cost  % cost",
          "  Prefix                 █▌                       $12.41      8%",
          "    System prompt                                  $0.62     <1%",
          "  Output (48% reasoning) ███████▎                 $58.74     36%", "",
          "Notes",
          "  - Part of the input is not in the log: the harness sent text",
          "    that its log does not keep.", ""]


def test_a_narrow_panel_wraps_the_report_again_and_keeps_the_dashboards_lines_whole(tmp_path, node):
    """Pi's panel can be narrower than the report's 64 columns, and a row wider than the panel stops Pi. The report's
    lines are wrapped again as the report wraps them (never between a number and its word, nor inside an item), not
    its rows, which left a word or two on rows of their own; a table gives up the spaces it can spare between its
    columns, which stay aligned. The lines of the dashboard (a link, a file, a command to copy) stay one row each,
    cut only where nothing else fits; a panel as wide as the report shows the report as it is."""
    extension = tmp_path / "integrations" / "pi" / "harnesstax.ts"
    extension.parent.mkdir(parents=True)
    shutil.copy(EXTENSION, extension)
    (tmp_path / "integrations" / "run_harnesstax.py").write_text(f"print({chr(10).join(REPORT + DASHBOARD)!r})\n")
    code, out = node([{"command": "ht", "args": "all", "width": 56}, {"command": "ht", "args": "all", "width": 90}],
                     {"PATH": os.environ["PATH"]}, extension=extension)
    narrow, wide = out[0]["shown"], out[1]["shown"]
    assert code == 0 and all(len(row) <= 56 for row in narrow)
    assert narrow[:11] == ["$161.83 at API prices · 1,071 model calls ·", "  11 subagents · 2 compactions", "",
                           "Where the cost goes                         cost  % cost",
                           "  Prefix                 █▌               $12.41      8%",
                           "    System prompt                          $0.62     <1%",
                           "  Output (48% reasoning) ███████▎         $58.74     36%", "",
                           "Notes",
                           "  - Part of the input is not in the log: the harness",
                           "    sent text that its log does not keep."]
    assert {len(row) for row in narrow[3:7]} == {56}  # the table's columns still line up
    end = narrow[narrow.index("Dashboard") + 1:-2]  # (then a blank row and the line that says how to close)
    assert len(end) == len(DASHBOARD) - 1 and end[1] == DASHBOARD[2]  # one row each; the file's fits
    assert end[0].endswith("…") and end[2].endswith("…") and DASHBOARD[1].startswith(end[0][:-1])
    assert wide == REPORT + DASHBOARD + ["", "Enter or Esc to close"]


def test_the_panel_asks_for_colors_in_pis_theme_and_keeps_them_on_a_narrow_panel(tmp_path, node):
    """The extension reads the report through a pipe, where it has no colors unless asked (HARNESSTAX_COLOR): in the
    palette of Pi's own dark or light theme, else in the one for a background nobody knows. As wide as the report,
    the panel shows its colored lines as they are. Narrower, it measures and wraps the text without its escape codes,
    row for row as it wraps the plain report, and puts the colors back: each bar keeps its group's color, a title
    stays bold. The bar of the whole cost, as wide as the report, is left out there."""
    colored, plain = report.render(every_kind_of_row(), "light"), report.render(every_kind_of_row())
    extension = tmp_path / "integrations" / "pi" / "harnesstax.ts"
    extension.parent.mkdir(parents=True)
    shutil.copy(EXTENSION, extension)
    asked = tmp_path / "asked.txt"

    def shown(text, actions):
        """What the panel shows of `text`, printed by a stand-in for harnesstax, for each action."""
        (tmp_path / "integrations" / "run_harnesstax.py").write_text(
            f"import os\nopen({str(asked)!r}, 'a').write(os.environ.get('HARNESSTAX_COLOR', '?') + ' ')\n"
            f"print({text!r})\n")
        code, out = node(actions, {"PATH": os.environ["PATH"]}, extension=extension)
        assert code == 0
        return [o["shown"] for o in out if "shown" in o]  # (the driver's last line says it is still alive)

    themes = [{"command": "ht", "file": "s.jsonl", "theme": "light", "width": 90},
              {"command": "ht", "args": "all", "theme": "dark"}, {"command": "ht", "file": "s.jsonl", "theme": "nord"},
              {"command": "ht", "file": "s.jsonl"}]
    wide = shown(colored, themes)[0]
    assert asked.read_text().split() == ["light", "dark", "unknown", "unknown"]
    assert wide == colored.splitlines() + ["", "Enter or Esc to close"]
    narrow = shown(colored, [{"command": "ht", "file": "s.jsonl", "width": 56}])[0]
    assert [re.sub(r"\x1b\[[0-9;]*m", "", row) for row in narrow] == shown(plain, [{"command": "ht", "width": 56,
                                                                                     "file": "s.jsonl"}])[0]
    assert max(len(re.sub(r"\x1b\[[0-9;]*m", "", row)) for row in narrow) == 56
    prefix = foreground(PALETTES["light"]["prefix"])
    head = next(i for i, row in enumerate(narrow) if row.startswith(f"{BOLD}Where the cost goes"))
    # (8 columns of spaces fewer between the bars and the amounts, as the report leaves them: plain)
    assert narrow[head + 1] == f"  {BOLD}Prefix{END}{' ' * 17}{prefix}████▋{END}{' ' * 13}$4.29     23%"
    assert narrow[head - 1] == ""  # no bar of the whole cost
    assert all(re.findall(r"\x1b\[[0-9;]*m", row)[-1:] in ([], [END]) for row in narrow)  # no color left open
