"""Each adapter on a small, hand-written session log."""

import json
import shutil
import signal
import subprocess

import pytest
from make_logs import cc_assistant, cc_usage, cc_user, codex_row, codex_text, pi_message, pi_usage, token_count, write

from harnesstax import prices
from harnesstax.adapters import can_read_zst, claude_code, codex, label, pi
from harnesstax.analysis import analyze
from harnesstax.split import split


def test_claude_code_chain_compaction_and_subagent(tmp_path):
    shape = {"system": [{"type": "text", "text": "You are an agent." * 20}],
             "tools": [{"name": "Bash", "description": "run" * 50}, {"name": "WebFetch", "description": "x" * 400}]}
    rows = [
        {"type": "api-request-shape", "shapeHash": "h1", "shape": shape, "timestamp": "2026-01-01T00:00:00Z"},
        cc_user("u-01", None, "fix the bug"),
        {"type": "attachment", "uuid": "a-02", "parentUuid": "u-01", "timestamp": "2026-01-01T00:00:02Z",
         "attachment": {"type": "skill_listing"}, "rendered": [{"content": "skills: " + "s" * 300}]},
        cc_assistant("x-03", "a-02", "r1", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                     cc_usage(write5m=900)),
        cc_user("u-05", "x-03", [{"type": "tool_result", "tool_use_id": "t1", "content": "file.py\n" * 50}]),
        cc_assistant("x-06", "u-05", "r2", {"type": "text", "text": "done"}, cc_usage(read=900, write5m=200)),
        {"type": "system", "subtype": "compact_boundary", "uuid": "c-07", "parentUuid": None,
         "timestamp": "2026-01-01T00:00:07Z"},
        cc_user("u-08", "c-07", "summary of the work so far", isCompactSummary=True),
        cc_user("u-09", "u-08", "now add a test"),
        cc_assistant("x-10", "u-09", "r3", {"type": "text", "text": "ok"}, cc_usage(read=700, write5m=50)),
    ]
    rows = rows[5:] + rows[:5]  # the file need not be in conversation order
    path = write(tmp_path / "s1.jsonl", rows)
    write(tmp_path / "s1" / "subagents" / "agent-abc.jsonl", [
        cc_user("v-01", None, "look around"),
        cc_assistant("y-02", "v-01", "q1", {"type": "text", "text": "seen"}, cc_usage(fresh=300)),
    ])
    (tmp_path / "s1" / "subagents" / "agent-abc.meta.json").write_text(json.dumps({"agentType": "Explore"}))

    s = claude_code.load(path)
    assert [c.agent for c in s.calls] == ["main", "main", "main", "abc"]
    assert s.compactions == 1 and s.tool_defs_logged
    first, second, third = s.calls[:3]
    assert [it.part for it in first.new] == ["user", "instructions"]
    assert [it.part for it in second.new] == ["response", "tool_output"] and second.keep == 2
    assert [it.part for it in third.new] == ["summary", "user"] and third.keep == 0
    assert s.tool_calls[0].output is second.new[1]
    report = analyze(s, split(s))
    assert [t["name"] for t in report["tools"]["never_called"]] == ["WebFetch"]
    assert report["subagents"]["by_type"]["Explore"]["calls"] == 1


def test_codex_calls_compaction_and_tool_definitions(tmp_path):
    u1 = {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 50, "reasoning_output_tokens": 20}
    u2 = {"input_tokens": 1300, "cached_input_tokens": 1000, "output_tokens": 400, "reasoning_output_tokens": 0}
    u3 = {"input_tokens": 600, "cached_input_tokens": 0, "output_tokens": 30, "reasoning_output_tokens": 0}
    rows = [
        codex_row("session_meta", {"id": "abc", "cwd": "/w", "base_instructions": {"text": "You are Codex." * 10}}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", {"type": "additional_tools", "tools": [
            {"type": "namespace", "name": "functions", "tools": [{"name": "exec", "description": "e" * 500},
                                                                {"name": "wait", "description": "w" * 100}]}]}),
        codex_row("response_item", codex_text("developer", "You are Codex." * 10)),
        codex_row("response_item", {"type": "message", "role": "user",
                                    "content": [{"type": "input_text",
                                                 "text": "<environment_context>cwd</environment_context>"},
                                                {"type": "input_text", "text": "list the files"}]}),
        codex_row("response_item", {"type": "reasoning", "summary": [], "encrypted_content": None}),
        codex_row("response_item", {"type": "function_call", "name": "exec", "arguments": "{\"cmd\": \"ls\"}",
                                    "call_id": "c1"}),
        token_count({"input_tokens": 1000}, u1),
        token_count({"input_tokens": 1000}, u1),  # Codex repeats the event; it is one call
        codex_row("response_item", {"type": "function_call_output", "call_id": "c1", "output": "a.py\nb.py\n" * 30}),
        codex_row("response_item", codex_text("assistant", "# Summary")),
        token_count({"input_tokens": 2300}, u2),
        codex_row("compacted", {"message": "summary", "replacement_history": [
            codex_text("user", "list the files"),
            codex_text("user", "Another language model started to solve this problem... summary")]}),
        codex_row("response_item", codex_text("assistant", "Done.")),
        token_count({"input_tokens": 2900}, u3),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-abc.jsonl", rows))
    assert len(s.calls) == 3 and s.compactions == 1
    assert [c.role for c in s.calls] == ["main", "auxiliary", "main"]
    assert s.calls[0].usage.fresh == 1000 and s.calls[1].usage.cache_read == 1000
    assert s.tool_defs_logged and s.calls[0].prefix == []  # tools and system prompt are messages in this release
    assert [it.part for it in s.calls[2].new] == ["user", "summary"]
    report = analyze(s, split(s))
    assert [t["name"] for t in report["tools"]["never_called"]] == ["wait"]


def test_codex_compaction_logged_by_usage_alone(tmp_path):
    """Releases that log `token_usage_record`: the compaction request has no items and no token_count of its own."""
    u1 = {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 5, "reasoning_output_tokens": 0}
    u2 = {"input_tokens": 1020, "cached_input_tokens": 1000, "output_tokens": 40, "reasoning_output_tokens": 0}
    rows = [
        codex_row("session_meta", {"id": "abc", "cwd": "/w"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "say ok")),
        codex_row("response_item", codex_text("assistant", "ok")),
        codex_row("token_usage_record", {"usage": u1}),
        token_count({"input_tokens": 1000}, u1),
        codex_row("token_usage_record", {"usage": u2}),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "say ok"),
            {"type": "compaction", "encrypted_content": "x" * 300}]}),
        token_count({"input_tokens": 1000}, {"input_tokens": 0, "output_tokens": 0}),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-abc.jsonl", rows))
    assert [c.role for c in s.calls] == ["main", "auxiliary"] and s.compactions == 1
    assert s.calls[0].usage.fresh == 1000 and s.calls[1].usage.cache_read == 1000


def test_pi_tree_branch_and_compaction(tmp_path):
    rows = [
        {"type": "session", "version": 3, "id": "p1", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/w"},
        pi_message("e1", None, {"role": "user", "content": [{"type": "text", "text": "hello there"}]}),
        pi_message("e2", "e1", {"role": "assistant", "model": "claude-opus-4-8", "usage": pi_usage(800),
                                "content": [{"type": "toolCall", "id": "k1", "name": "bash",
                                             "arguments": {"command": "ls"}}]}),
        pi_message("e3", "e2", {"role": "toolResult", "toolCallId": "k1", "toolName": "bash",
                                "content": [{"type": "text", "text": "x.py\n" * 40}]}),
        pi_message("e4", "e3", {"role": "assistant", "model": "claude-opus-4-8", "usage": pi_usage(10, 900),
                                "content": [{"type": "text", "text": "one file"}]}),
        # The user goes back to e1 and asks something else: the context drops e2-e4.
        pi_message("e5", "e1", {"role": "user", "content": [{"type": "text", "text": "never mind"}]}),
        pi_message("e6", "e5", {"role": "assistant", "model": "claude-opus-4-8", "usage": pi_usage(50, 800),
                                "content": [{"type": "text", "text": "sure"}]}),
        {"type": "compaction", "id": "e7", "parentId": "e6", "summary": "they said hello", "firstKeptEntryId": "e5",
         "usage": pi_usage(900)},
        pi_message("e8", "e7", {"role": "assistant", "model": "claude-opus-4-8", "usage": pi_usage(200),
                                "content": [{"type": "text", "text": "hi"}]}),
    ]
    s = pi.load(write(tmp_path / "2026_p1.jsonl", rows))
    assert [c.role for c in s.calls] == ["main", "main", "main", "auxiliary", "main"]
    branch = s.calls[2]
    assert branch.keep == 1 and [it.part for it in branch.new] == ["user"]
    after = s.calls[4]
    assert after.keep == 0 and [it.part for it in after.new] == ["summary", "user", "response"]
    assert s.compactions == 1
    assert s.calls[3].model == "claude-opus-4-8"  # Pi's compaction entry names no model: the session's is used
    result = split(s)
    assert sum(c.total for c in result.calls) > 0 and not result.unpriced


def test_claude_code_rewind_keeps_what_the_branch_shares(tmp_path):
    """A request after the user rewinds keeps the entries up to the branch point and adds only the new ones."""
    rows = [
        cc_user("u-01", None, "first question"),
        cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "first answer"}, cc_usage(fresh=500)),
        cc_user("u-03", "x-02", "second question"),
        cc_assistant("x-04", "u-03", "r2", {"type": "text", "text": "second answer"}, cc_usage(read=500, write5m=50)),
        cc_user("u-05", "x-02", "a different second question"),  # rewound to x-02
        cc_assistant("x-06", "u-05", "r3", {"type": "text", "text": "another answer"}, cc_usage(read=500, write5m=60)),
    ]
    s = claude_code.load(write(tmp_path / "s.jsonl", rows))
    assert [(c.keep, [it.part for it in c.new]) for c in s.calls] == [
        (0, ["user"]), (1, ["response", "user"]), (2, ["user"])]
    assert s.cwd == "" and s.calls[2].new[0].chars == len("a different second question")


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="nothing to stop a walk that never ends")
def test_a_claude_code_chain_that_loops_is_read_to_its_end(tmp_path):
    """A broken log can name an entry as its own parent, or two entries as each other's: the walk up the chain stops
    where an entry comes again."""
    rows = [
        cc_user("u-01", "u-01", "hi"),  # its own parent
        cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "hello"}, cc_usage(fresh=500)),
        cc_user("u-03", "u-04", "one"),  # each other's parent
        cc_user("u-04", "u-03", "two"),
        cc_assistant("x-05", "u-04", "r2", {"type": "text", "text": "again"}, cc_usage(fresh=600)),
    ]

    def stop(signum, frame):
        raise TimeoutError("the walk up the chain never ended")
    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(10)
    try:
        s = claude_code.load(write(tmp_path / "s.jsonl", rows))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
    assert [[it.chars for it in c.new] for c in s.calls] == [[2], [3, 3]]
    assert analyze(s, split(s))["total"] > 0


def test_an_empty_codex_rollout_has_no_subagents(tmp_path):
    """An empty rollout has no thread id; other main rollouts (no parent) must not count as its subagents."""
    folder = tmp_path / "sessions" / "2026" / "01" / "01"
    empty = write(folder / "rollout-2026-01-01T00-00-00-aaa.jsonl", [])
    write(folder / "rollout-2026-01-01T00-00-01-bbb.jsonl", [codex_row("session_meta", {"id": "bbb", "cwd": "/w"})])
    s = codex.load(empty)
    assert s.calls == [] and list(s.agents) == ["main"]


@pytest.mark.skipif(not can_read_zst(), reason="no way to read zstd here")
def test_a_compressed_codex_rollout_reads_as_the_plain_one(tmp_path):
    rows = [codex_row("session_meta", {"id": "zzz", "cwd": "/w"}),
            codex_row("turn_context", {"model": "gpt-5.6-sol"}),
            codex_row("response_item", codex_text("user", "hi")),
            codex_row("response_item", codex_text("assistant", "ok")),
            token_count({"input_tokens": 900}, {"input_tokens": 900, "cached_input_tokens": 0, "output_tokens": 5})]
    plain = write(tmp_path / "plain" / "rollout-2026-01-01T00-00-00-zzz.jsonl", rows)
    packed = tmp_path / "packed" / (plain.name + ".zst")
    packed.parent.mkdir()
    if shutil.which("zstd"):
        subprocess.run(["zstd", "-q", str(plain), "-o", str(packed)], check=True)
    else:
        pytest.skip("only the zstd command can write the test file")
    a, b = codex.load(plain), codex.load(packed)
    assert b.id == "zzz" and [c.usage for c in a.calls] == [c.usage for c in b.calls] and len(b.calls) == 1
    assert codex.rollouts(tmp_path / "packed") == [packed]


def test_an_empty_request_shape_falls_back_to_the_estimate(tmp_path):
    rows = [{"type": "api-request-shape", "shapeHash": "h", "shape": None, "timestamp": "2026-01-01T00:00:00Z"},
            cc_user("u-01", None, "hi"),
            cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "ok"}, cc_usage(fresh=1000))]
    s = claude_code.load(write(tmp_path / "s.jsonl", rows))
    assert not s.tool_defs_logged and [it.part for it in s.calls[0].prefix] == ["harness_prompt"]


def test_a_call_label_names_what_a_script_or_patch_works_on():
    assert label('text((await tools.exec_command({cmd:"python3 -B primes.py"})).output)\n') == "python3 -B primes.py"
    assert label("await tools.exec_command({cmd: 'ls -la'})") == "ls -la"
    assert label("*** Begin Patch\n*** Update File: src/a.py\n@@\n-x\n+y\n*** End Patch") == "src/a.py"
    assert label("plain text\nover two lines") == "plain text over two lines"
    assert label('{"command": ["bash", "-lc", "ls"]}') == "bash -lc ls"


def test_a_subagents_task_and_task_notifications_are_not_your_messages(tmp_path):
    # In a subagent's log the user's place holds the task from the agent that started it; a background task's
    # notification is the output of the tool call that started it.
    main = tmp_path / "p" / "s1.jsonl"
    call = {"type": "tool_use", "id": "toolu_1", "name": "Agent", "input": {"description": "look", "prompt": "Look"}}
    note = ("<task-notification><task-id>t</task-id><tool-use-id>toolu_1</tool-use-id><status>completed</status>"
            "<result>Found it.</result></task-notification>")
    write(main, [
        cc_user("u01", None, "Find the bug"),
        cc_assistant("a02", "u01", "r1", call, cc_usage(write5m=1000)),
        cc_user("u03", "a02", [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Started."}]),
        cc_assistant("a04", "u03", "r2", {"type": "text", "text": "Waiting."}, cc_usage(read=1000, write5m=50)),
        cc_user("u05", "a04", note),
        cc_assistant("a06", "u05", "r3", {"type": "text", "text": "Done."}, cc_usage(read=1050, write5m=60)),
    ])
    sub = tmp_path / "p" / "s1" / "subagents" / "agent-x.jsonl"
    write(sub, [cc_user("u10", None, "Look for the bug in parser.py"),
                cc_assistant("a11", "u10", "r9", {"type": "text", "text": "It is on line 3."}, cc_usage(write5m=800))])
    session = claude_code.load(main)
    sub_new = [it for c in session.calls if c.agent == "x" for it in c.new]
    assert [it.part for it in sub_new] == ["agent_message"]
    notes = [it for c in session.calls for it in c.new if it.part == "tool_output" and it.chars == len(note)]
    assert notes and notes[0].name == "Agent"
    main_user = [it for c in session.calls if c.agent == "main" for it in c.new if it.part == "user"]
    assert len(main_user) == 1  # only what the user wrote


def test_lines_that_are_not_objects_are_skipped(tmp_path):
    log = tmp_path / "p" / "s.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("null\n[1, 2]\n\"text\"\n" + json.dumps(cc_user("u01", None, "Hi")) + "\n")
    from harnesstax.adapters import read_jsonl
    assert [r["uuid"] for r in read_jsonl(log)] == ["u01"]
    claude_code.load(log)  # no crash


def test_a_claude_code_log_that_quotes_a_pi_header_is_still_claude_code(tmp_path):
    from harnesstax.logs import detect
    log = write(tmp_path / "p" / "s.jsonl", [cc_user("u01", None, 'Why does {"type": "session"} fail?')])
    assert detect(log) is claude_code


def _tally_notes(tmp_path, name, tally, out=150, fresh=1600):
    """The notes of a session with one call (1,000 fresh input tokens, 100 output), which ends with Claude Code's
    tally of `tally` dollars, counting `fresh` input and `out` output tokens."""
    usage = {"inputTokens": fresh, "outputTokens": out, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}
    rows = [cc_user("u-01", None, "hi"),
            cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "ok"}, cc_usage(fresh=1000, out=100)),
            {"type": "cost-state", "sessionId": name, "totalCostUSD": tally, "modelUsage": {"claude-opus-4-8": usage}}]
    return claude_code.load(write(tmp_path / f"{name}.jsonl", rows)).notes


def test_claude_codes_tally_shows_only_where_it_covers_the_whole_session(tmp_path):
    """Claude Code tallies one run of it: a log that several runs wrote can hold calls the tally leaves out, and the
    note must not say that the total is below a bill that is smaller."""
    price = prices.price("claude-opus-4-8")
    cost = (1000 * price.input + 100 * price.output) / 1e6  # the call's, at the price table's prices
    side = "so the total is below the bill"
    notes = _tally_notes(tmp_path, "whole", cost + 0.25)  # the call, and side requests
    assert any(side in n and f"side requests included: ${cost + 0.25:.2f}." in n for n in notes)
    assert not any("few percent" in n for n in notes)  # the tally says by how much
    for name, tally, out in [("part", cost + 0.25, 60),  # fewer output tokens than the call's: another run's tally
                             ("cheaper", cost / 2, 150)]:  # all the tokens, yet less than they cost here
        notes = _tally_notes(tmp_path, name, tally, out)
        assert not any("tally" in n for n in notes), name
        assert any(f"{side}: by a few percent" in n for n in notes), name


def test_claude_code_prompt_snapshots_keep_the_tool_definitions(tmp_path):
    # Newer releases keep the tool definitions in a prompt snapshot, though not in the first one: the first call
    # borrows them from the next snapshot, which also adds the CLI prefix.
    def snapshot(t, **extra):
        return {"type": "attachment", "timestamp": f"2026-01-01T00:00:{t}Z",
                "attachment": {"type": "prompt_snapshot", "systemPrompt": ["You are an agent." * 20], **extra}}
    tools = [{"name": n, "schema": {"name": n, "description": d, "input_schema": {"type": "object"}}}
             for n, d in (("Bash", "run" * 50), ("WebFetch", "x" * 400))]
    rows = [
        snapshot("00"),
        cc_user("u-01", None, "fix the bug"),
        cc_assistant("x-02", "u-01", "r1", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
                     cc_usage(write5m=900)),
        snapshot("03", cliPrefix="You are Claude Code.", tools=tools),
        cc_user("u-04", "x-02", [{"type": "tool_result", "tool_use_id": "t1", "content": "file.py"}]),
        cc_assistant("x-05", "u-04", "r2", {"type": "text", "text": "done"}, cc_usage(read=900, write5m=20)),
    ]
    s = claude_code.load(write(tmp_path / "s.jsonl", rows))
    assert s.tool_defs_logged
    for call in s.calls:
        assert [(it.part, it.name) for it in call.prefix] == [("tool_defs", "Bash"), ("tool_defs", "WebFetch"),
                                                              ("system", ""), ("system", "")]
    report = analyze(s, split(s))
    assert [t["name"] for t in report["tools"]["never_called"]] == ["WebFetch"]


def test_claude_code_cache_writes_count_when_the_breakdown_is_zeros(tmp_path):
    # Some gateways fill the breakdown by lifetime with zeros: the total still counts, at the default lifetime.
    zeros = {**cc_usage(), "cache_creation_input_tokens": 1000}
    split_up = {**cc_usage(), "cache_creation_input_tokens": 1000,
                "cache_creation": {"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 700}}
    rows = [cc_user("u-01", None, "hi"), cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "a"}, zeros),
            cc_user("u-03", "x-02", "again"),
            cc_assistant("x-04", "u-03", "r2", {"type": "text", "text": "b"}, split_up)]
    first, second = claude_code.load(write(tmp_path / "s.jsonl", rows)).calls
    assert (first.usage.cache_write, first.usage.cache_write_long) == (1000, 0)
    assert (second.usage.cache_write, second.usage.cache_write_long) == (300, 700)


def test_claude_code_reads_subagents_nested_under_workflows(tmp_path):
    """Workflow fan-outs write subagents/workflows/<wf>/agent-*.jsonl; their calls belong to the session."""
    path = write(tmp_path / "s1.jsonl", [
        cc_user("u-01", None, "scan the repo"),
        cc_assistant("x-02", "u-01", "r1", {"type": "text", "text": "starting"}, cc_usage(fresh=100)),
    ])
    nested = tmp_path / "s1" / "subagents" / "workflows" / "wf_1-a4a"
    write(nested / "agent-w1.jsonl", [
        cc_user("v-01", None, "scan one file"),
        cc_assistant("y-02", "v-01", "q1", {"type": "text", "text": "clean"}, cc_usage(fresh=300)),
    ])
    (nested / "agent-w1.meta.json").write_text(json.dumps({"agentType": "workflow-scan"}))

    s = claude_code.load(path)
    assert [c.agent for c in s.calls] == ["main", "w1"]
    report = analyze(s, split(s))
    assert report["subagents"]["by_type"]["workflow-scan"]["calls"] == 1
