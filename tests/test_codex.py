"""The Codex adapter on hand-written rollouts: what each kind of record becomes, and that each billed call counts
once."""

from make_logs import CodexTotal, codex_agent_message, codex_row, codex_text, codex_usage, token_count, write

from harnesstax.adapters import codex
from harnesstax.analysis import analyze
from harnesstax.report import render
from harnesstax.split import split


def day_folder(tmp_path):
    """Where Codex keeps one day's rollouts."""
    return tmp_path / "sessions" / "2026" / "01" / "01"


def test_messages_between_agents_are_their_own_part(tmp_path):
    """A subagent's task and its report are messages between agents, not instructions of the prefix; so are the ones a
    compaction keeps."""
    total, sub_total = CodexTotal(), CodexTotal()
    task = codex_agent_message("/root", "/root/worker", "Message Type: NEW_TASK\nPayload:\n", encrypted="g" * 400)
    report = codex_agent_message("/root/worker", "/root", "Message Type: FINAL_ANSWER\nPayload:\nAll tests pass.")
    main = write(day_folder(tmp_path) / "rollout-2026-01-01T00-00-00-main.jsonl", [
        codex_row("session_meta", {"id": "main", "cwd": "/w"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "run the tests in a subagent")),
        codex_row("response_item", {"type": "function_call", "name": "spawn_agent", "call_id": "c1",
                                    "arguments": '{"task_name": "worker", "message": "' + "g" * 400 + '"}'}),
        codex_row("response_item", {"type": "function_call_output", "call_id": "c1", "output": "started"}),
        total.count(codex_usage(1000)),
        codex_row("response_item", report),
        codex_row("response_item", codex_text("assistant", "The tests pass.")),
        total.count(codex_usage(1200, cached=1000)),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "run the tests in a subagent"), report,
            {"type": "compaction", "encrypted_content": "x" * 300}]}),
        codex_row("response_item", codex_text("user", "thanks")),
        codex_row("response_item", codex_text("assistant", "You are welcome.")),
        total.count(codex_usage(400)),
    ])
    write(day_folder(tmp_path) / "rollout-2026-01-01T00-00-01-worker.jsonl", [
        codex_row("session_meta", {"id": "worker", "cwd": "/w", "parent_thread_id": "main",
                                   "source": {"subagent": {"thread_spawn": {"agent_path": "/root/worker"}}}}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", task),
        codex_row("response_item", codex_text("assistant", "All tests pass.")),
        sub_total.count(codex_usage(700)),
    ])

    s = codex.load(main)
    _, second, third, sub = s.calls
    assert [it.part for it in second.new] == ["response", "tool_output", "agent_message"]
    assert second.new[2].name == "/root/worker" and second.new[2].chars == len(report["content"][0]["text"])
    assert [it.part for it in third.new] == ["user", "agent_message", "summary", "user"]
    assert sub.agent == "worker" and [it.part for it in sub.new] == ["agent_message"]
    assert sub.new[0].chars == len(task["content"][0]["text"]) + 400  # the header and the encrypted payload
    parts = {p["part"] for p in analyze(s, split(s))["parts"]}
    assert "agent_message" in parts and "instructions" not in parts


def test_subagent_logs_are_the_rollouts_load_reads(tmp_path, monkeypatch):
    """A main rollout's subagents, theirs, and archived ones; not another session's. Found from first lines only."""
    day = day_folder(tmp_path)
    rollouts = {}
    for name, parent, folder in [("main", None, day), ("sub", "main", day), ("grand", "sub", day),
                                 ("kept", "main", tmp_path / "archived_sessions"), ("other", None, day),
                                 ("stranger", "other", day)]:
        meta = {"id": name, "cwd": "/w", **({"parent_thread_id": parent} if parent else {})}
        rows = [codex_row("session_meta", meta), codex_row("turn_context", {"model": "gpt-5.6-sol"}),
                codex_row("response_item", codex_text("assistant", "ok")), CodexTotal().count(codex_usage(100))]
        rollouts[name] = write(folder / f"rollout-2026-01-01T00-00-0{len(rollouts)}-{name}.jsonl", rows)
    s = codex.load(rollouts["main"])
    assert sorted(s.agents) == ["grand", "kept", "main", "sub"]
    assert s.agents["grand"].parent == "sub"

    def unread(path):
        raise AssertionError(f"read all of {path.name}")

    monkeypatch.setattr(codex, "read_jsonl", unread)
    found = codex.subagent_logs(rollouts["main"])
    assert sorted(f.name for f in found) == sorted(rollouts[n].name for n in ("sub", "grand", "kept"))
    assert codex.subagent_logs(rollouts["other"]) == [rollouts["stranger"]]


def test_only_the_call_right_before_a_local_compaction_wrote_its_summary(tmp_path):
    """A local compaction: the call that wrote the summary comes right before `compacted` and is auxiliary. A remote
    one (an encrypted `compaction` item in the new history) is not written by any call of the rollout, so the answer
    that ended the previous turn stays the main agent's."""
    total = CodexTotal()
    rows = [
        codex_row("session_meta", {"id": "s", "cwd": "/w"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "explain the code")),
        codex_row("response_item", codex_text("assistant", "Here is how it works. " * 40)),
        total.count(codex_usage(5000, out=300)),
        codex_row("event_msg", {"type": "task_complete"}),
        codex_row("event_msg", {"type": "task_started"}),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "explain the code"), {"type": "compaction", "encrypted_content": "x" * 800}]}),
        codex_row("response_item", codex_text("user", "now fix it")),
        codex_row("response_item", codex_text("assistant", "Fixed.")),
        total.count(codex_usage(900, out=20)),
        # A local compaction: the summary, its usage, then the new history (world state and turn context between).
        codex_row("response_item", codex_text("assistant", "Summary: the code was explained and fixed.")),
        total.count(codex_usage(1000, cached=900, out=40)),
        codex_row("world_state", {"full": False}),
        codex_row("compacted", {"message": "Summary: the code was explained and fixed.", "replacement_history": [
            codex_text("user", "explain the code"), codex_text("user", "now fix it")]}),
        codex_row("response_item", codex_text("user", "and test it")),
        codex_row("response_item", codex_text("assistant", "Tested.")),
        total.count(codex_usage(300, out=10)),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-s.jsonl", rows))
    assert [c.role for c in s.calls] == ["main", "main", "auxiliary", "main"] and s.compactions == 2
    roles = analyze(s, split(s))["roles"]
    assert roles["main"]["calls"] == 3 and roles["auxiliary"]["calls"] == 1


def test_a_response_with_no_items_is_still_a_billed_call(tmp_path):
    """Releases that log each response's usage: a response that logged no items is a call of its own, between the
    calls around it; a usage record right before `compacted` is the compaction request, even if a response that
    never finished left items before it."""
    total = CodexTotal()
    rows = [
        codex_row("session_meta", {"id": "s", "cwd": "/w"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "do it")),
        codex_row("response_item", {"type": "function_call", "name": "shell", "call_id": "c1",
                                    "arguments": '{"cmd": "ls"}'}),
        codex_row("token_usage_record", {"usage": codex_usage(1000), "thread_id": "s"}),
        codex_row("response_item", {"type": "function_call_output", "call_id": "c1", "output": "a.py\n" * 60}),
        total.count(codex_usage(1000)),
        codex_row("token_usage_record", {"usage": codex_usage(1200, cached=1000, out=5), "thread_id": "s"}),
        total.count(codex_usage(1200, cached=1000, out=5)),
        codex_row("response_item", codex_text("user", "next")),
        codex_row("response_item", {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hm"}]}),
        total.repeat(codex_usage(1200, cached=1000, out=5)),  # nothing new: the response never finished
        codex_row("token_usage_record", {"usage": codex_usage(1300, cached=1200, out=900), "thread_id": "s"}),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "do it"), {"type": "compaction", "encrypted_content": "x" * 900}]}),
        codex_row("response_item", codex_text("assistant", "Done.")),
        codex_row("token_usage_record", {"usage": codex_usage(500, out=3), "thread_id": "s"}),
        total.count(codex_usage(500, out=3)),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-s.jsonl", rows))
    assert [(c.role, c.usage.input) for c in s.calls] == [
        ("main", 1000), ("main", 1200), ("main", 0), ("auxiliary", 1300), ("main", 500)]
    itemless, unfinished = s.calls[1], s.calls[2]
    assert itemless.response == [] and [it.part for it in itemless.new] == ["response", "tool_output"]
    assert unfinished.response == [] and [it.part for it in unfinished.new] == ["user"]
    assert [it.part for it in s.calls[3].new] == ["reasoning"]  # what it logged: input of the compaction request
    assert sum(c.usage.input for c in s.calls) == total.total["input_tokens"] + 1300  # the request is not in it
    assert [it.part for it in s.calls[4].new] == ["user", "summary"] and s.calls[4].keep == 0
    assert not any("remote compaction" in note for note in s.notes)  # its usage is logged


def test_a_call_of_an_aborted_turn_gets_the_usage_codex_adds_to_the_total(tmp_path):
    """Codex adds the usage of an aborted turn's last call to the session's total without a token_count of its own:
    that call gets what the total gained besides the next call's usage, and keeps its own place in the context."""
    total = CodexTotal()
    aborted, after = codex_usage(43307, cached=42911, out=100), codex_usage(43870, cached=43307, out=50)
    rows = [
        codex_row("session_meta", {"id": "s", "cwd": "/w"}),
        codex_row("event_msg", {"type": "task_started"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "go")),
        codex_row("response_item", {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c1",
                                    "input": "*** Begin Patch\n*** Add File: a.py\n+x\n*** End Patch"}),
        codex_row("response_item", {"type": "custom_tool_call_output", "call_id": "c1", "output": "aborted"}),
        codex_row("event_msg", {"type": "turn_aborted"}),
        codex_row("event_msg", {"type": "task_started"}),
        codex_row("response_item", codex_text("user", "continue")),
        codex_row("response_item", {"type": "function_call", "name": "shell", "call_id": "c2", "arguments": "{}"}),
        codex_row("response_item", {"type": "function_call_output", "call_id": "c2", "output": "ok"}),
        total.count(after, hidden=aborted),
        # The next turn is aborted before its call finished: no usage to give it, and its item is context.
        codex_row("event_msg", {"type": "task_started"}),
        codex_row("response_item", {"type": "reasoning", "summary": [{"type": "summary_text", "text": "x" * 90}]}),
        codex_row("event_msg", {"type": "turn_aborted"}),
        codex_row("event_msg", {"type": "task_started"}),
        codex_row("response_item", codex_text("user", "stop")),
        codex_row("response_item", codex_text("assistant", "Stopped.")),
        total.count(codex_usage(44000, cached=43870, out=5)),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-s.jsonl", rows))
    assert [(c.role, c.usage.input, c.usage.output) for c in s.calls] == [
        ("main", 43307, 100), ("main", 43870, 50), ("main", 0, 0), ("main", 44000, 5)]
    first, second, cut, last = s.calls
    assert [it.name for it in first.response] == ["apply_patch"] and [it.name for it in second.response] == ["shell"]
    assert second.keep == 1 and [it.part for it in second.new] == ["response", "tool_output", "user"]
    assert cut.response == [] and [it.part for it in cut.new] == ["response", "tool_output"]
    assert [it.part for it in last.new] == ["reasoning", "user"]
    assert sum(c.usage.input for c in s.calls) == total.total["input_tokens"]
    result = split(s)
    assert abs(sum(sum(c.tokens.values()) for c in result.calls) - total.total["input_tokens"]) < 1e-6
    assert result.items[last.new[0]].first_call == 3  # the cut call's reasoning: input of the next call, by length


def test_a_forked_thread_starts_from_its_parents_total(tmp_path):
    """A forked thread's first token_count gives a total that includes its parent's usage: no hidden call in it."""
    total = CodexTotal()
    total.count(codex_usage(90000, out=900))  # the parent's, before the fork
    rows = [
        codex_row("session_meta", {"id": "01a1c7ce-71c0-7b31-9cb6-89a3ad3c6ed7", "cwd": "/w",
                                   "forked_from_id": "01a1c7ce-5ce4-74e3-8ce3-c9ed14570393",
                                   "parent_thread_id": "01a1c7ce-5ce4-74e3-8ce3-c9ed14570393"}),
        codex_row("event_msg", {"type": "task_started", "turn_id": "01a1c7ce-71e4-74b2-8490-c7b8587ac2bc"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "look around")),
        codex_row("response_item", codex_text("assistant", "Seen.")),
        total.count(codex_usage(2000, out=20)),
    ]
    s = codex.load(write(tmp_path / "rollout-2026-01-01T00-00-00-01a1c7ce-71c0.jsonl", rows))
    assert [(c.usage.input, c.usage.output) for c in s.calls] == [(2000, 20)]


def test_the_history_a_thread_starts_from_is_context_not_its_own_calls(tmp_path):
    """A forked thread's rollout starts with a copy of its parent's records: its first call re-sends them, but their
    calls, tool calls and compactions are the parent's. Its own turns are newer than the thread (UUIDv7 ids). A
    subagent may also start from a compacted history and the usage so far."""
    parent, child = "01a1c7ce-5ce4-74e3-8ce3-c9ed14570393", "01a1c7ce-71c0-7b31-9cb6-89a3ad3c6ed7"
    total = CodexTotal()
    total.count(codex_usage(90000, out=900))  # the parent's usage, which the child's total starts from
    day = day_folder(tmp_path)
    write(day / "rollout-2026-01-01T00-00-00-parent.jsonl", [codex_row("session_meta", {"id": parent, "cwd": "/w"})])
    rows = [
        codex_row("session_meta", {"id": child, "cwd": "/w", "forked_from_id": parent, "parent_thread_id": parent}),
        codex_row("session_meta", {"id": parent, "cwd": "/w"}),  # the copy starts
        codex_row("event_msg", {"type": "task_started", "turn_id": "01a1c7ce-5d30-71e0-8b29-834cc70d8768"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "fix the build")),
        codex_row("response_item", {"type": "function_call", "name": "exec", "call_id": "p1",
                                    "arguments": '{"cmd": "make"}'}),
        codex_row("response_item", {"type": "function_call_output", "call_id": "p1", "output": "error\n" * 40}),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "fix the build"), {"type": "compaction", "encrypted_content": "x" * 500}]}),
        codex_row("response_item", {"type": "function_call", "name": "spawn_agent", "call_id": "p2",
                                    "arguments": '{"task_name": "worker"}'}),
        codex_row("event_msg", {"type": "turn_aborted"}),
        codex_row("event_msg", {"type": "thread_settings_applied"}),  # the copy ends
        codex_row("event_msg", {"type": "task_started", "turn_id": "01a1c7ce-71e4-74b2-8490-c7b8587ac2bc"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_agent_message("/root", "/root/worker", "Message Type: NEW_TASK\nfix it")),
        codex_row("response_item", {"type": "function_call", "name": "exec", "call_id": "c1",
                                    "arguments": '{"cmd": "make test"}'}),
        codex_row("response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        total.count(codex_usage(3000, out=40)),
        codex_row("response_item", codex_text("assistant", "Fixed.")),
        total.count(codex_usage(3100, cached=3000, out=5)),
    ]
    write(day / "rollout-2026-01-01T00-00-01-child.jsonl", rows)
    # A subagent that starts from a compacted history and the usage so far, before its first turn.
    started = CodexTotal()
    started.count(codex_usage(50000, out=100))
    write(day / "rollout-2026-01-01T00-00-02-helper.jsonl", [
        codex_row("session_meta", {"id": "helper", "cwd": "/w", "parent_thread_id": parent}),
        codex_row("compacted", {"message": "", "replacement_history": [
            codex_text("user", "fix the build"), {"type": "compaction", "encrypted_content": "y" * 500}]}),
        token_count(dict(started.total), codex_usage(50000, out=100)),
        codex_row("event_msg", {"type": "task_started", "turn_id": "01a1c7ce-8000-7000-8000-000000000000"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("assistant", "Helped.")),
        started.count(codex_usage(800, out=5)),
    ])

    s = codex.load(day / "rollout-2026-01-01T00-00-00-parent.jsonl")
    calls = [c for c in s.calls if c.agent == child]
    assert [(c.usage.input, c.response[0].name) for c in calls] == [(3000, "exec"), (3100, "text")]
    assert [it.part for it in calls[0].new] == ["user", "summary", "response", "agent_message"]
    assert calls[0].new[2].name == "spawn_agent"  # the parent's call, re-sent as context
    assert [t.label for t in s.tool_calls] == ["make test"]  # not the parent's calls
    assert [(c.agent, c.usage.input) for c in s.calls if c.agent == "helper"] == [("helper", 800)]
    assert s.compactions == 0  # the parent's, and the history the helper started from
    assert not any("remote compaction" in note for note in s.notes)


def test_a_note_counts_the_remote_compactions_codex_logs_no_usage_for(tmp_path):
    """Releases before token_usage_record log nothing of a remote compaction's request: the report says how many."""
    def rollout(name, meta, compactions):
        total = CodexTotal()
        rows = [codex_row("session_meta", {"id": name, "cwd": "/w", **meta}),
                codex_row("turn_context", {"model": "gpt-5.6-sol"})]
        for n in range(compactions):
            rows += [codex_row("response_item", codex_text("user", f"step {n}")),
                     codex_row("response_item", codex_text("assistant", "ok")),
                     total.count(codex_usage(1000 + n)),
                     codex_row("compacted", {"message": "", "replacement_history": [
                         codex_text("user", f"step {n}"), {"type": "compaction", "encrypted_content": "x" * 400}]})]
        return write(day_folder(tmp_path) / f"rollout-2026-01-01T00-00-0{len(name)}-{name}.jsonl", rows)

    main = rollout("main", {}, 2)
    rollout("worker", {"parent_thread_id": "main"}, 1)
    s = codex.load(main)
    assert s.compactions == 3 and all(c.role != "auxiliary" for c in s.calls)
    assert "Codex does not log the usage of 3 remote compactions in this session; their cost is not counted." in s.notes
    one = codex.load(rollout("solo", {}, 1))
    assert "Codex does not log the usage of 1 remote compaction in this session; its cost is not counted." in one.notes


def test_codexs_auto_review_is_a_subagent_of_its_own_whose_model_has_no_price(tmp_path):
    """Codex runs an auto-review of the actions its agent plans (its "guardian") as a subagent on a model of its
    own, codex-auto-review, which has no price: the report names that type and says so, rather than a $0.00."""
    total, review = CodexTotal(), CodexTotal()
    main = write(day_folder(tmp_path) / "rollout-2026-01-01T00-00-00-main.jsonl", [
        codex_row("session_meta", {"id": "main", "cwd": "/w"}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "delete the build folder")),
        codex_row("response_item", codex_text("assistant", "Done.")),
        total.count(codex_usage(5000, out=100)),
    ])
    write(day_folder(tmp_path) / "rollout-2026-01-01T00-00-01-review.jsonl", [
        codex_row("session_meta", {"id": "review", "cwd": "/w", "parent_thread_id": "main",
                                   "source": {"subagent": {"other": "guardian"}}}),
        codex_row("turn_context", {"model": "codex-auto-review"}),
        codex_row("response_item", codex_text("user", "Is this action safe?")),
        codex_row("response_item", codex_text("assistant", '{"outcome": "allow"}')),
        review.count(codex_usage(3000, out=50)),
    ])
    s = codex.load(main)
    assert s.agents["review"].type == "auto-review"
    r = analyze(s, split(s))
    assert r["subagents"]["unpriced"] == 1 and r["subagents"]["unpriced_models"] == ["codex-auto-review"]
    text = " ".join(render(r).split())
    assert "Subagents: 1 started, 1 call, no price (codex-auto-review)" in text and "$0.00 (0%)" not in text
