"""MCA (minimal-coding-agent) adapter: detection, blobs, token math, compaction, subagent eras, and pricing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from make_logs import write

from harnesstax import cli, dashboard, logs, overview, prices, report
from harnesstax.adapters import mca, pi
from harnesstax.analysis import analyze
from harnesstax.split import split


def _blob(root: Path, text: str) -> dict:
    """Write a content-addressed blob under `<root>/blobs/<sha256>` and return its `BlobRef`."""
    data = text.encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    bdir = root / "blobs"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / sha).write_bytes(data)
    return {"blob": sha, "bytes": len(data)}


def _header(sid: str, cwd: str = "/w/app", provider: str = "anthropic", model: str = "claude-opus-5-5",
            extra: dict | None = None) -> dict:
    row = {
        "v": 1, "seq": 1, "t": "2026-12-20T10:00:00.000Z", "type": "session",
        "id": sid, "cwd": cwd, "projectKey": "app-1234567890",
        "mca": {"version": "0.1.350"}, "provider": provider,
        "model": {"alias": model, "id": model}, "effort": "high", "mode": "build",
        "chat": {"id": "chat-1", "startedAt": "2026-12-20T10:00:00.000Z"},
    }
    if extra:
        row.update(extra)
    return row


def _req(seq: int, turn: int, sent: int, usage: dict, message: dict, *,
         provider: str = "anthropic", model: str = "claude-opus-5-5",
         ctx: str = "ctx1", joined: bool = True, **extra) -> dict:
    row = {
        "v": 1, "seq": seq, "t": f"2026-12-20T10:00:{seq:02d}.000Z", "type": "request",
        "turn": turn, "context": ctx, "sent": sent, "toolChoice": "auto",
        "provider": provider, "model": model, "effort": "high",
        "finishReason": "stop", "usage": usage, "message": message, "joined": joined,
    }
    row.update(extra)
    return row


def test_detect_and_written_by_distinguish_mca_from_pi(tmp_path):
    mca_log = write(tmp_path / "ses_fe5de1a2b3c4abcde123456789.jsonl", [_header("ses_fe5de1a2b3c4abcde123456789")])
    pi_log = write(tmp_path / "2026_p1.jsonl", [{"type": "session", "version": 3, "id": "p1", "cwd": "/w"}])

    assert logs.detect(mca_log) is mca and logs.written_by(mca_log) == "mca"
    assert logs.detect(pi_log) is pi and logs.written_by(pi_log) == "pi"


def test_prefix_blobs_notices_unused_tools_and_token_math(tmp_path):
    tools = [
        {"type": "function", "function": {"name": "read", "description": "Read files" * 20, "parameters": {}}},
        {"type": "function", "function": {"name": "bash", "description": "Run shell" * 20, "parameters": {}}},
        {"type": "function", "function": {"name": "publish", "description": "Open PRs" * 40, "parameters": {}}},
    ]
    sys_ref = _blob(tmp_path, "You are MCA." * 40)
    tools_ref = _blob(tmp_path, json.dumps(tools))
    big_out = _blob(tmp_path, "line\n" * 400)

    sfile = tmp_path / "sessions" / "app-1234567890" / "ses_fe5de1a2b3c4mainSession001.jsonl"
    write(sfile, [
        _header("ses_fe5de1a2b3c4mainSession001"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "check readme", "mode": "plan", "effort": "high"},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {
            "role": "user",
            "content": "<mca-mode current=\"plan\">\nMCA runtime notice: Plan mode.\n</mca-mode>\n\nUser request:\ncheck readme",
        }},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "plan",
         "system": sys_ref, "tools": tools_ref},
        _req(5, 1, 1,
             {"promptTokens": 1200, "cachedTokens": 400, "cacheWriteTokens": 300, "completionTokens": 80, "reasoningTokens": 30},
             {"role": "assistant", "content": None, "reasoning": "Let me read README.",
              "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"README.md"}'}}]}),
        {"v": 1, "seq": 6, "t": "2026-12-20T10:00:06Z", "type": "message",
         "message": {"role": "tool", "tool_call_id": "c1", "content": big_out}},
        _req(7, 2, 3,
             {"promptTokens": 1800, "cachedTokens": 1200, "cacheWriteTokens": 0, "completionTokens": 40},
             {"role": "assistant", "content": "All good."}),
        {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "task_end", "status": "done", "turns": 2, "tools": 1, "durationMs": 7000},
    ])

    s = mca.load(sfile)
    assert s.harness == "MCA" and s.tool_defs_logged is True
    assert len(s.calls) == 2

    # Token math: cachedTokens and cacheWriteTokens are subsets of promptTokens in MCA.
    u1 = s.calls[0].usage
    assert u1.fresh == 500 and u1.cache_read == 400 and u1.cache_write == 300 and u1.input == 1200
    assert u1.output == 80 and u1.reasoning == 30

    # First call separated `<mca-mode>` into instructions and user text into user.
    assert [it.part for it in s.calls[0].new] == ["instructions", "user"]
    assert s.calls[0].new[0].name == "mode notice"

    rep = analyze(s, split(s))
    assert rep["tools"]["declared"] == 3
    assert {t["name"] for t in rep["tools"]["never_called"]} == {"bash", "publish"}
    assert rep["tools"]["by_tool"][0]["name"] == "read"


def test_history_replay_unjoined_partial_notice_and_failed_task_rollback(tmp_path):
    sys_ref = _blob(tmp_path, "sys")
    tools_ref = _blob(tmp_path, json.dumps([{"type": "function", "function": {"name": "bash", "description": "sh", "parameters": {}}}]))
    sfile = tmp_path / "sessions" / "app-1234567890" / "ses_fe5de1a2b3c4rollback000001.jsonl"
    write(sfile, [
        _header("ses_fe5de1a2b3c4rollback000001"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        # Task 1: canceled WITHOUT kept:true -> rolls back before Task 2, though its billed call stays in session.calls!
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:02Z", "type": "prompt", "text": "aborted task", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:02Z", "type": "message", "message": {"role": "user", "content": "aborted task"}},
        _req(5, 1, 1, {"promptTokens": 500, "completionTokens": 20}, {"role": "assistant", "content": "partial reply"}),
        # Partial interrupted request with no usage -> ignored
        _req(6, 2, 2, {}, {"role": "assistant", "content": "cut off"}, joined=False, partial=True),
        {"v": 1, "seq": 7, "t": "2026-12-20T10:00:07Z", "type": "task_end", "status": "canceled", "turns": 2, "tools": 0, "durationMs": 5000},
        # Task 2: starts from empty committed history! Includes a billed `joined: false` retry + ephemeral `notice`.
        {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "prompt", "text": "real task", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 9, "t": "2026-12-20T10:00:08Z", "type": "message", "message": {"role": "user", "content": "real task"}},
        _req(10, 1, 1, {"promptTokens": 520, "completionTokens": 15},
             {"role": "assistant", "content": "bad raw markup"}, joined=False, notice="Turn limit reached."),
        _req(11, 2, 1, {"promptTokens": 510, "completionTokens": 25},
             {"role": "assistant", "content": "clean answer"}, joined=True),
        {"v": 1, "seq": 12, "t": "2026-12-20T10:00:12Z", "type": "task_end", "status": "done", "turns": 2, "tools": 0, "durationMs": 4000},
    ])

    s = mca.load(sfile)
    assert len(s.calls) == 3  # partial with no usage was skipped; unjoined billed retry was kept
    # Task 2 Call 1 rolled back Task 1 (`keep == 0`), and had user + ephemeral runtime notice.
    assert s.calls[1].keep == 0
    assert [it.part for it in s.calls[1].new] == ["user", "instructions"]
    # Task 2 Call 2 kept only the `user` item (`keep == 1`), dropping the ephemeral notice and unjoined reply!
    assert s.calls[2].keep == 1 and s.calls[2].new == []


def test_two_stage_compaction_mask_and_summary(tmp_path):
    sys_ref = _blob(tmp_path, "sys")
    tools_ref = _blob(tmp_path, json.dumps([{"type": "function", "function": {"name": "bash", "description": "sh", "parameters": {}}}]))
    sfile = tmp_path / "sessions" / "app-1234567890" / "ses_fe5de1a2b3c4compaction01.jsonl"
    write(sfile, [
        _header("ses_fe5de1a2b3c4compaction01"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:02Z", "type": "prompt", "text": "run big cmd", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:02Z", "type": "message", "message": {"role": "user", "content": "run big cmd"}},
        _req(5, 1, 1, {"promptTokens": 400, "completionTokens": 20},
             {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]}),
        {"v": 1, "seq": 6, "t": "2026-12-20T10:00:06Z", "type": "message",
         "message": {"role": "tool", "tool_call_id": "t1", "content": "X" * 4000}},
        _req(7, 2, 3, {"promptTokens": 1800, "cachedTokens": 400, "completionTokens": 20},
             {"role": "assistant", "content": "checking more"}),
        # Stage 1 mask: replaces t1's 4000-char output with a short placeholder, keeping earlier user+assistant identical.
        {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "compaction", "turn": 3, "stage": "mask",
         "used": 1800, "window": 8000, "masked": ["t1"], "placeholders": {"t1": "[cleared: bash ls]"}},
        _req(9, 3, 4, {"promptTokens": 600, "cachedTokens": 400, "completionTokens": 30},
             {"role": "assistant", "content": "done"}),
        {"v": 1, "seq": 10, "t": "2026-12-20T10:00:10Z", "type": "task_end", "status": "done", "turns": 3, "tools": 1, "durationMs": 8000},
        # Between-prompts manual `/compact` summary compaction with auxiliary request!
        {"v": 1, "seq": 11, "t": "2026-12-20T10:00:11Z", "type": "compaction", "turn": 0, "stage": "summary",
         "used": 630, "window": 8000, "manual": True, "replaced": 3, "kept": 2,
         "message": {"role": "user", "content": "<mca-checkpoint>Summary of work</mca-checkpoint>"},
         "requests": [{"provider": "anthropic", "model": "claude-opus-5-5", "effort": "high", "finishReason": "stop",
                       "usage": {"promptTokens": 700, "completionTokens": 90}}]},
        {"v": 1, "seq": 12, "t": "2026-12-20T10:00:12Z", "type": "prompt", "text": "next step", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 13, "t": "2026-12-20T10:00:12Z", "type": "message", "message": {"role": "user", "content": "next step"}},
        _req(14, 1, 4, {"promptTokens": 500, "completionTokens": 20}, {"role": "assistant", "content": "all set"}),
        {"v": 1, "seq": 15, "t": "2026-12-20T10:00:15Z", "type": "task_end", "status": "done", "turns": 1, "tools": 0, "durationMs": 3000},
    ])

    s = mca.load(sfile)
    assert s.compactions == 1
    assert [c.role for c in s.calls] == ["main", "main", "main", "auxiliary", "main"]
    # After mask, Call 3 kept user + assistant tool call (`keep == 2`), and replaced only the masked tool_output + reply!
    assert s.calls[2].keep == 2
    assert s.calls[2].new[0].part == "tool_output" and s.calls[2].new[0].chars == len("[cleared: bash ls]")
    # After summary compaction, final main call starts with `summary` (`keep == 0`).
    assert s.calls[4].keep == 0 and s.calls[4].new[0].part == "summary"
    assert any("Context masking ran 1 sweep" in n for n in s.notes)


def test_subagents_all_eras_dedup_and_swarm_stays_top_level(tmp_path):
    sys_ref = _blob(tmp_path, "sys")
    tools_ref = _blob(tmp_path, json.dumps([
        {"type": "function", "function": {"name": "subagent", "description": "delegate", "parameters": {}}},
        {"type": "function", "function": {"name": "read", "description": "read", "parameters": {}}},
    ]))
    proj = tmp_path / "sessions" / "app-1234567890"
    parent_id = "ses_fe5de1a2b3c4parent00000001"
    v2_child = "ses_fe5de1a2b3c5childV20000001"
    v1_child = "ses_fe5de1a2b3c6childV10000001"
    v1_orphan = "ses_fe5de1a2b3c7orphanV1000001"
    swarm_id = "ses_fe5de1a2b3c8swarmWorker001"

    def write_child(cid: str, role_name: str, cmd_arg: str):
        write(proj / f"{cid}.jsonl", [
            _header(cid, extra={"launch": {"parentSessionId": parent_id,
                                           "tags": {"host": "mca", "launcher": "subagent", "role": role_name}}}),
            {"v": 1, "seq": 2, "t": "2026-12-20T10:00:02Z", "type": "context", "hash": "ctx1", "mode": "plan", "system": sys_ref, "tools": tools_ref},
            {"v": 1, "seq": 3, "t": "2026-12-20T10:00:02Z", "type": "prompt", "text": "go", "mode": "plan", "effort": "high"},
            {"v": 1, "seq": 4, "t": "2026-12-20T10:00:02Z", "type": "message", "message": {"role": "user", "content": "go"}},
            _req(5, 1, 1, {"promptTokens": 300, "completionTokens": 20},
                 {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": cmd_arg}}]}),
            {"v": 1, "seq": 6, "t": "2026-12-20T10:00:06Z", "type": "message",
             "message": {"role": "tool", "tool_call_id": "c1", "content": "A" * 600}},
            _req(7, 2, 3, {"promptTokens": 500, "cachedTokens": 300, "completionTokens": 20},
                 {"role": "assistant", "content": "report"}),
            {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "task_end", "status": "done", "turns": 2, "tools": 1, "durationMs": 6000},
        ])

    write_child(v2_child, "explore", '{"path":"same.py"}')
    write_child(v1_child, "review", '{"path":"other.py"}')
    write_child(v1_orphan, "worker", '{"path":"orphan.py"}')

    # Swarm worker (has preset + parentSessionId, NOT tags.launcher == "subagent") -> stays top-level!
    write(proj / f"{swarm_id}.jsonl", [
        _header(swarm_id, extra={"launch": {"preset": "coder", "parentSessionId": parent_id}}),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:02Z", "type": "prompt", "text": "swarm", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:02Z", "type": "message", "message": {"role": "user", "content": "swarm"}},
        _req(4, 1, 1, {"promptTokens": 200, "completionTokens": 10}, {"role": "assistant", "content": "done"}),
    ])

    # Parent mixes Era 3 (`subagent` start/end, continued twice on same v2_child) + Era 2 (tool result only for v1_child).
    parent_file = proj / f"{parent_id}.jsonl"
    write(parent_file, [
        _header(parent_id, extra={"subagents": True}),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "delegate", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {"role": "user", "content": "delegate"}},
        _req(5, 1, 1, {"promptTokens": 400, "completionTokens": 30},
             {"role": "assistant", "content": None, "tool_calls": [
                 {"id": "c0", "type": "function", "function": {"name": "read", "arguments": '{"path":"same.py"}'}},
                 {"id": "c1", "type": "function", "function": {"name": "subagent", "arguments": '{"agent":"explore","description":"look"}'}},
                 {"id": "c2", "type": "function", "function": {"name": "subagent", "arguments": '{"agent":"review","description":"check"}'}},
             ]}),
        {"v": 1, "seq": 6, "t": "2026-12-20T10:00:06Z", "type": "message", "message": {"role": "tool", "tool_call_id": "c0", "content": "A" * 600}},
        # Era 3 subagent line (invoked twice on same child session -> must be deduped!)
        {"v": 1, "seq": 7, "t": "2026-12-20T10:00:07Z", "type": "subagent", "event": "start", "callId": "c1",
         "session": v2_child, "agent": "explore", "description": "look", "model": "claude-opus-5-5", "effort": "high"},
        {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "subagent", "event": "start", "callId": "c1b",
         "session": v2_child, "agent": "explore", "description": "follow-up", "model": "claude-opus-5-5", "effort": "high"},
        # Era 2 subagent: NO `subagent` line, only tool result JSON!
        {"v": 1, "seq": 9, "t": "2026-12-20T10:00:09Z", "type": "message", "message": {
            "role": "tool", "tool_call_id": "c2",
            "content": json.dumps({"ok": True, "agent": "review", "session": v1_child, "report": "ok"}),
        }},
        _req(10, 2, 4, {"promptTokens": 900, "cachedTokens": 400, "completionTokens": 20}, {"role": "assistant", "content": "all done"}),
        {"v": 1, "seq": 11, "t": "2026-12-20T10:00:11Z", "type": "task_end", "status": "done", "turns": 2, "tools": 3, "durationMs": 10000},
    ])

    # Top-level discovery includes parent + swarm worker, skips all 3 inline subagents!
    found = logs.everywhere([tmp_path])
    assert sorted((h, f.name) for h, f in found) == [
        ("mca", f"{parent_id}.jsonl"),
        ("mca", f"{swarm_id}.jsonl"),
    ]
    assert len(logs.read_with("mca", parent_file)) == 3

    s = mca.load(parent_file)
    assert set(s.agents) == {"main", v2_child, v1_child, v1_orphan}
    rep = analyze(s, split(s))
    assert rep["subagents"]["started"] == 3
    assert set(rep["subagents"]["by_type"]) == {"explore", "review", "worker"}
    # Main and v2_child both called `read {"path":"same.py"}` -> flagged as a repeated tool call!
    assert rep["subagents"]["repeated_tool_calls"] == 1


def test_pricing_opencode_go_openrouter_late_cost_sarvam_and_titles(tmp_path):
    sys_ref = _blob(tmp_path, "sys")
    tools_ref = _blob(tmp_path, "[]")
    proj = tmp_path / "sessions" / "app-1234567890"

    # 1. OpenCode Go: logged cost == 0 + monthShare -> priced at API-equivalent USD list prices!
    go_file = proj / "ses_fe5de1a2b3c4opencodeGo0001.jsonl"
    write(go_file, [
        _header("ses_fe5de1a2b3c4opencodeGo0001", provider="opencode-go", model="minimax-m4"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "hi", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {"role": "user", "content": "hi"}},
        _req(5, 1, 1, {"promptTokens": 1_000_000, "cachedTokens": 500_000, "completionTokens": 100_000},
             {"role": "assistant", "content": "hello"}, provider="opencode-go", model="minimax-m4",
             cost=0, costSource="provider", monthShare=0.01),
    ])
    go_rep = analyze(mca.load(go_file), split(mca.load(go_file)))
    # 0.5M * $0.80 + 0.5M * $0.05 + 0.1M * $3.10 = $0.40 + $0.025 + $0.31 = $0.735
    assert go_rep["unit"] == "$" and abs(go_rep["total"] - 0.735) < 1e-6
    assert any("OpenCode Go" in n for n in go_rep["notes"])

    # 2. Unlisted OpenRouter model with `late_cost` + `title` & `title_cost` -> calibrated to exact logged USD total!
    or_file = proj / "ses_fe5de1a2b3c4openrouter0001.jsonl"
    write(or_file, [
        _header("ses_fe5de1a2b3c4openrouter0001", provider="openrouter", model="vendor/retired-model-x"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "hi", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {"role": "user", "content": "hi"}},
        _req(5, 1, 1, {"promptTokens": 10_000, "cachedTokens": 2_000, "completionTokens": 500},
             {"role": "assistant", "content": "ok"}, provider="openrouter", model="vendor/retired-model-x",
             responseId="gen-99"),
        {"v": 1, "seq": 6, "t": "2026-12-20T10:00:06Z", "type": "late_cost", "responseId": "gen-99", "cost": 0.042},
        {"v": 1, "seq": 7, "t": "2026-12-20T10:00:07Z", "type": "title", "title": "Hi", "source": "model", "attempts": 1, "cost": 0.002},
        {"v": 1, "seq": 8, "t": "2026-12-20T10:00:08Z", "type": "title_cost", "operation": "refine", "attempts": 1, "saved": False, "cost": 0.003},
    ])
    or_s = mca.load(or_file)
    or_rep = analyze(or_s, split(or_s))
    assert or_rep["unit"] == "$" and abs(or_rep["total"] - 0.042) < 1e-6
    assert any("estimated from MCA's logged" in n for n in or_rep["notes"])
    assert any("$0.005" in n or "$0.01" in n for n in or_rep["notes"])

    # 3. Sarvam INR -> converted cleanly to USD with disclosure note.
    sv_file = proj / "ses_fe5de1a2b3c4sarvamInr00001.jsonl"
    write(sv_file, [
        _header("ses_fe5de1a2b3c4sarvamInr00001", provider="sarvam", model="deepseekv4.1-flash-1214"),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "hi", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {"role": "user", "content": "hi"}},
        _req(5, 1, 1, {"promptTokens": 1_000_000, "completionTokens": 0},
             {"role": "assistant", "content": "ok"}, provider="sarvam", model="deepseekv4.1-flash-1214",
             cost=14.0, currency="INR"),
    ])
    sv_s = mca.load(sv_file)
    sv_rep = analyze(sv_s, split(sv_s))
    assert sv_rep["unit"] == "$" and abs(sv_rep["total"] - (14.0 / mca.INR_PER_USD)) < 1e-6
    assert any("INR" in n for n in sv_rep["notes"])


def test_overview_dashboard_trash_index_and_short_id(tmp_path):
    sys_ref = _blob(tmp_path, "sys")
    tools_ref = _blob(tmp_path, "[]")
    proj = tmp_path / "sessions" / "app-1234567890"
    sid = "ses_fe5de1a2b3c4dashTest000001"
    write(proj / f"{sid}.jsonl", [
        _header(sid),
        {"v": 1, "seq": 2, "t": "2026-12-20T10:00:01Z", "type": "context", "hash": "ctx1", "mode": "build", "system": sys_ref, "tools": tools_ref},
        {"v": 1, "seq": 3, "t": "2026-12-20T10:00:01Z", "type": "prompt", "text": "hello", "mode": "build", "effort": "high"},
        {"v": 1, "seq": 4, "t": "2026-12-20T10:00:01Z", "type": "message", "message": {"role": "user", "content": "hello"}},
        _req(5, 1, 1, {"promptTokens": 1000, "completionTokens": 100}, {"role": "assistant", "content": "hi"}),
    ])
    # Trash and index.jsonl must be ignored by `everywhere`.
    write(tmp_path / "sessions" / ".trash" / "ses_fe5de1a2b3c4deleted0000001.jsonl", [_header("ses_fe5de1a2b3c4deleted0000001")])
    write(tmp_path / "index.jsonl", [{"id": sid, "projectKey": "app-1234567890"}])

    sums, notes, dpath = cli.everything([tmp_path], tmp_path / "dashboard.html")
    assert list(sums["harnesses"]) == ["MCA"]
    assert sums["all"]["sessions"] == 1
    assert "MCA" in overview.render(sums, notes)
    html_text = dpath.read_text()
    assert "MCA" in html_text
    assert report.short_id(sid) == sid[:20] and len(report.short_id(sid)) == 20
