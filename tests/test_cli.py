"""The command line: hooks that must not fail the agent, model ids, colors and the terminal's theme."""

import io
import json
import os
import re
import sys

import pytest
from test_report import uncolored

from harnesstax import cli, dashboard, logs, overview, prices, serve
from harnesstax.analysis import analyze
from harnesstax.formatting import BOLD, END, FULL, PALETTES, foreground
from harnesstax.report import render
from harnesstax.session import Agent, Call, Item, Price, Session, Usage
from harnesstax.split import split


@pytest.mark.parametrize("model, bare", [
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
    ("anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
    ("claude-sonnet-4-6[1m]", "claude-sonnet-4-6"),
    ("claude-haiku-4-5@20251001", "claude-haiku-4-5"),
    ("gpt-5.6-sol-2026-08-15", "gpt-5.6-sol"),
])
def test_normalize_strips_every_provider_suffix(model, bare):
    assert prices.normalize(model) == bare


@pytest.mark.parametrize("command, stdin", [("hook", ""), ("hook", "not json"), ("statusline", "{}"), ("hook", "{}"),
                                            ("hook", "[1]")])
def test_hooks_ignore_input_they_cannot_use(monkeypatch, capsys, command, stdin):
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert cli.main([command]) == 0
    assert capsys.readouterr().out == ""


def test_ht_hook_ignores_other_prompts(monkeypatch, capsys, tmp_path):
    log = tmp_path / "s.jsonl"
    log.write_text("")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "fix the bug", "transcript_path": str(log)})))
    assert cli.main(["hook"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("body", [False, True])
def test_colors_change_no_text_and_mark_money_spent_for_nothing(monkeypatch, theme, body):
    monkeypatch.delenv("COLORTERM", raising=False)
    defs = [Item("tool_defs", 3000, "Bash"), Item("tool_defs", 9000, "NotebookEdit")]
    call = Call("main", "m", Usage(fresh=4000, output=100), defs, 0, [Item("user", 300)],
                price=Price(input=1.0, cache_read=0.1, cache_write=1.25, cache_write_long=2.0, output=10.0))
    s = Session("Claude Code", "x", "abcdef12", [call], {"main": Agent("main", "main")}, [], tool_defs_logged=True)
    s.notes.append("a note")
    r = analyze(s, split(s))
    plain, colored = render(r), render(r, theme, body)
    assert uncolored(colored) == plain  # and the bar of the whole cost, which only colors draw
    never = next(line for line in colored.splitlines() if "never called" in line)
    assert foreground(PALETTES[theme]["waste"]) in never
    assert (foreground(PALETTES[theme]["text"]) in colored) == body  # inside Claude Code, plain text is colored too


@pytest.mark.parametrize("setting, colorfgbg, theme", [
    ("light", "", "light"), ("dark-daltonized", "15;0", "dark"), ("light-ansi", "", "light"),
    ("auto", "0;15", "light"), ("auto", "15;0", "dark"), ("auto", "", "unknown"), (None, "", "unknown"),
])
def test_theme_follows_claude_code_then_the_terminal(monkeypatch, tmp_path, setting, colorfgbg, theme):
    if setting:
        (tmp_path / "settings.json").write_text(json.dumps({"theme": setting}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("COLORFGBG", colorfgbg)
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert cli._theme() == theme
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli._theme() is None


def test_a_price_override_may_give_only_some_prices(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path))
    bundled = prices.table()["claude-opus-4-8"]
    (tmp_path / "prices.json").write_text(json.dumps({"models": {
        "claude-opus-4-8": {"input": 1.0},  # only one price: the others stay as bundled
        "my-model": {"input": 1.0, "output": 2.0},  # a new model needs every price
    }}))
    prices.table.cache_clear()
    try:
        assert prices.price("claude-opus-4-8").input == 1.0
        assert prices.price("claude-opus-4-8").output == bundled["output"]
        assert prices.price("my-model") is None
        assert "my-model" in capsys.readouterr().err
        (tmp_path / "prices.json").write_text("{not json")
        prices.table.cache_clear()
        assert prices.price("claude-opus-4-8").input == bundled["input"]  # a broken file is left out
    finally:
        prices.table.cache_clear()


def test_the_status_line_survives_a_broken_saved_report(monkeypatch, capsys, tmp_path):
    log = tmp_path / "s.jsonl"
    log.write_text("")
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_background", lambda *a, **k: None)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "claude-code-s.json").write_text('{"summary": "half writ')
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"transcript_path": str(log)})))
    assert cli.main(["statusline"]) == 0
    assert capsys.readouterr().out.strip() == "HarnessTax: measuring…"


def test_only_claude_code_reports_follow_claude_codes_theme(monkeypatch, tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"theme": "light"}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("COLORFGBG", "")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert cli._theme(claude_code_report=True) == "light"
    assert cli._theme(claude_code_report=False) == "unknown"


def _ht_hook(monkeypatch, tmp_path, event, prompt):
    """Run the hook on a prompt in a session with one call."""
    from make_logs import cc_assistant, cc_usage, cc_user, write
    log = write(tmp_path / "p" / "s.jsonl", [cc_user("u01", None, "hi"),
                                            cc_assistant("a02", "u01", "r1", {"type": "text", "text": "ok"},
                                                         cc_usage(fresh=1000))])
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": event, "prompt": prompt, "transcript_path": str(log)})))
    assert cli.main(["hook"]) == 0


@pytest.mark.parametrize("env", [{"CLAUDE_CODE_BRIDGE_SESSION_ID": "session_x"}, {"CLAUDE_CODE_REMOTE": "true"}])
def test_ht_answers_through_claude_when_a_phone_or_browser_may_follow_the_session(monkeypatch, capsys, tmp_path, env):
    # Remote Control does not pass a hook's answer on to the phone or the browser, but it does pass Claude's reply: the
    # hook gives Claude the report, in plain text, instead of blocking the prompt.
    monkeypatch.delenv("NO_COLOR", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    _ht_hook(monkeypatch, tmp_path, "UserPromptExpansion", "/ht")
    out = json.loads(capsys.readouterr().out)
    assert "decision" not in out
    context = out["hookSpecificOutput"]["additionalContext"]
    assert context.startswith(cli.FOR_CLAUDE) and "HarnessTax · Claude Code session" in context
    assert "\x1b[" not in context


def test_ht_in_the_terminal_answers_at_once(monkeypatch, capsys, tmp_path):
    for key in ("CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_REMOTE"):
        monkeypatch.delenv(key, raising=False)
    _ht_hook(monkeypatch, tmp_path, "UserPromptExpansion", "/ht")
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block"
    assert re.sub(r"\x1b\[[0-9;]*m", "", out["reason"]).startswith("HarnessTax · Claude Code session")


@pytest.mark.parametrize("event", ["UserPromptExpansion", "UserPromptSubmit"])
def test_claude_code_gets_the_bars_in_color_and_codex_in_plain_blocks(monkeypatch, capsys, tmp_path, event):
    """Claude Code shows a hook's colors: /ht draws each bar in its group's color, under the bar of the whole cost.
    Codex shows a hook's reason as it is, where escape codes would print as they are: for a log its terminal app did
    not write (here, none of Codex's), the bars are plain blocks."""
    for key in ("CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_REMOTE", "NO_COLOR", "COLORFGBG", "COLORTERM"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "no-settings"))  # no theme set: "unknown"
    _ht_hook(monkeypatch, tmp_path, event, "/ht" if event == "UserPromptExpansion" else "ht")
    text = json.loads(capsys.readouterr().out)["reason"]
    table = text.split("\n\n")[1].splitlines()
    if event == "UserPromptSubmit":  # Codex
        assert "\x1b" not in text and table[0].startswith("Where the cost goes") and FULL in table[1]
    else:
        prefix = foreground(PALETTES["unknown"]["prefix"])
        assert set(re.sub(r"\x1b\[[0-9;]*m", "", table[0])) == {FULL} and f"{prefix}{FULL}" in table[2]


def _codex_log(path, originator="codex-tui", release="0.173.0"):
    """A Codex rollout of one call, started by `originator` (the terminal app, the editor extension...) in `release`."""
    from make_logs import codex_row, codex_text, codex_usage, token_count, write
    usage = codex_usage(18000, out=200)
    return write(path, [
        codex_row("session_meta", {"id": "abc", "cwd": "/w", "originator": originator, "cli_version": release}),
        codex_row("turn_context", {"model": "gpt-5.6-sol"}),
        codex_row("response_item", codex_text("user", "list the files")),
        codex_row("response_item", codex_text("assistant", "a.py")),
        token_count(usage, usage),
    ])


@pytest.mark.parametrize("originator, release, no_color, colored", [
    ("codex-tui", "0.173.0", "", True), ("codex-tui", "0.162.0-alpha.1", "", True),
    ("codex-tui", "0.161.0", "", False),  # before its terminal app showed a hook's message in color
    ("codex-tui", "0.173.0", "1", False),
    ("codex_vscode", "0.173.0", "", False), ("Codex Desktop", "0.173.0", "", False),
    ("codex_exec", "0.173.0", "", False), ("", "", "", False)])
def test_codex_gets_colors_only_in_its_terminal_app(monkeypatch, capsys, tmp_path, originator, release, no_color,
                                                   colored):
    """Codex's terminal app shows a hook's message (systemMessage) in its colors, and a reason as plain text; its
    other apps may show escape codes as text. In the terminal app, ht blocks the prompt with a short reason and gives
    the report as the message, in the colors of `harnesstax` in a terminal; elsewhere, the reason is the report."""
    for key in ("COLORFGBG", "COLORTERM", "HARNESSTAX_COLOR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_COLOR", no_color)
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    log = _codex_log(tmp_path / "rollout-2026-01-01T00-00-00-abc.jsonl", originator, release)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "ht", "transcript_path": str(log)})))
    assert cli.main(["hook"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block" and "\x1b" not in out["reason"]
    if colored:
        message = out["systemMessage"]
        assert out["reason"] == cli.ANSWERED and uncolored(message).startswith("HarnessTax · Codex session")
        assert f"{foreground(PALETTES['unknown']['prefix'])}{FULL}" in message
        assert f"{BOLD}Where the cost goes{END}" in message  # the text keeps the terminal's color: bold, no more
    else:
        assert "systemMessage" not in out and out["reason"].startswith("HarnessTax · Codex session")


@pytest.mark.parametrize("settings, colored", [
    ({"remoteControlEnabled": True}, False), ({"remoteControlEnabled": False}, True), ({}, True), ("not json", True)])
def test_codex_gets_no_colors_while_a_phone_may_follow_the_session(monkeypatch, capsys, tmp_path, settings, colored):
    """While Codex's remote control is on, the ChatGPT app may follow the session, and could show escape codes as
    text: the report stays plain. The server's settings say whether it is on."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    file = tmp_path / "codex" / "app-server-daemon" / "settings.json"
    file.parent.mkdir(parents=True)
    file.write_text(settings if isinstance(settings, str) else json.dumps(settings))
    log = _codex_log(tmp_path / "rollout-2026-01-01T00-00-00-abc.jsonl")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "ht", "transcript_path": str(log)})))
    assert cli.main(["hook"]) == 0
    assert ("systemMessage" in json.loads(capsys.readouterr().out)) == colored


def test_codex_answers_before_the_first_call_in_plain_text(monkeypatch, capsys, tmp_path):
    # With nothing in color to show, the terminal app gets the reason alone, as the other apps do.
    log = tmp_path / "rollout-2026-01-01T00-00-00-abc.jsonl"
    log.write_text(json.dumps({"type": "session_meta", "payload": {"id": "abc", "cwd": "/w", "originator": "codex-tui",
                                                                   "cli_version": "0.173.0"}}) + "\n")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "ht", "transcript_path": str(log)})))
    assert cli.main(["hook"]) == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "block", "reason": cli.NO_CALLS}


@pytest.mark.parametrize("prompt", ["$ht", "$harnesstax:ht", "$ht all"])
def test_codex_dollar_ht_is_left_to_the_skill(monkeypatch, capsys, tmp_path, prompt):
    # Codex answers $ht with its ht skill, in a reply that shows on every device following the session.
    _ht_hook(monkeypatch, tmp_path, "UserPromptSubmit", prompt)
    assert capsys.readouterr().out == ""


def test_harnesstax_color_asks_for_colors_through_a_pipe(monkeypatch, capsys, tmp_path):
    """Pi's extension reads the report and the overview through a pipe, where they have no colors, unless
    HARNESSTAX_COLOR names a palette; NO_COLOR still turns them off, and a name that is no palette asks for nothing."""
    log = _cc_log(tmp_path / "logs" / "projects" / "-w" / "s.jsonl")
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COLORTERM", raising=False)
    light = foreground(PALETTES["light"]["muted"])
    for color, no_color, colored in [("", "", False), ("light", "", True), ("light", "1", False), ("blue", "", False)]:
        monkeypatch.setenv("HARNESSTAX_COLOR", color)
        monkeypatch.setenv("NO_COLOR", no_color)
        for args in ([str(log)], ["all", str(tmp_path / "logs"), "--no-link"]):
            assert cli.main(args) == 0
            out = capsys.readouterr().out
            assert (light in out) == colored and ("\x1b" in out) == colored, (color, no_color, args)


# What the command line says when it cannot do what was asked, and the dashboard's link.

class _Terminal(io.StringIO):
    """Standard input from a terminal: nothing piped in."""

    def isatty(self):
        return True


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """A computer of its own: a home folder where the harnesses keep their logs, a project in it as the current
    folder, no Remote Control or SSH, and no server started for the link (tests that want a link give one)."""
    home = tmp_path / "me"
    (home / "project").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for key in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR",
                "CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_REMOTE", "SSH_CONNECTION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(home / "project")
    monkeypatch.setattr(cli, "_link", lambda: None)
    return home


def _cc_log(path, mtime=None):
    """A Claude Code log of one call; written `mtime` seconds after the epoch, if given."""
    from make_logs import cc_assistant, cc_usage, cc_user, write
    write(path, [cc_user("u01", None, "hi"),
                 cc_assistant("a02", "u01", "r1", {"type": "text", "text": "ok"}, cc_usage(fresh=1000))])
    if mtime:
        os.utime(path, (mtime, mtime))
    return path


def _project() -> str:
    """The folder Claude Code keeps the current project's logs in."""
    return re.sub(r"[^A-Za-z0-9]", "-", os.getcwd())


@pytest.mark.parametrize("args, says", [
    (["al"], "no command or file named al. Commands: all, last, statusline, help."),
    (["x.jsonl"], "no such file: x.jsonl"),
    (["last"], "no saved report yet."),
])
def test_a_wrong_word_or_path_is_said_in_one_line(computer, capsys, args, says):
    assert cli.main(args) == 1
    assert capsys.readouterr() == ("", f"harnesstax: {says}\n")


def test_a_folder_or_a_file_that_is_no_session_log_says_so(computer, capsys):
    assert cli.main([str(computer)]) == 1
    assert capsys.readouterr().err == (f"harnesstax: {computer} is a folder. To read the logs in it, run: "
                                       f"harnesstax all {computer}\n")
    notes = computer / "notes.md"
    notes.write_text("# Notes\n")
    assert cli.main([str(notes)]) == 1
    assert capsys.readouterr().err == f"harnesstax: {notes} is not a session log of Claude Code, Codex or Pi.\n"
    log = _cc_log(computer / "s.jsonl")
    assert cli.main([str(log), "--harness", "codex"]) == 1
    assert capsys.readouterr().err == f"harnesstax: {log} is a Claude Code log, not a Codex one.\n"
    # A log written before the session's first call is a session log all the same.
    from make_logs import codex_row, write
    rollout = write(computer / "rollout-2026-01-01T00-00-00-aaa.jsonl", [codex_row("session_meta", {"id": "aaa"})])
    assert cli.main([str(rollout)]) == 0
    assert capsys.readouterr() == (f"{cli.NO_CALLS}\n", "")


def test_a_compressed_log_with_nothing_to_read_it_says_so(computer, capsys, monkeypatch):
    from harnesstax import adapters
    monkeypatch.setattr(adapters.shutil, "which", lambda name: None)
    if adapters.can_read_zst():
        pytest.skip("this Python reads .zst logs by itself")
    log = computer / "rollout-2026-01-01T00-00-00-aaa.jsonl.zst"
    log.write_bytes(b"\x28\xb5\x2f\xfd")
    assert cli.main([str(log)]) == 1
    assert capsys.readouterr().err == ("harnesstax: rollout-2026-01-01T00-00-00-aaa.jsonl.zst: reading a .zst log "
                                       "needs Python 3.14, the zstandard package or the zstd command\n")


def test_a_file_that_cannot_be_written_is_said_in_one_line(computer, capsys, monkeypatch):
    def fail(argv):
        raise PermissionError(13, "Permission denied", "/home/me/.harnesstax/cache")
    monkeypatch.setattr(cli, "_command", fail)
    assert cli.main(["all"]) == 1
    assert capsys.readouterr().err == "harnesstax: Permission denied: /home/me/.harnesstax/cache\n"

    def cut(argv):
        raise BrokenPipeError(32, "Broken pipe")  # harnesstax all | head
    monkeypatch.setattr(cli, "_command", cut)
    assert cli.main(["all"]) == 1
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("args", [["help"], ["--help"], ["help", "all"], ["all", "--help"], ["help", "last"],
                                  ["last", "--help"], ["help", "statusline"], ["hook", "--help"]])
def test_help_fits_in_80_columns_and_last_has_its_own(computer, capsys, monkeypatch, args):
    monkeypatch.setenv("COLUMNS", "200")
    try:
        code = cli.main(args)
    except SystemExit as e:  # argparse's --help
        code = e.code
    out = capsys.readouterr().out
    assert code == 0 and out and max(len(line) for line in out.splitlines()) <= 80
    if "last" in args:
        assert out.startswith("usage: harnesstax last")


@pytest.mark.parametrize("command, says", [
    ("statusline", 'Add to ~/.claude/settings.json:\n'
                   '  {"statusLine": {"type": "command", "command": "harnesstax statusline"}}'),
    ("hook", "run this to answer /ht"),
])
def test_statusline_and_hook_typed_in_a_terminal_say_what_they_are_for(computer, capsys, monkeypatch, command,
                                                                       says):
    monkeypatch.setattr("sys.stdin", _Terminal())  # nothing piped in: they would wait for it forever
    assert cli.main([command]) == 0
    out = capsys.readouterr().out
    assert says in out and len(out.splitlines()) == 2


def test_the_report_finds_the_latest_session_here_in_every_claude_folder(computer, capsys):
    # The session in another account's folder (~/.claude-work) is the newest; CLAUDE_CONFIG_DIR names neither.
    _cc_log(computer / ".claude" / "projects" / _project() / "0123abcd-0000-4000-8000-000000000000.jsonl", 1000)
    _cc_log(computer / ".claude-work" / "projects" / _project() / "abcdef12-0000-4000-8000-000000000000.jsonl", 2000)
    _cc_log(computer / ".claude" / "projects" / "-elsewhere" / "fedcba98-0000-4000-8000-000000000000.jsonl", 3000)
    assert cli.main([]) == 0
    assert capsys.readouterr().out.startswith("HarnessTax · Claude Code session abcdef12 ·")
    assert cli.main(["--harness", "codex"]) == 1
    assert capsys.readouterr().err == ("harnesstax: no Codex session started in this folder. Give a session log's "
                                       "path, or run harnesstax all.\n")


def test_a_session_is_found_by_the_start_of_its_id_wherever_all_reads(computer, capsys):
    from make_logs import codex_row, write
    _cc_log(computer / ".claude-work" / "projects" / "-p" / "abcdef12-0000-4000-8000-000000000000.jsonl")
    _cc_log(computer / ".claude" / "projects" / "-q" / "abc99999-0000-4000-8000-000000000000.jsonl")
    old = computer / ".codex-old" / "archived_sessions"
    main_id, sub_id = "01a2b3c4-0000-7000-8000-000000000000", "01a2b3c4-1111-7000-8000-000000000000"
    main = write(old / f"rollout-2026-01-02T00-00-00-{main_id}.jsonl",
                 [codex_row("session_meta", {"id": main_id, "cwd": "/w"})])
    write(old / f"rollout-2026-01-02T00-00-01-{sub_id}.jsonl",  # a subagent's thread is no session of its own
          [codex_row("session_meta", {"id": sub_id, "cwd": "/w", "parent_thread_id": main_id})])
    assert cli.main(["--session-id", "abcdef12"]) == 0  # as the report's first line shows it
    assert capsys.readouterr().out.startswith("HarnessTax · Claude Code session abcdef12 ·")
    assert logs.find_id("01a2b3c4") == [main] and logs.find_id(main_id, "codex") == [main]
    assert cli.main(["--session-id", "abc"]) == 1
    assert capsys.readouterr().err == "harnesstax: 2 sessions have an id that starts with abc: give more of it.\n"
    assert cli.main(["--session-id", "abc", "--harness", "codex"]) == 1
    assert capsys.readouterr().err == "harnesstax: no session with id abc.\n"


def _logs(computer):
    """A folder of logs for `harnesstax all`: one session."""
    _cc_log(computer / "logs" / "projects" / "-w" / "s1.jsonl")
    return str(computer / "logs")


def test_all_with_nothing_to_read_leaves_the_dashboard_and_its_link_alone(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_link", lambda: pytest.fail("nothing to give a link to"))
    shown = serve.page()
    shown.parent.mkdir(parents=True)
    shown.write_text("<p>the last dashboard</p>")
    assert cli.main(["all", str(computer / "none")]) == 1
    assert capsys.readouterr().err == f"harnesstax: no such folder: {computer / 'none'}\n"
    (computer / "empty").mkdir()
    assert cli.main(["all", str(computer / "empty")]) == 1
    assert capsys.readouterr().out == "HarnessTax: no session with model calls found.\n"
    assert shown.read_text() == "<p>the last dashboard</p>"


def test_the_link_shows_only_the_dashboard_at_its_usual_place(computer, capsys, monkeypatch):
    asked = []
    monkeypatch.setattr(cli, "_link", lambda: asked.append(1) or serve.Link("http://127.0.0.1:4829/secret/", 40143))
    other = computer / "other.html"
    assert cli.main(["all", _logs(computer), "--out", str(other)]) == 0
    out = capsys.readouterr().out.split(f"\nDashboard\n  {overview.MORE}\n")[1]
    assert not asked and other.exists() and out == f"  File: {other}\n"
    assert cli.main(["all", _logs(computer)]) == 0
    out = capsys.readouterr().out.split(f"\nDashboard\n  {overview.MORE}\n")[1]
    assert asked and out.splitlines() == [
        "  Link: http://127.0.0.1:4829/secret/", "  The port changed: the last link used 40143.",
        "  It stops an hour after the last visit; the same command brings it back.", f"  File: {serve.page()}"]


def test_with_remote_control_all_keeps_the_link_and_names_the_computer_it_opens_on(computer, capsys, monkeypatch):
    # Remote Control: the person may read this on a phone, or be at their computer, where the link opens.
    monkeypatch.setattr(cli, "_link", lambda: serve.Link("http://127.0.0.1:4829/secret/"))
    monkeypatch.setattr(serve.socket, "gethostname", lambda: "studio")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_BRIDGE_SESSION_ID", "session_x")
    assert cli.main(["all", _logs(computer)]) == 0
    assert capsys.readouterr().out.split(f"\nDashboard\n  {overview.MORE}\n")[1].splitlines() == [
        "  These open on studio, where this session runs, not on a phone.", "  Link: http://127.0.0.1:4829/secret/",
        "  It stops an hour after the last visit; the same command brings it back.", f"  File: {serve.page()}"]
    _cc_log(computer / ".claude" / "projects" / "-w" / "s2.jsonl")  # /ht all reads where the harnesses keep logs
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptExpansion", "prompt": "/ht all", "transcript_path": ""})))
    assert cli.main(["hook"]) == 0
    context = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"].splitlines()
    assert "  These open on studio, where this session runs, not on a phone." in context
    assert "  Link: http://127.0.0.1:4829/secret/" in context


def test_in_the_cloud_all_says_no_browser_can_reach_the_dashboard(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_link", lambda: pytest.fail("no link: no browser could reach it"))
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    assert cli.main(["all", _logs(computer)]) == 0
    out = capsys.readouterr().out
    assert "http" not in out and out.split(f"\nDashboard\n  {overview.MORE}\n")[1].splitlines() == [
        "  This session runs in the cloud, where no browser can reach the dashboard.", f"  File: {serve.page()}"]


@pytest.mark.parametrize("event, again", [("UserPromptExpansion", "/ht all"), ("UserPromptSubmit", "ht all")])
def test_ht_all_gives_the_link_in_plain_text_with_how_to_bring_it_back(computer, capsys, monkeypatch, event, again):
    monkeypatch.setattr(cli, "_link", lambda: serve.Link("http://127.0.0.1:4829/secret/"))
    monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1,0")  # a terminal that shows links: not for a hook's text
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    _cc_log(computer / ".claude" / "projects" / "-w" / "s1.jsonl")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": event, "prompt": "/ht all" if event == "UserPromptExpansion" else "ht all",
         "transcript_path": ""})))
    assert cli.main(["hook"]) == 0
    text = re.sub(r"\x1b\[[0-9;]*m", "", json.loads(capsys.readouterr().out)["reason"])
    assert "\x1b" not in text
    lines = text.split(f"\nDashboard\n  {overview.MORE}\n")[1].splitlines()
    assert lines[:2] == ["  Link: http://127.0.0.1:4829/secret/",
                         f"  It stops an hour after the last visit; {again} brings it back."]
    assert all(len(line) <= 64 for line in lines if not line.startswith("  File: "))  # as Claude Code shows them


@pytest.mark.parametrize("env, links", [
    ({}, False), ({"TERM": "linux"}, False), ({"TERM_PROGRAM": "Apple_Terminal"}, False),
    ({"VTE_VERSION": "5000"}, False),  # VTE 0.50.0 crashed on links
    ({"TMUX": "/tmp/tmux-1000/default,1,0"}, True), ({"TERM_PROGRAM": "iTerm.app"}, True),
    ({"TERM_PROGRAM": "vscode"}, True), ({"VTE_VERSION": "7600"}, True), ({"WT_SESSION": "x"}, True),
])
def test_the_link_opens_whole_only_where_the_terminal_shows_links(computer, capsys, monkeypatch, env, links):
    for key in ("TMUX", "TERM_PROGRAM", "VTE_VERSION", "WT_SESSION", "KITTY_WINDOW_ID"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(cli, "_link", lambda: serve.Link("http://127.0.0.1:4829/secret/"))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert cli.main(["all", _logs(computer)]) == 0
    link = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("  Link: "))
    url = "http://127.0.0.1:4829/secret/"
    assert link == f"  Link: \x1b]8;;{url}\x1b\\{url}\x1b]8;;\x1b\\" if links else link == f"  Link: {url}"


@pytest.mark.skipif(sys.platform in ("darwin", "win32", "cygwin"), reason="a browser there needs no display")
def test_open_with_no_browser_says_where_the_link_is(computer, capsys, monkeypatch):
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: pytest.fail("no browser can start without a display"))
    monkeypatch.setattr(cli, "_link", lambda: serve.Link("http://127.0.0.1:4829/secret/"))
    assert cli.main(["all", _logs(computer), "--open"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == ("No browser could start on this host. Open the link above "
                                                        "in your own browser.")
    opened = []
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    assert cli.main(["all", _logs(computer), "--open"]) == 0
    assert opened == ["http://127.0.0.1:4829/secret/"] and "No browser" not in capsys.readouterr().out


def test_pis_extension_names_its_own_command_for_bringing_the_link_back(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_link", lambda: serve.Link("http://127.0.0.1:4829/secret/"))
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_BRIDGE_SESSION_ID", raising=False)
    monkeypatch.setenv("HARNESSTAX_AGAIN", "/ht all")  # as integrations/pi/harnesstax.ts runs `all`
    assert cli.main(["all", _logs(computer)]) == 0
    assert "  It stops an hour after the last visit; /ht all brings it back." in capsys.readouterr().out.splitlines()


# What a log holds reaches the terminal as text: none of its control characters.

ESCAPES = "\x1b]52;c;ZWNobyBwd25lZA==\x07\x1b[2K\x1b[31mRED\x9b1m\x7f"  # OSC 52 sets the clipboard; \x9b: C1's CSI
CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")  # every control character but the newline


def test_control_characters_in_a_log_never_reach_the_terminal(computer, capsys, monkeypatch):
    """A tool's or a model's name, a subagent's type and a command in a log can hold control characters, such as OSC 52,
    which would set the clipboard. The report and the overview print that text without them, in their own colors."""
    from make_logs import cc_assistant, cc_usage, cc_user, write
    bash = {"type": "tool_use", "name": f"Bash{ESCAPES}", "input": {"command": f"cat README.md {ESCAPES}"}}
    model = f"claude-haiku-4-5{ESCAPES}"  # no price: the notes name it too
    log = write(computer / "logs" / "projects" / "-w" / "s.jsonl", [
        cc_user("u01", None, "go"),
        cc_assistant("a02", "u01", "r1", {**bash, "id": "c1"}, cc_usage(fresh=3000)),
        cc_user("u03", "a02", [{"type": "tool_result", "tool_use_id": "c1", "content": "z" * 3000}]),
        cc_assistant("a04", "u03", "r2", {"type": "text", "text": "ok"}, cc_usage(read=3000, write5m=1200))])
    subagents = log.parent / "s" / "subagents"
    write(subagents / "agent-x.jsonl", [  # the subagent repeats the main agent's call: the report quotes the command
        cc_user("v01", None, "look"),
        cc_assistant("w02", "v01", "q1", {**bash, "id": "d1"}, cc_usage(fresh=2000), model),
        cc_user("v03", "w02", [{"type": "tool_result", "tool_use_id": "d1", "content": "z" * 3000}]),
        cc_assistant("w04", "v03", "q2", {"type": "text", "text": "done"}, cc_usage(read=2000), model)])
    (subagents / "agent-x.meta.json").write_text(json.dumps({"agentType": f"Explore{ESCAPES}"}))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    for args in ([str(log)], ["all", str(computer / "logs"), "--no-link"]):
        assert cli.main(args) == 0
        out = capsys.readouterr().out
        text = re.sub(r"\x1b\[[0-9;]*m", "", out)  # the report's own colors
        assert BOLD in out and "]52;c;" in text and not CONTROL.search(text), args


@pytest.mark.skipif(sys.platform != "linux", reason="a file name that is not UTF-8, which macOS refuses")
def test_a_log_whose_name_is_not_utf8_is_read_and_its_report_saved(computer, capsys):
    log = _cc_log(computer / "logs" / "projects" / "-w" / os.fsdecode(b"caf\xe9\x7f.jsonl"))
    for _ in range(2):  # (the second time, from the cache)
        assert cli.main(["all", str(computer / "logs"), "--no-link"]) == 0
        assert capsys.readouterr().out.startswith("HarnessTax · 1 session · ")
    assert cli.main([str(log), "--save"]) == 0
    assert capsys.readouterr().out.startswith("HarnessTax · Claude Code session caf\ufffd · ")
    saved = sorted(f.name for f in cli.reports_dir().iterdir())
    assert saved == [f"claude-code-{log.stem}.json", f"claude-code-{log.stem}.txt"]  # and nothing half written


@pytest.mark.skipif(sys.platform == "win32", reason="no modes")
def test_only_you_may_open_the_folder_harnesstax_writes_to(computer):
    """Its files name your commands, folders and costs. The folder is made for you alone whatever the umask, and each
    writer closes it again if it was left open (by an older version, say); a folder given with --out is yours."""
    umask = os.umask(0o022)
    try:
        assert cli.main(["all", _logs(computer), "--no-link"]) == 0  # makes the folder
        home = prices.home()
        assert home.stat().st_mode & 0o777 == 0o700
        reports, _ = overview.collect(logs.everywhere([computer / "logs"]))
        sums = overview.summarize(reports)
        writers = {
            "cache": lambda: overview.collect([("claude-code", _cc_log(computer / "logs" / "s2.jsonl"))]),  # a new log
            "report": lambda: cli.save(reports[0]),
            "dashboard": lambda: dashboard.write(sums, reports, serve.page(), []),
            "server": lambda: serve._save({"port": 1}),
        }
        for name, write in writers.items():
            home.chmod(0o755)
            write()
            assert home.stat().st_mode & 0o777 == 0o700, name
        dashboard.write(sums, reports, computer / "elsewhere" / "d.html", [])
        assert (computer / "elsewhere").stat().st_mode & 0o777 == 0o755
    finally:
        os.umask(umask)


def test_a_report_that_cannot_be_saved_leaves_nothing_behind(tmp_path, monkeypatch):
    def full(*args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(cli.os, "replace", full)
    with pytest.raises(OSError):
        cli._write(tmp_path / "report.txt", "text")
    assert list(tmp_path.iterdir()) == []


# While `all` reads the logs: a coin at once on a terminal, then nothing left of it.

ERASE = "\r\x1b[2K" + "\x1b[A\x1b[2K" * 2  # the line of progress, then the two lines of the coin above it


def test_all_shows_a_coin_at_once_on_a_terminal_and_leaves_a_clean_screen(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_live", lambda stream: 80)  # stderr is a terminal 80 columns wide
    monkeypatch.setenv("NO_COLOR", "1")
    before = []
    read = cli.everything
    monkeypatch.setattr(cli, "everything", lambda *a: before.append(capsys.readouterr().err) or read(*a))
    assert cli.main(["all", _logs(computer), "--no-link"]) == 0
    out, err = capsys.readouterr()
    assert before == [" ▄▀▀▀▄\n █ $ █  HarnessTax accountant is working…\n ▀▄▄▄▀"]  # before any log is read
    assert err == "\r ▀▄▄▄▀  reading 1 of 1 session log…\x1b[K" + ERASE
    assert out.startswith("HarnessTax · 1 session · ")


def test_the_coin_is_silver_and_never_gold(computer, capsys, monkeypatch):
    """Gold is the accumulated context's: the coin's rim is gray, its $ and the name bold, how far it got gray."""
    monkeypatch.setattr(cli, "_live", lambda stream: 80)
    monkeypatch.setattr(cli, "_theme", lambda: "dark")
    monkeypatch.delenv("COLORTERM", raising=False)
    assert cli.main(["all", _logs(computer), "--no-link"]) == 0
    err = capsys.readouterr().err
    gray = foreground(PALETTES["dark"]["muted"])
    assert err.startswith(f" {gray}▄▀▀▀▄{END}\n {gray}█{END} {BOLD}${END} {gray}█{END}  {BOLD}HarnessTax{END} "
                          f"accountant is working…\n {gray}▀▄▄▄▀{END}")
    assert f"\r {gray}▀▄▄▄▀{END}  {gray}reading 1 of 1 session log…{END}\x1b[K" in err
    assert not any(foreground(color) in err for role, color in PALETTES["dark"].items() if color and role != "muted")


def test_a_terminal_too_narrow_for_the_coin_gets_the_line_of_progress_alone(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_live", lambda stream: 30)
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.main(["all", _logs(computer), "--no-link"]) == 0
    assert capsys.readouterr().err == "\rHarnessTax: reading 1 of 1 se\x1b[K\r\x1b[2K"  # 29 columns: no wrap


def test_the_coin_goes_even_when_all_stops_early(computer, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_live", lambda stream: 80)
    monkeypatch.setenv("NO_COLOR", "1")

    def stop(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "everything", stop)
    assert cli.main(["all", _logs(computer)]) == 130
    assert capsys.readouterr().err.endswith(ERASE)


def test_the_coin_never_shows_for_a_hook(computer, capsys, monkeypatch):
    """A hook answers with one JSON message on stdout, which Claude Code and Codex read; and its stderr is theirs."""
    monkeypatch.setattr(cli, "_live", lambda stream: pytest.fail("a hook has no terminal to draw on"))
    _cc_log(computer / ".claude" / "projects" / "-w" / "s1.jsonl")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptExpansion", "prompt": "/ht all", "transcript_path": ""})))
    assert cli.main(["hook"]) == 0
    out, err = capsys.readouterr()
    assert err == "" and json.loads(out)["decision"] == "block"


@pytest.mark.skipif(sys.platform == "win32", reason="no pseudo-terminals")
def test_only_a_terminal_whose_cursor_can_move_gets_the_coin(monkeypatch, tmp_path):
    """Not a pipe or a file (Pi's extension, a hook), nor a dumb terminal: Codex gives the commands it runs one."""
    import fcntl
    import pty
    import struct
    import termios
    assert cli._live(io.StringIO()) == 0
    with open(tmp_path / "out.txt", "w") as file:
        assert cli._live(file) == 0
    main, side = pty.openpty()
    fcntl.ioctl(side, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
    with os.fdopen(side, "w") as terminal:
        monkeypatch.setenv("TERM", "xterm-256color")
        assert cli._live(terminal) == 100
        monkeypatch.setenv("TERM", "dumb")
        assert cli._live(terminal) == 0
    os.close(main)


# The report printed after the agent exits: only once a shell has the terminal again.

def test_the_report_after_exit_waits_for_a_shell_to_have_the_terminal(monkeypatch, capsys):
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(cli, "_stdout_tty", lambda: "pts/7")
    front = iter(["Ss bash\nSl+ claude\n", "Ss+ bash\n"])  # the agent still has the terminal, then the shell
    monkeypatch.setattr(cli, "_run", lambda *command: next(front))
    cli._to_terminal("REPORT")
    assert capsys.readouterr().out == "\nREPORT\n"


def test_no_report_after_exit_while_the_agent_keeps_the_terminal(monkeypatch, capsys):
    # Codex 0.173 and later keep the session in a background server that outlives its window, and a hook can end
    # the session while the window still draws its screen: a report printed then would scramble it.
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(cli, "_stdout_tty", lambda: "pts/7")
    monkeypatch.setattr(cli, "_run", lambda *command: "Ss bash\nSl+ codex\n")
    monkeypatch.setattr(cli.os, "kill", lambda pid, signal: None)  # the process waited for is still running
    cli._to_terminal("REPORT", after=4242)
    cli._to_terminal("REPORT")
    assert capsys.readouterr().out == ""


def test_a_login_shell_in_the_foreground_counts_as_a_shell(monkeypatch):
    monkeypatch.setattr(cli, "_run", lambda *command: "Ss+ -zsh\nS+ /bin/bash\n")
    assert cli._shell_has_terminal("ttys003")
    assert not cli._shell_has_terminal(None)


def test_the_agents_terminal_is_found_above_a_login_shell_that_runs_the_hook(monkeypatch):
    # ps names a login shell -zsh: it runs the hook and exits with it, so the agent is the process above it
    processes = {"500": "ttys003   400 -zsh", "400": "ttys003   300 claude", "300": "ttys003     1 -zsh"}
    monkeypatch.setattr(cli.os, "getppid", lambda: 500)
    monkeypatch.setattr(cli, "_run", lambda *command: processes.get(command[-1], ""))
    assert cli._parent_tty() == ("ttys003", "400")


@pytest.mark.skipif(sys.platform == "win32", reason="no modes")
def test_a_folder_harnesstax_does_not_own_keeps_its_mode(tmp_path, monkeypatch):
    """A link named ~/.harnesstax leaves its target as it is, and so does someone else's folder given as
    HARNESSTAX_HOME: closing it would fail, or close a folder that other people use."""
    target = tmp_path / "shared"
    target.mkdir(mode=0o755)
    target.chmod(0o755)
    (tmp_path / "link").symlink_to(target)
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "link"))
    prices.private_home()
    assert target.stat().st_mode & 0o777 == 0o755
    monkeypatch.setenv("HARNESSTAX_HOME", str(target))
    uid = os.getuid()
    monkeypatch.setattr(prices.os, "getuid", lambda: uid + 1)  # as if it were someone else's
    prices.private_home()
    assert target.stat().st_mode & 0o777 == 0o755


def test_out_needs_a_full_path_once_the_working_folder_is_gone(computer, monkeypatch, capsys):
    gone = computer / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    assert cli.main(["all", _logs(computer), "--no-link", "--out", "d.html"]) == 1
    assert "give --out a full path" in capsys.readouterr().err
    assert not (prices.home() / "d.html").exists()
