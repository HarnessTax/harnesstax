"""harnesstax: where a coding agent session's tokens go.

  harnesstax [SESSION]     a session's report; without SESSION, the latest
                           session started in this folder
  harnesstax all [FOLDER]  every session: an overview, and a dashboard
  harnesstax last          the report saved most recently
  harnesstax statusline    a line for Claude Code's status line
  harnesstax hook          what the plug-ins run for /ht
  harnesstax help COMMAND  more about a command
"""

# The docstring above is also what `harnesstax --help` prints first (see _report_parser), line for line.

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from . import dashboard, overview, prices, serve
from .adapters import claude_code, codex
from .formatting import PALETTES, plural, terminal_styles
from .logs import HARNESSES, TITLES, detect, everywhere, find_id, latest, report, written_by
from .report import NO_CALLS, calls, render, summary

COMMANDS = ("all", "last", "statusline", "help")  # named when a first word is neither a command nor a file
HELP_WIDTH = 80  # the widest line of --help, however wide the terminal

# A prompt the hook answers itself: /ht, ht, /harnesstax:ht or harnesstax, then optionally "all". Codex's $ht is
# left to its ht skill, so that Codex answers it in its reply, which shows wherever the session is followed.
COMMAND = re.compile(r"^\s*/?(harnesstax:)?(ht|harnesstax)(\s+all)?\s*$")

# What Codex's terminal app shows under a report it shows in color: the report comes as the hook's message, and a
# block needs a reason as well, which Codex shows as plain text (see _answer_prompt).
ANSWERED = "HarnessTax answered this prompt without a model call."

# What Claude reads above the report when /ht answers through it (see _hook).
FOR_CLAUDE = ("The user asked for this HarnessTax report with /ht. Show it to them exactly as printed, in a code block, "
              "with no commentary.")

# The status line's summary is refreshed in the background once the session has moved on: at most every
# REFRESH_EVERY seconds, and no more often than every REFRESH_FACTOR times as long as the last refresh took, so that
# refreshing a long session does not keep a processor busy. A refresh holds a lock; a lock older than LOCK_EXPIRES
# seconds is taken to be left over from a refresh that died.
REFRESH_EVERY = 30.0
REFRESH_FACTOR = 10
LOCK_EXPIRES = 300
PARENTS = 4  # how far up the process tree to look for the terminal the agent runs in
# A shell that runs a hook command exits with it; a shell in a terminal's foreground means the agent has exited.
SHELLS = {"sh", "dash", "bash", "zsh", "fish", "ksh", "tcsh", "csh", "nu"}

# What `harnesstax all` shows on a terminal at once, while it finds and reads the logs, which takes a few seconds even
# when nothing is new: a coin, and beside it how far the reading has got.
COIN = (" ▄▀▀▀▄", " █ $ █", " ▀▄▄▄▀")
WORKING = "HarnessTax accountant is working…"


class Problem(Exception):
    """Something the user can put right, said in one line (main prints it after "harnesstax: ")."""


def main(argv: list[str] | None = None) -> int:
    """Run a command: report (the default), all, last, statusline, hook or help. A problem the user can put right,
    such as a file that is not there, ends in one line that says so, not in a traceback."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        return _command(argv)
    except Problem as e:
        print(f"harnesstax: {e}", file=sys.stderr)
    except BrokenPipeError:  # whatever read the output stopped early (harnesstax all | head): nothing to say
        _drop_output()
    except OSError as e:  # a file that cannot be read or written: its name and why
        print(f"harnesstax: {_reason(e)}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


def _command(argv: list[str]) -> int:
    """The command that the first word names; a report when it names none."""
    command, rest = (argv[0], argv[1:]) if argv else ("", [])
    if command == "help":
        return _help(rest)
    if command == "last":
        return _last(rest)
    if command == "all":
        return _all(rest)
    if command == "serve":  # started by `all` in the background (serve.py)
        return serve.run()
    if command in ("statusline", "hook"):
        return _from_agent(command, rest)
    return _report_command(rest if command == "report" else argv)


def _reason(e: OSError) -> str:
    """An OSError in words: "No such file or directory: x.jsonl" rather than "[Errno 2] ...". An OSError raised
    with a sentence of its own (a compressed log with nothing to read it) keeps that sentence."""
    if e.strerror and e.filename:
        return f"{e.strerror}: {e.filename}"
    return e.strerror or str(e)


def _drop_output() -> None:
    """Send what is left of the output nowhere, so that Python does not fail again writing it at exit."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):  # no file behind sys.stdout (under a test, say)
        pass


def _help(argv: list[str]) -> int:
    """`harnesstax help [COMMAND]`: what the commands do, or what one does."""
    topic = argv[0] if argv else ""
    if topic in ("statusline", "hook"):
        print(_about(topic))
        return 0
    {"all": _all_parser, "last": _last_parser}.get(topic, _report_parser)().print_help()
    return 0


def _parser(prog: str, description: str, laid_out: bool = False) -> argparse.ArgumentParser:
    """A command's parser, whose --help fits in HELP_WIDTH columns, however wide the terminal. A description
    `laid_out` already (the commands in this module's docstring) keeps its lines; another is wrapped."""
    kind = argparse.RawDescriptionHelpFormatter if laid_out else argparse.HelpFormatter

    def formatter(prog: str, **options) -> argparse.HelpFormatter:
        return kind(prog, width=min(HELP_WIDTH, shutil.get_terminal_size().columns - 2), **options)
    return argparse.ArgumentParser(prog=prog, description=description, formatter_class=formatter)


def _report_parser() -> argparse.ArgumentParser:
    """The arguments of a report, `harnesstax [SESSION]`, whose --help begins with the module's docstring."""
    p = _parser("harnesstax", __doc__, laid_out=True)
    p.add_argument("session", nargs="?", metavar="SESSION", help="a session log; by default, the latest one started "
                   "in this folder")
    p.add_argument("--harness", choices=sorted(HARNESSES), help="which harness wrote the log (by default, found "
                   "from the log)")
    p.add_argument("--session-id", metavar="ID", help="find the session log by its id, or by the start of it, as "
                   "a report's first line shows it")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--save", action="store_true", help=f"also save it in {reports_dir()}")
    p.add_argument("--tty", action="store_true", help=argparse.SUPPRESS)  # print to the terminal (used after /exit)
    p.add_argument("--after", type=int, help=argparse.SUPPRESS)  # with --tty: print once this process has exited
    return p


def _report_command(argv: list[str]) -> int:
    """`harnesstax report`: one session's report, as text or JSON."""
    args = _report_parser().parse_args(argv)
    path = _session_path(args)
    result = report(path, args.harness)
    if not calls(result):
        if args.tty:
            return 0  # the agent closed before its first call: nothing to report
        _check_log(path, args.harness)
    if args.save:
        save(result)
    if args.json:
        text = json.dumps({**result, "summary": summary(result)}, indent=1, default=str)
    else:
        text = render(result, theme=_printed_theme(result["harness"] == "Claude Code"))
    if args.tty:
        _to_terminal(text, args.after)
    else:
        print(text)
    return 0


def _session_path(args: argparse.Namespace) -> Path:
    """The log the report reads: the one given, the one with the given id, or the latest one started in this
    folder. A Problem when there is none."""
    if args.session:
        path = Path(args.session)
        if path.is_dir():
            raise Problem(f"{path} is a folder. To read the logs in it, run: harnesstax all {shlex.quote(str(path))}")
        if not path.exists():
            if re.fullmatch(r"[\w-]+", args.session):  # a word, such as a command mistyped
                raise Problem(f"no command or file named {args.session}. Commands: {', '.join(COMMANDS)}.")
            raise Problem(f"no such file: {path}")
        return path
    if args.session_id:
        found = find_id(args.session_id, args.harness)
        if not found:
            raise Problem(f"no session with id {args.session_id}.")
        if len(found) > 1:
            raise Problem(f"{len(found)} sessions have an id that starts with {args.session_id}: give more of it.")
        return found[0]
    path = latest(args.harness)
    if path is None:
        which = f"{TITLES[args.harness]} session" if args.harness else "session"
        raise Problem(f"no {which} started in this folder. Give a session log's path, or run harnesstax all.")
    return path


def _check_log(path: Path, harness: str | None) -> None:
    """A log with no model calls reads as a session that has not started yet. Raise a Problem when it is not a
    session log at all, or when it is another harness's than `harness` (the --harness given). An empty file is a
    log its harness has not written to yet."""
    by = written_by(path)
    if by is None and path.stat().st_size:
        raise Problem(f"{path} is not a session log of Claude Code, Codex or Pi.")
    if harness and by and by != harness:
        raise Problem(f"{path} is a {TITLES[by]} log, not a {TITLES[harness]} one.")


def reports_dir() -> Path:
    """Where reports are saved, as text and as JSON."""
    return prices.home() / "reports"


def save(result: dict) -> Path:
    """Save a report as text and as JSON, with its summary and the time it was saved; return the text file."""
    folder = reports_dir()
    prices.private_home()
    folder.mkdir(exist_ok=True)
    stem = folder / f"{result['harness'].lower().replace(' ', '-')}-{result['session']}"
    _write(stem.with_suffix(".txt"), render(result) + "\n")
    _write(stem.with_suffix(".json"), json.dumps({**result, "summary": summary(result), "saved": time.time()},
                                                 default=str))
    return stem.with_suffix(".txt")


def _write(path: Path, text: str) -> None:
    """Write a file whole: whoever reads it meanwhile (the status line) sees the old content or the new one. A write
    that fails leaves nothing behind."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        part.write_text(text)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)  # there still only if the write failed


def _all_parser() -> argparse.ArgumentParser:
    """The arguments of `harnesstax all`."""
    p = _parser("harnesstax all", "Every session on this host: an overview, and a dashboard at a link.")
    p.add_argument("folders", nargs="*", type=Path, metavar="FOLDER", help="read the session logs in these folders "
                   "instead of where the harnesses keep them")
    p.add_argument("--out", type=Path, metavar="FILE", help=f"write the dashboard to FILE, with no link to it (by "
                   f"default: {serve.page()})")
    p.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    p.add_argument("--no-link", action="store_true", help="only write the dashboard's file, with no server on this "
                   "host to give it a link")
    return p


def _all(argv: list[str]) -> int:
    """`harnesstax all`: the overview of every session, and the dashboard."""
    args = _all_parser().parse_args(argv)
    for folder in args.folders:
        if not folder.exists():
            raise Problem(f"no such folder: {folder}")
    if args.out:
        try:
            args.out = args.out.absolute()  # the logs are read from another folder (overview._elsewhere)
        except OSError:
            raise Problem("the folder you are in no longer exists: give --out a full path.") from None
    theme, remote = _theme(), _seen_remotely()
    prices.table()  # what it says of a price file it leaves out prints now, above the coin, not among its lines
    with _working(theme) as progress:  # reading the logs and starting the link's server
        sums, notes, path = everything(args.folders, args.out, progress)
        # The link shows the dashboard at its usual place only, so that writing one elsewhere (--out) leaves it alone.
        # A phone or a browser following the session from elsewhere could not open it.
        usual = path is not None and path.resolve() == serve.page().resolve()
        link = _link() if usual and not args.no_link and remote != "cloud" else None
    if path is None:  # nothing found: the dashboard and its link stay as they were
        print(overview.render(sums, notes))
        return 1
    url = link and link.url
    # What brings a stopped link back: Pi's extension runs this command for /ht all, and says so in HARNESSTAX_AGAIN.
    again = os.environ.get("HARNESSTAX_AGAIN") or "the same command"  # it may have been uvx harnesstax all
    lines = serve.describe(path, url, link and link.was, again, remote)
    if url and sys.stdout.isatty() and _hyperlinks():
        lines = [line.replace(url, _hyperlink(url)) if line.startswith("Link: ") else line for line in lines]
    print(overview.render(sums, notes, lines, theme=_printed_theme()))
    if args.open and not _open(url or path.resolve().as_uri()):
        where = "the link above in your own browser" if url else "the file above in a browser"
        print(f"No browser could start on this host. Open {where}.")
    return 0


def _link() -> serve.Link | None:
    """The dashboard's link, from a server on this computer (serve.py); None when none could start."""
    try:
        return serve.link(lambda: _background(["serve"]))
    except Exception:  # the link is a convenience: it must never cost the overview
        return None


def _open(url: str) -> bool:
    """Open a link in a browser; False when none could start. Where browsers need a display (Linux, say), none can
    start without one, as over SSH, unless BROWSER names one: only a text browser could, in this very terminal, and
    it could not show the dashboard."""
    graphical = sys.platform in ("darwin", "win32", "cygwin") or any(
        os.environ.get(name) for name in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"))
    try:
        return graphical and webbrowser.open(url)
    except webbrowser.Error:
        return False


def _hyperlinks() -> bool:
    """Whether the terminal turns an OSC 8 sequence into a link, which opens whole even when a narrow pane cuts it
    in two. Only where that is known: in tmux, which passes the link on to a terminal that shows links and drops it
    for one that does not, and in terminals that say who they are and show links. Elsewhere (the Linux console, say)
    the sequence could show as text."""
    env = os.environ
    if env.get("TMUX") or env.get("WT_SESSION") or env.get("KITTY_WINDOW_ID"):
        return True
    if env.get("TERM_PROGRAM") in ("tmux", "iTerm.app", "WezTerm", "ghostty", "vscode"):
        return True
    vte = env.get("VTE_VERSION", "")  # GNOME Terminal and the others built on VTE: from 0.50.1 (0.50.0 crashed)
    return vte.isdigit() and int(vte) > 5000


def _hyperlink(url: str) -> str:
    """A link the terminal opens whole (OSC 8): the URL shows as it is, with the link around it."""
    return f"\x1b]8;;{url}\x1b\\{url}\x1b]8;;\x1b\\"


def everything(folders: list[Path] | None = None, out: Path | None = None,
               progress: Callable[[int, int], None] | None = None):
    """Read every session and write the dashboard (at `out`, by default where the link shows it), telling `progress`
    how many of the logs to read have been read. Return the sums, notes on what was left out, and the dashboard's
    path: None when no session was found, and then nothing is written, so that an empty page does not take the place
    of the last one, which the link may be showing."""
    reports, failed = overview.collect(everywhere(folders), progress)
    sums = overview.summarize(reports)
    notes = overview.notes(sums, failed)
    if not sums["all"]["sessions"]:
        return sums, notes, None
    return sums, notes, dashboard.write(sums, reports, out or serve.page(), notes, _where(folders))


@contextmanager
def _working(theme: str | None) -> Iterator[Callable[[int, int], None] | None]:
    """While `all` finds and reads the logs: a coin on stderr at once, with how far the reading has got beside it,
    then nothing left of either, so that the overview starts where the coin was. Only on a terminal that can move its
    cursor: never for a hook, Pi's panel or Codex, which read the output. Gives the function that shows how far the
    reading has got, or None. On a terminal too narrow for the coin, the line of progress alone."""
    width = _live(sys.stderr)
    if not width:
        yield None
        return
    styles = terminal_styles(PALETTES[theme], False) if theme else {}
    bold, gray = styles.get("title", ("", "")), styles.get("muted", ("", ""))

    def drawn(line: str) -> str:
        """A line of the coin: a gray rim (silver, and calm) around a bold $."""
        rim = re.sub(r"[^ $]+", lambda run: f"{gray[0]}{run[0]}{gray[1]}", line)  # each run of blocks, gray
        return rim.replace("$", f"{bold[0]}${bold[1]}")

    coin = width > len(COIN[1]) + 2 + len(WORKING)
    if coin:  # its last line is the line of progress; the cursor stays on it
        name = "HarnessTax"
        sys.stderr.write(f"{drawn(COIN[0])}\n{drawn(COIN[1])}  {bold[0]}{name}{bold[1]}{WORKING[len(name):]}\n"
                         f"{drawn(COIN[2])}")
        sys.stderr.flush()

    def show(n: int, total: int) -> None:
        """Rewrite the line of progress: how many of the `total` logs to read have been read."""
        lead = f"{COIN[2]}  " if coin else "HarnessTax: "
        text = f"reading {n:,} of {plural(total, 'session log')}…"[: width - 1 - len(lead)]  # cut to fit the line
        sys.stderr.write(f"\r{drawn(lead) if coin else lead}{gray[0]}{text}{gray[1]}\x1b[K")
        sys.stderr.flush()

    try:
        yield show
    finally:  # the line of progress, then each line of the coin above it (erasing the screen to its end instead
        # would, in tmux, keep the coin in the scrollback)
        sys.stderr.write("\r\x1b[2K" + "\x1b[A\x1b[2K" * (len(COIN) - 1 if coin else 0))
        sys.stderr.flush()


def _live(stream) -> int:
    """The width of the terminal `stream` writes to, if it is one whose cursor can move; else 0: a pipe or a file (a
    hook's output, Pi's panel), or a terminal that says it is dumb, as the one Codex gives a command."""
    try:
        if not stream.isatty() or os.environ.get("TERM") == "dumb":
            return 0
        return os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):  # no file behind the stream (under a test, say)
        return 0


def _where(folders: list[Path] | None) -> str:
    """Where the sessions were found, for the dashboard's title."""
    if not folders:
        return "on this host"
    return f"in {folders[0]}" if len(folders) == 1 else f"in {len(folders)} folders"


def _last_parser() -> argparse.ArgumentParser:
    """The arguments of `harnesstax last`: none but --help."""
    return _parser("harnesstax last", "Print the report saved most recently, such as the one printed when a session "
                   "ended.")


def _last(argv: list[str]) -> int:
    """`harnesstax last`: print the report saved most recently."""
    _last_parser().parse_args(argv)
    files = sorted(reports_dir().glob("*.txt"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise Problem("no saved report yet.")
    print(files[-1].read_text(), end="")
    return 0


def _from_agent(command: str, argv: list[str]) -> int:
    """`statusline` and `hook`, which read what Claude Code or Codex sends on stdin. Typed in a terminal, they would
    wait for it forever: there, they say what they are for instead."""
    if argv[:1] in (["-h"], ["--help"]) or sys.stdin is not None and sys.stdin.isatty():
        print(_about(command))
        return 0
    try:
        data = json.load(sys.stdin)
    except (ValueError, OSError, AttributeError):  # not a hook's input, or none: do nothing rather than fail the hook
        return 0
    if not isinstance(data, dict):
        return 0
    return _statusline(data) if command == "statusline" else _hook(data)


def _about(command: str) -> str:
    """What `statusline` or `hook` is for, and how to set it up."""
    if command == "statusline":
        settings = claude_code.config_dir() / "settings.json"
        try:
            settings = Path("~") / settings.relative_to(Path.home())
        except ValueError:  # outside the home folder: the whole path
            pass
        return (f"Claude Code's status line runs this. Add to {settings}:\n"
                '  {"statusLine": {"type": "command", "command": "harnesstax statusline"}}')
    return ("The HarnessTax plug-ins for Claude Code and Codex run this to answer /ht.\n"
            "To set it up, install a plug-in: the README says how.")


def _statusline(data: dict) -> int:
    """Print the saved summary of this session, and refresh it in the background when the session moved on."""
    path = Path(data.get("transcript_path") or "")
    if not path.is_file():
        return 0
    saved = reports_dir() / f"claude-code-{path.stem}.json"
    try:
        previous = json.loads(saved.read_text())
    except (OSError, ValueError):  # none yet, or broken
        previous = None
    stale = previous is None or path.stat().st_mtime > previous["saved"]  # the session moved on since
    lock = reports_dir() / f".refresh-{path.stem}"
    if stale and not _refreshing(lock):
        took = previous.get("took", 1.0) if previous else 1.0  # seconds the last refresh took
        if previous is None or time.time() - previous["saved"] > max(REFRESH_EVERY, REFRESH_FACTOR * took):
            prices.private_home()
            reports_dir().mkdir(exist_ok=True)
            lock.touch()
            _background(["report", str(path), "--harness", "claude-code", "--save"], cleanup=lock)
    print(f"HarnessTax {previous['summary']}" if previous else "HarnessTax: measuring…")
    return 0


def _refreshing(lock: Path) -> bool:
    """Whether a refresh of the status line's summary is running: its lock is there, and not so old (LOCK_EXPIRES)
    that it must be left over from a refresh that died."""
    return lock.exists() and time.time() - lock.stat().st_mtime <= LOCK_EXPIRES


def _hook(data: dict) -> int:
    """Hooks of Claude Code and Codex: /ht on request, a summary after each compaction, a report after exit."""
    event = data.get("hook_event_name")
    path = Path(data.get("transcript_path") or "")
    if event in ("UserPromptExpansion", "UserPromptSubmit"):  # Claude Code: /ht; Codex: a prompt that is just ht
        return _answer_prompt(event, data.get("prompt") or "", path)
    if not path.is_file():
        return 0
    harness = path_harness(path)
    if event == "PostCompact" or (event == "SessionStart" and data.get("source") == "compact"):
        result = report(path, harness)  # after a compaction: the session so far, in one line
        save(result)
        ask = "/ht" if harness == "claude-code" else "ht"
        print(json.dumps({"systemMessage": f"HarnessTax so far: {summary(result)} ({ask} for the full report)"}))
    elif event == "SessionEnd" and data.get("reason") not in ("resume", "clear"):
        # The agent's terminal and process: the report prints there once the agent has closed its screen.
        agent = _parent_tty() or (_codex_tty(data.get("cwd") or "") if harness == "codex" else None)
        args = ["report", str(path), "--harness", harness, "--save", "--tty"]
        _background(args + ["--after", agent[1]] if agent else args, tty=agent[0] if agent else None)
    return 0


def _answer_prompt(event: str, prompt: str, path: Path) -> int:
    """Answer a prompt that asks for HarnessTax (/ht, or /ht all) in the model's place, and let any other prompt
    through to the model. `path` is the session's log."""
    command = COMMAND.match(prompt)
    if not command:
        return 0
    claude = event == "UserPromptExpansion"  # else Codex
    # Remote Control shows a hook's answer only in the terminal, not on the phone or in the browser. There, the
    # report goes to Claude instead, which shows it in its reply, at the cost of one model call.
    remote = claude and _seen_remotely()
    if claude:
        theme = None if remote else _theme()
    else:  # Codex: colors in its terminal app, which shows them in a hook's message; elsewhere, plain text
        theme = _theme(claude_code_report=False) if path.is_file() and codex.shows_colors(path) else None
    if command.group(3):  # /ht all: every session
        sums, notes, page = everything()
        link = _link() if page and remote != "cloud" else None
        again = "/ht all" if claude else "ht all"
        where = serve.describe(page, link and link.url, link and link.was, again, remote) if page else None
        text = overview.render(sums, notes, where, theme, body=claude)
    elif path.is_file():
        result = report(path, path_harness(path))
        save(result)
        text = render(result, theme, body=claude)
    else:  # the first prompt of a session, before its log exists
        text = NO_CALLS
    if remote:
        context = f"{FOR_CLAUDE}\n\n{text}"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}))
        return 0
    # Block the prompt, so that the model never sees it, and show the report as the reason.
    out = {"decision": "block", "reason": text}
    if claude:
        out["hookSpecificOutput"] = {"hookEventName": event, "suppressOriginalPrompt": True}
    elif theme and "\x1b[" in text:  # Codex's terminal app shows a reason as plain text, a message in its colors
        out = {"decision": "block", "reason": ANSWERED, "systemMessage": text}
    print(json.dumps(out))
    return 0


def _seen_remotely() -> str:
    """Where else the session may be followed: "phone" when Claude Code is connected through Remote Control (it sets
    CLAUDE_CODE_BRIDGE_SESSION_ID), "cloud" for a Claude Code session in the cloud (CLAUDE_CODE_REMOTE), "" for
    neither. The hook cannot tell where /ht was typed, so while either holds, /ht answers through Claude. With
    Remote Control the person is often at their computer too, where the link opens (through SSH if need be), so `all`
    keeps it and says which computer it opens on; in the cloud no browser can reach a link, so there is none."""
    if os.environ.get("CLAUDE_CODE_REMOTE") == "true":
        return "cloud"
    return "phone" if os.environ.get("CLAUDE_CODE_BRIDGE_SESSION_ID") else ""


def path_harness(path: Path) -> str:
    """The harness of a hook's transcript: Codex's rollouts, Claude Code's sessions."""
    return "codex" if detect(path) is codex else "claude-code"


def _background(args: list[str], cleanup: Path | None = None, tty: str | None = None) -> None:
    """Run harnesstax in a detached process, so the hook returns at once; its output goes to the terminal `tty`."""
    out = None
    if tty:
        try:
            out = open(tty if tty.startswith("/") else f"/dev/{tty}", "w")
        except OSError:
            pass
    out = out or subprocess.DEVNULL
    command = [sys.executable, "-c", _RUN, str(Path(__file__).resolve().parent.parent), *args]
    if cleanup:
        command = [sys.executable, "-c", _WITH_CLEANUP, str(cleanup), *command]
    subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL,
                     start_new_session=True, env=os.environ.copy())


# Run harnesstax with its own folder (the first argument) first on the module path. `python -c` would put the
# working directory there, which for a hook is the user's project: a project file such as json.py would be imported.
_RUN = "import sys; sys.path[0] = sys.argv.pop(1); from harnesstax.cli import main; sys.exit(main())"

# Run a command, then delete a lock file and record how long the command took in the saved report.
_WITH_CLEANUP = """
import sys
sys.path.pop(0)  # the working directory: see _RUN
import json, os, subprocess, time
from pathlib import Path
lock, command = Path(sys.argv[1]), sys.argv[2:]
start = time.time()
subprocess.run(command)
saved = lock.with_name(lock.name.replace('.refresh-', 'claude-code-') + '.json')
try:
    data = json.loads(saved.read_text())
    data['took'] = time.time() - start
    part = saved.with_name(saved.name + '.part')
    part.write_text(json.dumps(data))
    os.replace(part, saved)
except (OSError, ValueError):
    pass
lock.unlink(missing_ok=True)
"""


def _run(*command: str) -> str:
    """What a command prints, or "" when it cannot run."""
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout
    except OSError:
        return ""


def _parent_tty() -> tuple[str, str] | None:
    """The terminal the agent runs in, and the agent's process. Hooks run without a terminal, so this asks for
    their parents'."""
    pid = str(os.getppid())
    for _ in range(PARENTS):
        out = _run("ps", "-o", "tty=,ppid=,comm=", "-p", pid).split(None, 2)
        if len(out) < 3:
            return None
        tty, parent, command = out
        # (a login shell's name starts with "-": -zsh)
        if tty not in ("?", "??", "-") and os.path.basename(command.strip()).lstrip("-") not in SHELLS:
            return tty, pid
        pid = parent
    return None


def _codex_tty(cwd: str) -> tuple[str, str] | None:
    """Codex's shared background server runs hooks away from any terminal: the terminal and process of the Codex
    window running in the session's folder, if there is exactly one."""
    found = []
    for line in _run("ps", "-eo", "pid=,tty=,comm=").splitlines():
        fields = line.split(None, 2)
        if len(fields) < 3:
            continue
        pid, tty, command = fields
        if (os.path.basename(command.strip()) == "codex" and tty not in ("?", "??", "-")  # a Codex with a terminal
                and cwd and _cwd(pid) == os.path.realpath(cwd)):
            found.append((tty, pid))
    return found[0] if len({tty for tty, _ in found}) == 1 else None


def _cwd(pid: str) -> str:
    """A process's working folder (Linux: /proc; macOS: lsof)."""
    try:
        return os.path.realpath(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        out = _run("lsof", "-a", "-p", pid, "-d", "cwd", "-Fn")
        return next((os.path.realpath(line[1:]) for line in out.splitlines() if line.startswith("n")), "")


def _theme(claude_code_report: bool = True) -> str | None:
    """The report's colors: "dark" or "light", "unknown" when nothing says which, or None if the user turned colors
    off (https://no-color.org). For a Claude Code report, Claude Code's theme setting when it names one; else the
    terminal's COLORFGBG; else "unknown", whose colors leave the text in the terminal's own color and read on either
    background.
    (When the setting is "auto", Claude Code asks the terminal itself, which a hook cannot do while it runs.)"""
    if os.environ.get("NO_COLOR"):
        return None
    try:
        settings = claude_code.config_dir() / "settings.json"
        setting = str(json.loads(settings.read_text()).get("theme") or "") if claude_code_report else ""
    except (OSError, ValueError, AttributeError):
        setting = ""
    if setting.startswith(("dark", "light")):  # dark, light, and their -daltonized and -ansi variants
        return setting.split("-")[0]
    background = os.environ.get("COLORFGBG", "").split(";")[-1]
    if background.isdigit() and int(background) <= 15:  # one of the 16 ANSI colors: 0 to 6 and 8 are the dark ones
        return "dark" if int(background) <= 6 or int(background) == 8 else "light"
    return "unknown"


def _printed_theme(claude_code_report: bool = True) -> str | None:
    """The colors of what `harnesstax` and `harnesstax all` print: on a terminal, those of the theme found (_theme);
    through a pipe or into a file, none. HARNESSTAX_COLOR names a palette (dark, light or unknown) to print in even
    there: Pi's extension reads the output through a pipe and shows it in a panel. NO_COLOR turns colors off
    either way."""
    asked = os.environ.get("HARNESSTAX_COLOR")
    if asked in PALETTES:
        return None if os.environ.get("NO_COLOR") else asked
    return _theme(claude_code_report) if sys.stdout.isatty() else None


def _to_terminal(text: str, after: int | None = None) -> None:
    """Print the report in the agent's terminal once the agent (process `after`) has exited and a shell has the
    terminal back. Printed while the agent still draws its screen, the report would scramble it: Codex 0.173 and
    later keep the session in a background server that outlives its window. Then nothing prints, and the saved
    report stays for `harnesstax last`."""
    for _ in range(300 if after else 0):  # every 0.1 second, for up to 30 seconds
        try:
            os.kill(after, 0)
        except ProcessLookupError:
            break
        except OSError:
            pass
        time.sleep(0.1)
    else:
        if after:
            return  # still running
    for _ in range(50):  # the shell takes the terminal back a moment after the agent exits
        if _shell_has_terminal(_stdout_tty()):
            break
        time.sleep(0.1)
    else:
        return
    try:
        sys.stdout.write("\n" + text + "\n")
        sys.stdout.flush()
    except OSError:
        pass


def _stdout_tty() -> str | None:
    """The terminal this process prints to, as ps names it (pts/3, ttys003), or None."""
    try:
        return os.ttyname(sys.stdout.fileno()).removeprefix("/dev/")
    except (OSError, ValueError, AttributeError):
        return None


def _shell_has_terminal(tty: str | None) -> bool:
    """Whether the processes in the foreground of terminal `tty` are all shells, as when an agent has exited."""
    if not tty:
        return False
    rows = [line.split(None, 1) for line in _run("ps", "-t", tty, "-o", "stat=,comm=").splitlines()]
    front = [os.path.basename(row[1].strip()).lstrip("-") for row in rows if len(row) == 2 and "+" in row[0]]
    return bool(front) and all(command in SHELLS for command in front)
