"""Where each harness keeps its session logs, and reading one into a report."""

from __future__ import annotations

import itertools
import json
import os
import re
from pathlib import Path
from types import ModuleType

from .adapters import claude_code, codex, mca, open_log, pi
from .analysis import analyze
from .split import split

HARNESSES = {"claude-code": claude_code, "codex": codex, "pi": pi, "mca": mca}  # the name `--harness` takes, and the adapter
TITLES = {"claude-code": "Claude Code", "codex": "Codex", "pi": "Pi", "mca": "MCA"}  # each harness's name in a sentence
MARKED = 20  # how many of a log's first lines `written_by` looks through for the marks of a harness


def report(path: Path, harness: str | None = None) -> dict:
    """The report of one session log, as plain data."""
    adapter = HARNESSES[harness] if harness else detect(path)
    session = adapter.load(path)
    return analyze(session, split(session))


def detect(path: Path) -> ModuleType:
    """The adapter for a session log, from its name and first lines."""
    if path.name.startswith("rollout-"):
        return codex
    with open_log(path) as f:
        head = [f.readline() for _ in range(5)]
    for line in head:  # MCA and Pi logs both open with a header entry of type "session"
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("type") == "session":
            return mca if mca.is_mca_header(row) else pi
    return claude_code


def read_with(harness: str, path: Path) -> list[Path]:
    """The files besides the log that its report reads: a session's subagent logs (Claude Code, Codex), and what
    the Pi extension recorded of the session's prompts."""
    if harness == "claude-code":
        return sorted((path.parent / path.stem / "subagents").glob("agent-*"))
    if harness == "codex":
        return codex.subagent_logs(path)
    if harness == "pi":
        shapes = pi.shapes_file(path.stem.split("_", 1)[-1])
        return [shapes] if shapes.exists() else []
    if harness == "mca":
        return mca.subagent_logs(path)
    return []


def written_by(path: Path) -> str | None:
    """The harness whose session log this is, from the marks its first entries carry: Codex's session_meta, Pi's
    session header, Claude Code's sessionId and parentUuid (or the summaries and file snapshots that may come before
    them). None when it is no harness's: a report of it would only say that the session has no model calls yet."""
    with open_log(path) as f:
        for line in itertools.islice(f, MARKED):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            kind = row.get("type")
            if kind == "session_meta":
                return "codex"
            if kind == "session":
                return "mca" if mca.is_mca_header(row) else "pi"
            if "sessionId" in row or "parentUuid" in row or kind in ("summary", "file-history-snapshot"):
                return "claude-code"
    return None


def name(adapter: ModuleType) -> str:
    """The name of an adapter, as `--harness` takes it."""
    return next(k for k, a in HARNESSES.items() if a is adapter)


def latest(harness: str | None = None) -> Path | None:
    """The latest session started in the current folder, among the logs `all` reads (everywhere): in every ~/.claude*
    folder and Codex home, not only the ones CLAUDE_CONFIG_DIR and CODEX_HOME name, which a session run under
    another account's folder does not see."""
    cwd = os.getcwd()
    found = []
    if harness in (None, "claude-code"):
        project = re.sub(r"[^A-Za-z0-9]", "-", cwd)  # the folder Claude Code keeps a project's logs in
        found += [f for f in claude_code.sessions() if f.parent.name == project]
    if harness in (None, "codex"):
        newest = sorted(_codex_rollouts(), key=_mtime, reverse=True)[:codex.RECENT]
        found += [f for f in newest if codex._meta(f).get("cwd") == cwd and not codex.is_subagent(f)][:1]
    if harness in (None, "pi"):
        newest_pi = pi.find(cwd)  # Pi's find already looks where `all` does
        if newest_pi:
            found.append(newest_pi)
    if harness in (None, "mca"):
        newest_mca = mca.find(cwd)
        if newest_mca:
            found.append(newest_mca)
    return max(found, key=_mtime, default=None)


def find_id(session_id: str, harness: str | None = None) -> list[Path]:
    """The main session logs whose id starts with `session_id`, among the logs `all` reads: so the start of the id
    that a report's first line shows finds its session. One log per session (the newest, when a copied config
    folder holds the session twice); several when the start given is shared, unless one id is exactly it."""
    wanted = session_id.lower()
    found: dict[tuple[str, str], Path] = {}
    for harness_name, files in (("claude-code", claude_code.sessions), ("codex", _codex_rollouts),
                                ("pi", pi.sessions), ("mca", mca.sessions)):
        if harness not in (None, harness_name):
            continue
        for f in files():
            sid = _session_id(harness_name, f)
            if not sid.lower().startswith(wanted) or (harness_name == "codex" and codex.is_subagent(f)):
                continue
            key = (harness_name, sid)
            if key not in found or _mtime(f) > _mtime(found[key]):
                found[key] = f
    exact = [f for (_, sid), f in found.items() if sid.lower() == wanted]
    return exact or list(found.values())


def _session_id(harness: str, path: Path) -> str:
    """A session's id, from its log's name: Claude Code's <id>.jsonl, Codex's rollout-<time>-<id>.jsonl (or
    .jsonl.zst), Pi's <time>_<id>.jsonl. Each harness also writes this id inside the log."""
    stem = path.name.split(".")[0]
    if harness == "codex":
        match = re.match(r"rollout-\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d-(.+)", stem)
        return match.group(1) if match else stem
    return stem.split("_", 1)[-1] if harness == "pi" else stem


def _codex_rollouts() -> list[Path]:
    """Every rollout in the Codex homes that `all` reads (as codex.sessions finds them), subagents' included. Telling
    a subagent's rollout apart means reading it, which for thousands of compressed rollouts takes seconds: a lookup
    does that only for the few rollouts it keeps."""
    homes = {codex.sessions_dir().parent.resolve()} | {d.resolve() for d in Path.home().glob(".codex*") if d.is_dir()}
    return [f for home in sorted(homes) for folder in ("sessions", "archived_sessions")
            for f in codex.rollouts(home / folder)]


def _mtime(path: Path) -> float:
    """When a log was last written; 0 for one gone since it was listed."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def everywhere(folders: list[Path] | None = None) -> list[tuple[str, Path]]:
    """Every main session log (a subagent's log is read with its parent's), as (harness, path): where the harnesses
    keep them, or in the given folders."""
    if not folders:
        return [(n, f) for n, a in HARNESSES.items() for f in a.sessions()]
    found = {}  # by the file itself: a folder and a folder inside it, or a link, find a log twice
    for folder in folders:
        if folder.is_file():  # a log given by itself
            files = [folder]
        else:  # every log below the folder: .jsonl files, and Codex's compressed rollouts too
            files = sorted(folder.rglob("*.jsonl")) + sorted(codex.rollouts(folder))
        for f in files:
            if ".trash" in f.parts or f.name == "index.jsonl":
                continue
            try:
                adapter = detect(f)
            except OSError:  # a broken link, say: overview.collect reports it as a log it could not read
                adapter = claude_code
            if ((adapter is claude_code and "subagents" in f.parts)
                    or (adapter is codex and codex.is_subagent(f))
                    or (adapter is mca and mca.is_subagent(f))):
                continue
            found.setdefault(f.resolve(), (name(adapter), f))
    return list(found.values())
