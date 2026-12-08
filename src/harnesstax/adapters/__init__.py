"""Adapters: one module per harness (claude_code, codex, pi) reads its session log into a `Session`.

Each adapter has the same functions: `sessions()` lists every main session log the harness keeps, and `load(path)`
reads one. This module holds what they share: opening a log (compressed or not), measuring its text, and
describing tool calls.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

from ..formatting import shorten
from ..session import CHARS_PER_TOKEN, Item

IMAGE_TOKENS = 1600  # an image of about one megapixel; logs keep images as base64, not as tokens
# Keys of a log value that hold ids and metadata rather than text the model reads.
SKIP_KEYS = {"type", "id", "tool_use_id", "call_id", "signature", "media_type", "uuid", "mimeType"}
# Tool-call arguments that tell best what a call does, most telling first.
TELLING = ("command", "cmd", "file_path", "path", "pattern", "url", "query", "description", "prompt")
LABEL_WIDTH = 70  # the longest label of a tool call, in characters


def open_log(path: Path):
    """A log as text. Codex compresses older rollouts with zstd (.zst): those are read with Python's own zstd
    module (3.14 on), the zstandard package, or the zstd command, whichever is there."""
    if not str(path).endswith(".zst"):
        return open(path, encoding="utf-8", errors="replace")
    try:
        from compression import zstd  # Python 3.14
        return zstd.open(path, "rt", encoding="utf-8", errors="replace")
    except ImportError:
        pass
    try:
        import zstandard
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb"), closefd=True),
                                encoding="utf-8", errors="replace")
    except ImportError:
        pass
    if shutil.which("zstd"):
        return _zstd_command(path)
    raise OSError(f"{path.name}: reading a .zst log needs Python 3.14, the zstandard package or the zstd command")


@contextmanager
def _zstd_command(path: Path):
    """A compressed log's text from the zstd command, as it decompresses: reading only the first line is quick."""
    process = subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, encoding="utf-8", errors="replace")
    try:
        yield process.stdout
    finally:
        process.kill()  # done reading, or stopped early
        process.stdout.close()
        process.wait()


def can_read_zst() -> bool:
    """Whether `open_log` can read a compressed (.zst) log on this computer."""
    try:
        from compression import zstd  # noqa: F401  (Python 3.14)
        return True
    except ImportError:
        pass
    try:
        import zstandard  # noqa: F401
        return True
    except ImportError:
        return shutil.which("zstd") is not None


def read_jsonl(path: Path) -> list[dict]:
    """Every JSON object in a file, one per line; a line still being written (or otherwise broken) is skipped."""
    rows = []
    with open_log(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def read_json(path: Path) -> dict:
    """A JSON file's object, or {} when the file is missing, broken or holds something else."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def chars(x) -> int:
    """The length of the text in a log value: strings, lists and dicts of them. An image counts as IMAGE_TOKENS."""
    if isinstance(x, str):
        return len(x)
    if isinstance(x, list):
        return sum(chars(v) for v in x)
    if isinstance(x, dict):
        if x.get("type") in ("image", "input_image"):
            return int(IMAGE_TOKENS * CHARS_PER_TOKEN)
        return sum(chars(v) for k, v in x.items() if k not in SKIP_KEYS)
    return 0


def canonical(args) -> str:
    """Tool-call arguments as canonical JSON, so equal calls compare equal."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return args
    return json.dumps(args, sort_keys=True, ensure_ascii=False)


def label(args) -> str:
    """A short description of a tool call, from its most telling argument."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return _short(_telling_text(args))
    if not isinstance(args, dict):
        return ""
    for key in TELLING:
        value = args.get(key)
        if isinstance(value, list):
            value = " ".join(map(str, value))
        if value:
            return _short(str(value))
    return ""


def _telling_text(text: str) -> str:
    """The telling part of a tool input that is not JSON: in a script (Codex's exec tool runs one that calls
    other tools), the first string given to a telling argument; in a patch, the first file it changes."""
    quoted = r'"(?:[^"\\]|\\.)*"' + "|" + r"'(?:[^'\\]|\\.)*'"
    found = re.search(rf"\b(?:{'|'.join(TELLING)})\s*:\s*({quoted})", text)
    if found:
        try:
            return json.loads(found.group(1))
        except ValueError:
            return found.group(1)[1:-1]
    found = re.search(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", text, re.M)
    return found.group(1) if found else text


def _short(text: str) -> str:
    """Text on one line, cut to LABEL_WIDTH characters; a path keeps its end, which names the file."""
    return shorten(" ".join(text.split()), LABEL_WIDTH)


class Interned:
    """Items kept by content, so that an unchanged tool definition or system prompt is the same item in every call:
    the split recognizes a re-sent item by identity."""

    def __init__(self) -> None:
        self._items: dict[tuple, Item] = {}

    def get(self, part: str, name: str, text: str | None) -> Item:
        """The item of this text (None: a text the log does not keep), made the first time it is asked for."""
        key = (part, name, hashlib.sha1(text.encode()).hexdigest() if text is not None else None)
        if key not in self._items:
            self._items[key] = Item(part, len(text) if text is not None else None, name)
        return self._items[key]
