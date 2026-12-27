"""Model prices, looked up by model id."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from functools import cache
from pathlib import Path

from .session import Price

FIELDS = ("input", "cache_read", "cache_write", "cache_write_long", "output")  # in the order of `Price`


def home() -> Path:
    """Where harnesstax keeps its files (prices, saved reports)."""
    return Path(os.environ.get("HARNESSTAX_HOME", Path.home() / ".harnesstax"))


def private_home() -> Path:
    """The folder `home`, made if need be, which only you may open: the files HarnessTax keeps there name your
    commands, folders and costs. Every writer of a file there calls this first, so that a folder an older version or
    a loose umask left open to others is closed again."""
    folder = home()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    mine = not hasattr(os, "getuid") or info.st_uid == os.getuid()
    if stat.S_ISDIR(info.st_mode) and mine and info.st_mode & 0o077:  # not a link to a folder, nor another's folder
        folder.chmod(0o700)
    return folder


@cache
def table() -> dict[str, dict]:
    """The bundled price table, updated by ~/.harnesstax/prices.json if it exists. An entry there may give only
    some of a model's prices: the others come from the bundled entry. What cannot be used is left out, with a
    warning."""
    models = json.loads((Path(__file__).parent / "prices.json").read_text())["models"]
    user = home() / "prices.json"
    if not user.exists():
        return models
    try:
        data = json.loads(user.read_text())
        extra = data.get("models") if isinstance(data, dict) else None
        if not isinstance(extra, dict):  # missing, as in a file that lists its models at the top: as wrong as broken
            raise ValueError('it needs "models", which maps each model id to its prices')
    except (OSError, ValueError) as error:
        print(f"harnesstax: {user} is left out: {error}", file=sys.stderr)
        return models
    for model, entry in extra.items():
        merged = {**models.get(model, {}), **entry} if isinstance(entry, dict) else {}
        if all(isinstance(merged.get(f), (int, float)) for f in FIELDS):
            models[model] = merged
        else:
            print(f"harnesstax: the price of {model} in {user} is left out: it needs {', '.join(FIELDS)}",
                  file=sys.stderr)
    return models


def normalize(model: str) -> str:
    """Reduce a provider's model id to the bare id: 'us.anthropic.claude-opus-4-8-v1:0' -> 'claude-opus-4-8'."""
    m = model.lower().strip()
    m = re.sub(r"\[.*\]$", "", m)  # claude-sonnet-4-6[1m]
    m = m.rsplit("/", 1)[-1]  # anthropic/claude-...
    m = re.sub(r"^.*?(?=claude-)", "", m)  # us.anthropic.claude-...
    while True:  # -v1:0, @20250514, -20251001, -2026-08-15, in any combination
        shorter = re.sub(r"(-v\d+(:\d+)?|@\d+|-\d{8}|-\d{4}-\d{2}-\d{2})$", "", m)
        if shorter == m:
            return m
        m = shorter


def price(model: str, prompt_tokens: int = 0) -> Price | None:
    """The price of a call to `model` with `prompt_tokens` of input, or None if the model is not in the table."""
    entry = table().get(model) or table().get(normalize(model))
    return _to_price(entry, prompt_tokens)


def user_price(model: str, prompt_tokens: int = 0) -> Price | None:
    """The price of `model` from the user's own ~/.harnesstax/prices.json only, or None when not overridden there."""
    user = home() / "prices.json"
    if not user.exists():
        return None
    try:
        mtime = user.stat().st_mtime_ns
    except OSError:
        return None
    overrides = _user_table(str(user), mtime)
    entry = overrides.get(model) or overrides.get(normalize(model))
    return _to_price(entry, prompt_tokens)


@cache
def _user_table(path: str, _mtime_ns: int) -> dict[str, dict]:
    """Parsed model overrides from `path`, merged with bundled defaults for partial entries."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    extra = data.get("models") if isinstance(data, dict) else None
    if not isinstance(extra, dict):
        return {}
    bundled = json.loads((Path(__file__).parent / "prices.json").read_text())["models"]
    out: dict[str, dict] = {}
    for model, entry in extra.items():
        if not isinstance(entry, dict):
            continue
        merged = {**bundled.get(model, {}), **entry}
        if all(isinstance(merged.get(f), (int, float)) for f in FIELDS):
            out[model] = merged
    return out


def _to_price(entry: dict | None, prompt_tokens: int) -> Price | None:
    """Turn a price-table dict into a `Price`, applying any long-context tier."""
    if entry is None:
        return None
    long = entry.get("long")  # the prices of a request whose input is above long["above"] tokens
    if long and prompt_tokens > long["above"]:
        entry = long
    return Price(*(float(entry[f]) for f in FIELDS))
