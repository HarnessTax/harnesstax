"""MCA (minimal-coding-agent): append-only JSONL sessions in $MCA_DATA_DIR or ~/.local/share/mca.

Layout:
  <data_dir>/sessions/<projectKey>/ses_<id>.jsonl   one file per session (subagents live beside their parent)
  <data_dir>/blobs/<sha256>                         system prompts, tool lists, images, large tool outputs (>32 KB)

Every `context` line records content-addressed blobs for both the system prompt and the full tool list, so tool
definitions are exact without an external extension. Subagents are rolled up into their parent session across all
three MCA transcript eras:
  1. Pre-subagent sessions (no subagents).
  2. Subagents v1: linked via successful `subagent` tool results, with sibling `launch.parentSessionId` fallback
     for failed/stopped runs.
  3. Subagents v2: linked via explicit `subagent` start/end lifecycle lines (including failed/killed runs).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import prices
from ..formatting import dollars, listing
from ..session import CHARS_PER_TOKEN, Agent, Call, Item, Price, Session, ToolCall, Usage
from . import IMAGE_TOKENS, Interned, canonical, chars, label, read_jsonl

# Approximate FX rate used only when converting Sarvam INR prices/costs to USD (override in ~/.harnesstax/prices.json).
INR_PER_USD = 85.0

# MCA runtime notices injected into user messages (`src/mode.ts`, `src/subagents/prompt.ts`).
_NOTICE_RE = re.compile(
    r"<(mca-(?:mode(?:-change)?|subagents|worker-paths|subagent-request))\b[^>]*>.*?</\1>",
    re.S,
)
_NOTICE_NAMES = {
    "mca-mode": "mode notice",
    "mca-mode-change": "mode notice",
    "mca-subagents": "subagent policy",
    "mca-worker-paths": "worker scope",
    "mca-subagent-request": "subagent mention",
}

# Providers whose catalog rates differ from generic model names (e.g. OpenCode Go list prices vs Console, Fireworks
# tiers, Tinker serving, Sarvam INR): check MCA_PRICES before bundled prices.json for these.
_PROVIDER_SPECIFIC = {"opencode", "opencode-go", "fireworks", "tinker", "sarvam"}


def _p(inp: float, cache_read: float, out: float, cache_write: float | None = None,
       long_above: int | None = None, long_prices: tuple[float, float, float, float | None] | None = None) -> dict:
    """Compact price-table entry (USD per 1M tokens). Providers with no cache-write premium bill writes at `inp`."""
    cw = inp if cache_write is None else cache_write
    entry: dict = {"input": inp, "cache_read": cache_read, "cache_write": cw, "cache_write_long": cw, "output": out}
    if long_above is not None and long_prices is not None:
        li, lr, lo, lcw = long_prices
        lcw = li if lcw is None else lcw
        entry["long"] = {"above": long_above, "input": li, "cache_read": lr, "cache_write": lcw,
                         "cache_write_long": lcw, "output": lo}
    return entry


# Provider-aware API-equivalent USD list prices (per 1M tokens), matching MCA's provider tables.
# OpenCode Go is subscription-billed (allowance-covered, logged cost = $0); these are its API-equivalent list prices.
MCA_PRICES: dict[str, dict[str, dict]] = {
    "opencode-go": {
        "glm-5.3": _p(1.40, 0.26, 4.40),
        "glm-5.3-flash": _p(0.15, 0.03, 0.50),
        "glm-5.4": _p(1.40, 0.26, 4.40),
        "deepseek-v4.1-flash": _p(0.15, 0.003, 0.60),
        "kimi-k3.1-pro": _p(2.00, 0.20, 10.00),
        "kimi-k3.1-pro-fast": _p(4.00, 0.40, 20.00),
        "kimi-k3": _p(3.00, 0.30, 15.00),
        "minimax-m4": _p(0.80, 0.05, 3.10),
        "minimax-m3.1-flash": _p(0.15, 0.015, 0.60),
        "step-5": _p(1.00, 0.10, 2.70),
        "mimo-v2.6-flash": _p(0.14, 0.0028, 0.28),
        "mimo-v2.6-pro": _p(0.435, 0.003625, 0.87),
        "hy4-flash": _p(0.07, 0.003, 0.281),
        "gpt-6-luna": _p(0.10, 0.01, 0.50, long_above=272_000, long_prices=(0.20, 0.02, 0.75, None)),
        "beam-contributor": _p(0.0, 0.0, 0.0),
    },
    "opencode": {
        "glm-5.3-flash": _p(0.15, 0.03, 0.50),
        "glm-5.3": _p(0.56, 0.104, 1.76),
        "deepseek-v4.1-flash": _p(0.12, 0.0024, 0.48),
        "kimi-k3.1-pro": _p(2.00, 0.20, 10.00),
        "gemini-4-neon": _p(3.00, 0.15, 15.00),
        "gemini-4-carbon": _p(4.00, 0.20, 20.00),
    },
    "fireworks": {
        "deepseek-v4p1-flash-1214": _p(0.15, 0.003, 0.60),
        "deepseek-v4p1-flash-1214:priority": _p(0.1875, 0.00375, 0.75),
        "deepseek-v4p1-flash-1214-ultrafast": _p(0.375, 0.0075, 1.50),
        "deepseek-v4p1-flash-1017": _p(0.15, 0.003, 0.60),
        "glm-5p3": _p(1.40, 0.26, 4.40),
        "kimi-k3p1-pro": _p(2.00, 0.20, 10.00),
        "minimax-m3p1-flash": _p(0.15, 0.015, 0.60),
    },
    "deepseek": {
        "deepseek-flash": _p(0.15, 0.003, 0.60),
        "deepseek-v4.1-flash-1214": _p(0.15, 0.003, 0.60),
        "deepseek-v4-pro": _p(0.66, 0.022, 1.98),
    },
    "minimax": {
        "minimax-m4": _p(0.80, 0.05, 3.10),
        "minimax-m3.1-flash": _p(0.15, 0.015, 0.60),
        "minimax-m3": _p(0.30, 0.06, 1.20, long_above=512_000, long_prices=(0.60, 0.12, 2.40, None)),
        "deepseek-flash": _p(0.15, 0.003, 0.60),
    },
    "stepfun": {
        "step-5": _p(1.00, 0.10, 2.70),
        "step-3.5-flash": _p(0.10, 0.02, 0.30),
        "step-3.5-flash-2603": _p(0.10, 0.02, 0.30),
    },
    "tinker": {
        "inkling-2-small:peft:262144:serving": _p(0.30, 0.03, 1.00),
        "inkling-2-mini:peft:262144:serving": _p(0.15, 0.015, 0.50),
        "glm-5.3:peft:262144:serving": _p(3.78, 0.756, 12.15),
        "glm-5.3-flash:peft:262144:serving": _p(0.60, 0.12, 1.40),
        "deepseek-v4.1-flash-1214:peft:262144:serving": _p(0.35, 0.035, 1.40),
        "deepseek-v4.1-flash-1017:peft:262144:serving": _p(0.35, 0.035, 1.40),
        "qwen4-35b-a3b:peft:262144:serving": _p(0.12, 0.012, 0.96),
        "qwen3.8-27b:peft:262144:serving": _p(0.50, 0.10, 3.50),
    },
    "gemini": {
        "gemini-4-carbon": _p(4.0, 0.20, 20.0),
        "gemini-4-neon": _p(3.0, 0.15, 15.0),
        "gemini-4-hydrogen": _p(1.5, 0.075, 7.5),
        "gemini-helium": _p(1.5, 0.075, 7.5),
        "gemini-3.5-flash-lite": _p(0.3, 0.03, 2.5),
        "gemini-3.1-pro-preview": _p(2.0, 0.20, 12.0, long_above=200_000, long_prices=(4.0, 0.40, 18.0, None)),
        "gemini-3.1-pro-preview-customtools": _p(2.0, 0.20, 12.0, long_above=200_000, long_prices=(4.0, 0.40, 18.0, None)),
        "gemini-3.1-flash-lite": _p(0.25, 0.025, 1.5),
        "gemini-3-flash-preview": _p(0.5, 0.05, 3.0),
    },
    "anthropic": {
        "claude-opus-5-6": _p(4.0, 0.20, 20.0, 5.0),
        "claude-sonnet-5-6": _p(2.0, 0.10, 10.0, 2.5),
    },
    "openai": {
        "gpt-6.3-astra": _p(8.0, 0.40, 40.0, 10.0, long_above=272_000, long_prices=(16.0, 0.80, 60.0, 20.0)),
        "gpt-5.5": _p(5.0, 0.50, 30.0, long_above=272_000, long_prices=(10.0, 1.0, 45.0, None)),
        "gpt-5.4": _p(2.5, 0.25, 15.0, long_above=272_000, long_prices=(5.0, 0.50, 22.5, None)),
        "gpt-5.4-mini": _p(0.75, 0.075, 4.5),
        "gpt-5.4-nano": _p(0.20, 0.02, 1.25),
        "gpt-5.2": _p(1.75, 0.175, 14.0),
        "gpt-5.1": _p(1.25, 0.125, 10.0),
        "gpt-4.1": _p(2.0, 0.50, 8.0),
    },
    # Sarvam bills in INR; converted to approximate USD via INR_PER_USD (override in ~/.harnesstax/prices.json).
    "sarvam": {
        "deepseekv4.1-flash-1214": _p(14.0 / INR_PER_USD, 0.25 / INR_PER_USD, 55.0 / INR_PER_USD),
        "glm5.3-flash": _p(13.5 / INR_PER_USD, 2.5 / INR_PER_USD, 45.0 / INR_PER_USD),
    },
}


def data_dir() -> Path:
    """Where MCA keeps its sessions and blobs: $MCA_DATA_DIR, else $XDG_DATA_HOME/mca, else ~/.local/share/mca."""
    own = (os.environ.get("MCA_DATA_DIR") or "").strip()
    if own:
        return Path(own).expanduser()
    base = (os.environ.get("XDG_DATA_HOME") or "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".local" / "share"
    return root / "mca"


def sessions_dir() -> Path:
    """Folder holding <projectKey>/<sessionId>.jsonl transcripts."""
    return data_dir() / "sessions"


def _header(path: Path) -> dict:
    """First line of an MCA transcript (its `session` header), or {} if unreadable."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            row = json.loads(f.readline())
    except (OSError, ValueError):
        return {}
    return row if isinstance(row, dict) and row.get("type") == "session" else {}


def is_mca_header(row: dict) -> bool:
    """Whether a line-1 JSON dict is an MCA session header (distinct from Pi's `type: "session"`)."""
    if row.get("type") != "session":
        return False
    return "mca" in row or (isinstance(row.get("id"), str) and row["id"].startswith("ses_"))


def is_subagent_header(header: dict) -> bool:
    """Whether a session header marks an inline MCA subagent (matches MCA's `catalog.ts`)."""
    launch = header.get("launch")
    if not isinstance(launch, dict):
        return False
    tags = launch.get("tags")
    return isinstance(tags, dict) and tags.get("host") == "mca" and tags.get("launcher") == "subagent"


def is_subagent(path: Path) -> bool:
    """Whether `path` is an inline MCA subagent transcript (rolled up into its parent, never top-level)."""
    return is_subagent_header(_header(path))


def sessions() -> list[Path]:
    """Every top-level MCA session transcript (excluding `.trash/`, `index.jsonl`, and inline subagents)."""
    root = sessions_dir()
    if not root.is_dir():
        return []
    found = []
    for f in sorted(root.glob("*/*.jsonl")):
        if ".trash" in f.parts or f.name == "index.jsonl":
            continue
        header = _header(f)
        if not is_mca_header(header) or is_subagent_header(header):
            continue
        found.append(f)
    return found


def find(cwd: str) -> Path | None:
    """Most recently modified top-level MCA session whose recorded `cwd` matches `cwd`."""
    abs_cwd = os.path.abspath(cwd)
    real_cwd = os.path.realpath(cwd)
    matches = []
    for f in sessions():
        hcwd = _header(f).get("cwd")
        if not isinstance(hcwd, str) or not hcwd:
            continue
        if os.path.abspath(hcwd) == abs_cwd or os.path.realpath(hcwd) == real_cwd:
            matches.append(f)
    return max(matches, key=lambda p: p.stat().st_mtime, default=None)


def subagent_logs(path: Path) -> list[Path]:
    """Child subagent transcript files belonging to `path` (for cache invalidation in `logs.read_with`)."""
    rows = read_jsonl(path)
    header = next((r for r in rows if r.get("type") == "session"), {})
    return [child_path for _, _, _, child_path in _discover_subagents(path, rows, header) if child_path.is_file()]


@dataclass
class _Slot:
    """One MCA conversation message slot in history, holding 1+ HarnessTax items."""

    items: list[Item]
    tool_call_id: str | None = None  # set on `role: "tool"` messages so Stage-1 mask can replace them in place


@dataclass
class _Notes:
    """Session-level accounting notes accumulated while loading main + subagent transcripts."""

    opencode_go: bool = False
    sarvam_inr: bool = False
    missing_blobs: int = 0
    mask_compactions: int = 0
    calibrated_models: set[str] = field(default_factory=set)
    title_usd: float = 0.0
    title_inr: float = 0.0

    def render(self) -> list[str]:
        out: list[str] = []
        if self.opencode_go:
            out.append("OpenCode Go is subscription-billed (allowance-covered); costs shown are at API-equivalent list prices.")
        if self.sarvam_inr:
            out.append(f"Sarvam bills in INR; costs are converted to USD at {INR_PER_USD:g} INR/USD "
                       "(override in ~/.harnesstax/prices.json).")
        if self.calibrated_models:
            out.append(f"Per-part rates for {listing(sorted(self.calibrated_models), 4)} were estimated from MCA's "
                       "logged per-call USD totals (total spend is exact). Add exact rates in ~/.harnesstax/prices.json.")
        if self.title_usd or self.title_inr:
            extra_usd = self.title_usd + self.title_inr / INR_PER_USD
            if extra_usd > 0:
                out.append(f"Session title requests spent an additional {dollars(extra_usd)} "
                           "(not split by token part).")
        if self.mask_compactions:
            noun = "sweep" if self.mask_compactions == 1 else "sweeps"
            out.append(f"Context masking ran {self.mask_compactions} {noun} (replaced old tool outputs with short placeholders).")
        if self.missing_blobs:
            out.append("Some referenced blobs were missing on disk; their sizes were estimated from billed tokens.")
        return out


def load(path: str | Path) -> Session:
    """Read an MCA session transcript and any inline subagent transcripts it spawned."""
    path = Path(path)
    rows = read_jsonl(path)
    header = next((r for r in rows if r.get("type") == "session"), {})
    session_id = header.get("id") or path.stem
    session = Session("MCA", str(path), str(session_id), [], {"main": Agent("main", "main")}, [])
    session.cwd = header.get("cwd") or ""
    prefixes = Interned()
    notes = _Notes()

    tools_logged = _load_agent(path, rows, header, "main", "main", session, prefixes, notes)

    # Roll up inline subagents across all eras (v2 lifecycle lines, v1 tool results, sibling parentSessionId fallback).
    for child_id, role_name, description, child_path in _discover_subagents(path, rows, header):
        if not child_path.is_file():
            continue
        child_rows = read_jsonl(child_path)
        child_header = next((r for r in child_rows if r.get("type") == "session"), {})
        if not role_name:
            tags = (child_header.get("launch") or {}).get("tags") or {}
            role_name = tags.get("role") or "subagent"
        session.agents[child_id] = Agent(child_id, role_name, "main", description)
        child_tools = _load_agent(child_path, child_rows, child_header, child_id, "subagent", session, prefixes, notes)
        tools_logged = tools_logged or child_tools

    session.tool_defs_logged = tools_logged
    session.notes.extend(notes.render())
    return session


def _discover_subagents(path: Path, rows: list[dict], header: dict) -> list[tuple[str, str, str, Path]]:
    """Find inline subagent child sessions for `path`, deduped by child session ID (preserving first-seen order)."""
    found: dict[str, tuple[str, str, Path]] = {}  # child_id -> (role, description, child_path)
    parent_id = header.get("id") or path.stem
    call_descs: dict[str, str] = {}

    def record(child_id: str, role: str, desc: str) -> None:
        if not child_id or child_id == parent_id:
            return
        if child_id in found:
            old_role, old_desc, cpath = found[child_id]
            found[child_id] = (old_role or role, old_desc or desc, cpath)
        else:
            found[child_id] = (role, desc, path.parent / f"{child_id}.jsonl")

    # Pass 1: Era 3 (`subagent` start lines) and Era 2 (`subagent` tool call results).
    for r in rows:
        kind = r.get("type")
        if kind == "request":
            msg = r.get("message") or {}
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "subagent":
                    call_descs[tc.get("id") or ""] = _extract_subagent_desc(fn.get("arguments"))
        elif kind == "subagent" and r.get("event") == "start":
            sid = r.get("session")
            if isinstance(sid, str):
                record(sid, str(r.get("agent") or ""), str(r.get("description") or ""))
        elif kind == "message":
            msg = r.get("message") or {}
            if msg.get("role") != "tool":
                continue
            raw_content = msg.get("content")
            if isinstance(raw_content, dict) and "blob" in raw_content:
                raw_content = _read_blob(path, raw_content)
            if not isinstance(raw_content, str) or '"session"' not in raw_content:
                continue
            try:
                parsed = json.loads(raw_content)
            except ValueError:
                continue
            if (isinstance(parsed, dict) and parsed.get("ok") is True
                    and isinstance(parsed.get("session"), str) and parsed["session"].startswith("ses_")
                    and isinstance(parsed.get("agent"), str)):
                desc = call_descs.get(msg.get("tool_call_id") or "", "")
                record(parsed["session"], parsed["agent"], desc)

    # Pass 2: Era 2 orphan fallback — sibling subagent files pointing back to `parent_id`.
    if path.parent.is_dir():
        for sibling in sorted(path.parent.glob("ses_*.jsonl")):
            if sibling == path:
                continue
            sh = _header(sibling)
            if not is_subagent_header(sh):
                continue
            launch = sh.get("launch") or {}
            tags = launch.get("tags") or {}
            if launch.get("parentSessionId") == parent_id or tags.get("host_session") == parent_id:
                sid = sh.get("id") or sibling.stem
                record(str(sid), str(tags.get("role") or "subagent"), "")

    return [(cid, role, desc, cpath) for cid, (role, desc, cpath) in found.items()]


def _extract_subagent_desc(arguments) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return ""
    return str(arguments.get("description") or "") if isinstance(arguments, dict) else ""


def _load_agent(path: Path, rows: list[dict], header: dict, agent_id: str, role: str,
                session: Session, prefixes: Interned, notes: _Notes) -> bool:
    """Replay one MCA transcript (`main` or a `subagent`) into `session`. Returns True if tool defs were logged."""
    # Pre-scan late_cost lines so OpenRouter generation lookups apply to both `request` and `compaction.requests`.
    late_costs: dict[str, float] = {}
    for r in rows:
        if r.get("type") == "late_cost" and isinstance(r.get("responseId"), str) and isinstance(r.get("cost"), (int, float)):
            late_costs[r["responseId"]] = float(r["cost"])

    default_provider = str(header.get("provider") or "")
    header_model = header.get("model")
    default_model = str(header_model.get("id") if isinstance(header_model, dict) else (header_model or ""))
    service_tier = ((header.get("params") or {}).get("serviceTier") if isinstance(header.get("params"), dict) else None)

    contexts: dict[str, list[Item]] = {}
    current_context_hash: str | None = None
    tools_logged = False

    committed_slots: list[_Slot] = []
    active_slots: list[_Slot] = []
    in_task = False
    prev_items: list[Item] = []
    open_tools: dict[str, ToolCall] = {}

    def emit_call_items(cur_items: list[Item]) -> tuple[int, list[Item]]:
        nonlocal prev_items
        keep = 0
        limit = min(len(prev_items), len(cur_items))
        while keep < limit and prev_items[keep] is cur_items[keep]:
            keep += 1
        new = cur_items[keep:]
        prev_items = cur_items
        return keep, new

    for r in rows:
        kind = r.get("type")
        ts = str(r.get("t") or "")

        if kind == "context":
            chash = str(r.get("hash") or "")
            prefix_items, tlogged = _context_items(path, r, prefixes, notes)
            contexts[chash] = prefix_items
            current_context_hash = chash
            tools_logged = tools_logged or tlogged

        elif kind == "prompt":
            # Any prior unfinished/unkept task rolls back; start fresh from `committed_slots`.
            active_slots = list(committed_slots)
            in_task = True

        elif kind == "message":
            msg = r.get("message")
            if not isinstance(msg, dict):
                continue
            slot = _message_slot(path, msg, open_tools, notes)
            if slot is None:
                continue
            if in_task:
                active_slots.append(slot)
            else:
                committed_slots.append(slot)

        elif kind == "request":
            usage_raw = r.get("usage")
            partial = bool(r.get("partial"))
            usage = _usage(usage_raw)
            if partial and usage.input == 0 and usage.output == 0:
                continue  # Interrupted stream with no billed tokens: never joined history.

            chash = str(r.get("context") or current_context_hash or "")
            prefix = contexts.get(chash) or [Item("harness_prompt", None)]
            target_slots = active_slots if in_task else committed_slots
            sent = r.get("sent")
            if isinstance(sent, int) and sent >= 0:
                sent_slots = target_slots[: min(sent, len(target_slots))]
            else:
                sent_slots = target_slots

            cur_items = [it for s in sent_slots for it in s.items]
            notice = r.get("notice")
            if isinstance(notice, str) and notice:
                cur_items.append(Item("instructions", len(notice), name="runtime notice"))
            keep, new = emit_call_items(cur_items)

            req_provider = str(r.get("provider") or default_provider)
            req_model = str(r.get("model") or default_model)
            req_cost = r.get("cost")
            if req_cost is None and isinstance(r.get("responseId"), str):
                req_cost = late_costs.get(r["responseId"])
            refusal = r.get("refusal") if isinstance(r.get("refusal"), dict) else None
            unbilled = bool(refusal and refusal.get("unbilled"))
            call_price = _resolve_price(
                req_provider, req_model, usage, req_cost, str(r.get("currency") or "USD"),
                service_tier=service_tier, unbilled=unbilled, notes=notes,
            )

            call_time = ((r.get("timing") or {}).get("sentAt") if isinstance(r.get("timing"), dict) else None) or ts
            call = Call(agent_id, req_model, usage, prefix, keep, new, role=role, time=str(call_time), price=call_price)
            msg = r.get("message") if isinstance(r.get("message"), dict) else {}
            joined = r.get("joined") is not False and not partial
            resp_items = _response_items(msg, usage, agent_id, open_tools, session if joined else None)
            call.response = resp_items
            session.calls.append(call)

            if joined:
                target_slots.append(_Slot(resp_items))

        elif kind == "compaction":
            # Summary requests still cost money even when compaction fails with `error`.
            for creq in r.get("requests") or []:
                if not isinstance(creq, dict) or not creq.get("usage"):
                    continue
                cu = _usage(creq.get("usage"))
                cprov = str(creq.get("provider") or default_provider)
                cmod = str(creq.get("model") or default_model)
                ccost = creq.get("cost")
                if ccost is None and isinstance(creq.get("responseId"), str):
                    ccost = late_costs.get(creq["responseId"])
                cprice = _resolve_price(
                    cprov, cmod, cu, ccost, str(creq.get("currency") or "USD"),
                    service_tier=service_tier, unbilled=False, notes=notes,
                )
                ctime = ((creq.get("timing") or {}).get("sentAt") if isinstance(creq.get("timing"), dict) else None) or ts
                session.calls.append(Call(agent_id, cmod, cu, [], len(prev_items), [],
                                          role="auxiliary", time=str(ctime), price=cprice))

            if r.get("error") is not None:
                continue

            stage = r.get("stage")
            if stage == "mask":
                placeholders = r.get("placeholders") or {}
                if isinstance(placeholders, dict) and placeholders:
                    notes.mask_compactions += 1
                    target = active_slots if in_task else committed_slots
                    for idx, slot in enumerate(target):
                        if slot.tool_call_id and slot.tool_call_id in placeholders:
                            old = slot.items[0] if slot.items else None
                            replacement = str(placeholders[slot.tool_call_id])
                            target[idx] = _Slot(
                                [Item("tool_output", len(replacement),
                                      name=old.name if old else "", label=old.label if old else "")],
                                tool_call_id=slot.tool_call_id,
                            )
            elif stage == "summary":
                session.compactions += 1
                summary_len = _stored_message_len(path, r.get("message"), notes)
                checkpoint = _Slot([Item("summary", summary_len)])
                if in_task:
                    kept = r.get("kept")
                    k = min(kept, len(active_slots)) if isinstance(kept, int) and kept > 0 else 0
                    active_slots = [checkpoint] + (active_slots[-k:] if k else [])
                else:
                    replaced = r.get("replaced")
                    if isinstance(replaced, int) and replaced >= 0:
                        rep = min(replaced, len(committed_slots))
                        committed_slots = [checkpoint] + committed_slots[rep:]
                    else:
                        kept = r.get("kept")
                        k = min(kept, len(committed_slots)) if isinstance(kept, int) and kept > 0 else 0
                        committed_slots = [checkpoint] + (committed_slots[-k:] if k else [])

        elif kind == "task_end":
            if in_task:
                if r.get("status") == "done" or r.get("kept") is True:
                    committed_slots = active_slots
                active_slots = []
                in_task = False

        elif kind in ("title", "title_cost"):
            tcost = r.get("cost")
            if isinstance(tcost, (int, float)) and tcost > 0:
                if str(r.get("currency") or "USD").upper() == "INR":
                    notes.title_inr += float(tcost)
                else:
                    notes.title_usd += float(tcost)

    return tools_logged


def _context_items(path: Path, row: dict, prefixes: Interned, notes: _Notes) -> tuple[list[Item], bool]:
    """Turn a `context` line's system & tools blobs into interned prefix `Item`s."""
    items: list[Item] = []
    tools_logged = False

    tools_ref = row.get("tools")
    if isinstance(tools_ref, dict) and "blob" in tools_ref:
        raw_tools = _read_blob(path, tools_ref)
        if raw_tools is None:
            notes.missing_blobs += 1
            items.append(Item("tool_defs", None))
        else:
            try:
                parsed = json.loads(raw_tools)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                tools_logged = True
                for tool in parsed:
                    if not isinstance(tool, dict):
                        continue
                    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                    tname = str(fn.get("name") or "")
                    items.append(prefixes.get("tool_defs", tname, json.dumps(tool, ensure_ascii=False)))
            else:
                items.append(prefixes.get("tool_defs", "", raw_tools))

    sys_ref = row.get("system")
    if isinstance(sys_ref, dict) and "blob" in sys_ref:
        sys_text = _read_blob(path, sys_ref)
        if sys_text is None:
            notes.missing_blobs += 1
            items.append(Item("system", None))
        else:
            items.append(prefixes.get("system", "", sys_text))

    return items, tools_logged


def _message_slot(path: Path, msg: dict, open_tools: dict[str, ToolCall], notes: _Notes) -> _Slot | None:
    """Convert an MCA `message` line (`user` or `tool`) into a `_Slot`."""
    role = msg.get("role")
    if role == "tool":
        tid = str(msg.get("tool_call_id") or "")
        content = msg.get("content")
        if isinstance(content, dict) and "blob" in content:
            text = _read_blob(path, content)
            if text is None:
                notes.missing_blobs += 1
            length = len(text) if text is not None else content.get("bytes")
        elif isinstance(content, str):
            length = len(content)
        else:
            length = chars(content)
        tc = open_tools.get(tid)
        item = Item("tool_output", length if isinstance(length, int) else None,
                    name=tc.name if tc else "", label=tc.label if tc else "")
        if tc is not None and tc.output is None:
            tc.output = item
        return _Slot([item], tool_call_id=tid or None)

    if role == "user":
        content = msg.get("content")
        items = _user_items(content)
        return _Slot(items) if items else None

    return None


def _user_items(content) -> list[Item]:
    """Split a user message into `user` items and MCA runtime `<mca-*>` `instructions` items."""
    if isinstance(content, str):
        return _split_user_text(content)
    if isinstance(content, list):
        items: list[Item] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                items.extend(_split_user_text(part["text"]))
            elif ptype in ("image_url", "image", "input_image"):
                items.append(Item("user", int(IMAGE_TOKENS * CHARS_PER_TOKEN)))
        return items
    return [Item("user", chars(content))] if content else []


def _split_user_text(text: str) -> list[Item]:
    """Separate MCA runtime notice tags (`<mca-mode>`, `<mca-subagents>`, ...) from user text."""
    items: list[Item] = []
    pos = 0
    for m in _NOTICE_RE.finditer(text):
        before = text[pos : m.start()].strip()
        if before:
            items.append(Item("user", len(before)))
        tag = m.group(1)
        items.append(Item("instructions", len(m.group(0)), name=_NOTICE_NAMES.get(tag, "runtime notice")))
        pos = m.end()
    after = text[pos:].strip()
    if after:
        items.append(Item("user", len(after)))
    if not items and text:
        items.append(Item("user", len(text)))
    return items


def _response_items(msg: dict, usage: Usage, agent_id: str,
                    open_tools: dict[str, ToolCall], session: Session | None) -> list[Item]:
    """Turn an assistant reply into HarnessTax `Item`s and register its `ToolCall`s."""
    items: list[Item] = []
    reasoning = msg.get("reasoning")
    details = msg.get("reasoning_details")
    if isinstance(reasoning, str) and reasoning:
        items.append(Item("reasoning", len(reasoning)))
    elif details:
        items.append(Item("reasoning", chars(details)))
    elif usage.reasoning:
        items.append(Item("reasoning", 0))

    content = msg.get("content")
    if isinstance(content, str) and content:
        items.append(Item("response", len(content)))

    for tc_raw in msg.get("tool_calls") or []:
        if not isinstance(tc_raw, dict):
            continue
        fn = tc_raw.get("function") if isinstance(tc_raw.get("function"), dict) else {}
        tname = str(fn.get("name") or "")
        targs = fn.get("arguments")
        args_str = targs if isinstance(targs, str) else json.dumps(targs or {}, ensure_ascii=False)
        it = Item("response", len(tname) + len(args_str), name=tname)
        items.append(it)
        if session is not None:
            tc = ToolCall(agent_id, tname, canonical(args_str), label(args_str), request=it)
            session.tool_calls.append(tc)
            cid = str(tc_raw.get("id") or "")
            if cid:
                open_tools[cid] = tc  # overwrite on reused call IDs (e.g. `call_0` in a later turn)
    return items


def _stored_message_len(path: Path, msg, notes: _Notes) -> int | None:
    if not isinstance(msg, dict):
        return 0
    content = msg.get("content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, dict) and "blob" in content:
        text = _read_blob(path, content)
        if text is None:
            notes.missing_blobs += 1
            return content.get("bytes")
        return len(text)
    return chars(content)


def _read_blob(session_path: Path, ref: dict) -> str | None:
    """Resolve a `BlobRef` from the archive's own `blobs/` folder first, else `$MCA_DATA_DIR/blobs/`."""
    sha = ref.get("blob")
    if not isinstance(sha, str) or not sha:
        return None
    # <root>/sessions/<projectKey>/<id>.jsonl -> <root>/blobs/<sha>
    candidates = [session_path.parent.parent.parent / "blobs" / sha, data_dir() / "blobs" / sha]
    for cand in candidates:
        if cand.is_file():
            try:
                return cand.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return None


def _usage(u: dict | None) -> Usage:
    """Convert MCA `Usage` (where cachedTokens & cacheWriteTokens are subsets of promptTokens) to HarnessTax `Usage`."""
    if not isinstance(u, dict):
        return Usage()
    prompt = int(u.get("promptTokens") or 0)
    cached = min(int(u.get("cachedTokens") or 0), prompt)
    write = min(int(u.get("cacheWriteTokens") or 0), max(0, prompt - cached))
    fresh = max(0, prompt - cached - write)
    output = int(u.get("completionTokens") or 0)
    raw_reasoning = u.get("reasoningTokens")
    reasoning = int(raw_reasoning) if isinstance(raw_reasoning, (int, float)) else None
    return Usage(fresh=fresh, cache_read=cached, cache_write=write, cache_write_long=0,
                 output=output, reasoning=reasoning)


def _lookup_mca_table(provider: str, model: str, prompt_tokens: int, service_tier: str | None) -> Price | None:
    """Look up `(provider, model)` in `MCA_PRICES`, applying service tiers and long-context pricing."""
    table = MCA_PRICES.get(provider)
    if not table:
        return None
    bare = model.lower().strip().rsplit("/", 1)[-1]
    norm = prices.normalize(model)
    keys = []
    if service_tier:
        keys += [f"{bare}:{service_tier.lower()}", f"{norm}:{service_tier.lower()}"]
    keys += [model.lower().strip(), bare, norm]
    entry = next((table[k] for k in keys if k in table), None)
    if entry is None:
        return None
    long_tier = entry.get("long")
    if long_tier and prompt_tokens > long_tier["above"]:
        entry = long_tier
    return Price(entry["input"], entry["cache_read"], entry["cache_write"], entry["cache_write_long"], entry["output"])


def _resolve_price(provider: str, model: str, usage: Usage, logged_cost, currency: str,
                   service_tier: str | None, unbilled: bool, notes: _Notes) -> Price | None:
    """4-tier price resolution:
    1. User override in ~/.harnesstax/prices.json (always wins).
    2. Provider-specific MCA table (opencode-go API-equivalent list prices, opencode, fireworks, tinker, sarvam)
       or HarnessTax's bundled prices.json (for Claude, GPT, Kimi K3).
    3. Remaining MCA provider tables (deepseek, minimax, stepfun, gemini, anthropic, openai).
    4. Exact logged-cost calibration fallback for OpenRouter / historical / unlisted models.
    """
    if unbilled:
        return Price(0.0, 0.0, 0.0, 0.0, 0.0)

    prov = provider.lower().strip()
    if prov == "opencode-go":
        notes.opencode_go = True
    if prov == "sarvam" or currency.upper() == "INR":
        notes.sarvam_inr = True

    # Tier 1: explicit user override in ~/.harnesstax/prices.json
    override = (prices.user_price(f"{prov}/{model}", usage.input) if prov else None) or prices.user_price(model, usage.input)
    if override is not None:
        return override

    # Tier 2a: provider-specific catalog rates (e.g. OpenCode Go list prices, Fireworks tiers, Sarvam INR->USD)
    if prov in _PROVIDER_SPECIFIC:
        found = _lookup_mca_table(prov, model, usage.input, service_tier)
        if found is not None:
            return found

    # Tier 2b: HarnessTax's bundled prices.json (exact match with paper prices for Claude/GPT/Kimi K3)
    if prices.price(model, usage.input) is not None:
        return None  # let split.py resolve from prices.json

    # Tier 3: remaining MCA provider tables (deepseek, minimax, stepfun, gemini, newer anthropic/openai)
    found = _lookup_mca_table(prov, model, usage.input, service_tier)
    if found is not None:
        return found

    # Tier 4: logged-cost calibration fallback (OpenRouter & retired/historical models not in any table)
    if isinstance(logged_cost, (int, float)) and logged_cost > 0:
        cost_usd = float(logged_cost) / INR_PER_USD if currency.upper() == "INR" else float(logged_cost)
        weighted = usage.fresh * 1.0 + usage.cache_read * 0.10 + usage.cache_write * 1.0 + usage.output * 4.0
        if weighted > 0:
            base = 1e6 * cost_usd / weighted
            if model:
                notes.calibrated_models.add(model)
            return Price(base, base * 0.10, base, base, base * 4.0)

    return None
