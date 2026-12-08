"""Builders for small, hand-written session logs: the rows of a Claude Code, Codex or Pi log, and a file of them."""

import json


def write(path, rows):
    """Write `rows` as a JSON-lines log at `path` (making its folder), and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def cc_usage(fresh=0, read=0, write5m=0, out=10):
    """A Claude Code response's usage: fresh input, cache reads, 5-minute cache writes, output."""
    return {"input_tokens": fresh, "cache_read_input_tokens": read, "cache_creation_input_tokens": write5m,
            "cache_creation": {"ephemeral_5m_input_tokens": write5m, "ephemeral_1h_input_tokens": 0},
            "output_tokens": out}


def cc_assistant(uid, parent, rid, block, usage, model="claude-opus-4-8"):
    """A Claude Code response entry with one content block, in request `rid`. Its timestamp's seconds are the last
    two characters of `uid`, so that entries named in order are timed in order."""
    return {"type": "assistant", "uuid": uid, "parentUuid": parent, "requestId": rid,
            "timestamp": f"2026-01-01T00:00:{uid[-2:]}Z",
            "message": {"model": model, "content": [block], "usage": usage}}


def cc_user(uid, parent, content, **extra):
    """A Claude Code user entry (timed like cc_assistant); `extra` adds fields such as isCompactSummary."""
    return {"type": "user", "uuid": uid, "parentUuid": parent, "timestamp": f"2026-01-01T00:00:{uid[-2:]}Z",
            "message": {"role": "user", "content": content}, **extra}


def codex_row(kind, payload, t="2026-01-01T00:00:00Z"):
    """A Codex rollout record."""
    return {"timestamp": t, "type": kind, "payload": payload}


def codex_text(role, text):
    """A Codex message item with one text, as the model's output or as its input."""
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def token_count(total, last):
    """The Codex event that closes a call: the session's total usage so far, and the call's own."""
    info = {"total_token_usage": total, "last_token_usage": last}
    return codex_row("event_msg", {"type": "token_count", "info": info})


def pi_message(uid, parent, message, t="2026-01-01T00:00:00Z"):
    """A Pi message entry, a node of the session's tree under `parent`."""
    return {"type": "message", "id": uid, "parentId": parent, "timestamp": t, "message": message}


def pi_usage(fresh, read=0, out=20):
    """A Pi call's usage, with no cost of its own (the price table prices it)."""
    return {"input": fresh, "output": out, "cacheRead": read, "cacheWrite": 0, "cost": {"total": 0}}


def pi_user(uid, parent, text, t="2026-01-01T00:00:00Z"):
    """A Pi entry with the user's message."""
    return pi_message(uid, parent, {"role": "user", "content": [{"type": "text", "text": text}]}, t)


def pi_reply(uid, parent, text, usage, t="2026-01-01T00:00:00Z", model="claude-opus-4-8"):
    """A Pi entry with the model's answer, in text, and the usage of the call that wrote it."""
    return pi_message(uid, parent, {"role": "assistant", "model": model, "usage": usage,
                                    "content": [{"type": "text", "text": text}]}, t)


def codex_usage(inp, cached=0, out=10, reasoning=0):
    """A Codex call's usage: all input tokens (cached ones included), cached input, output and its reasoning part."""
    return {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out,
            "reasoning_output_tokens": reasoning, "total_tokens": inp + out}


class CodexTotal:
    """A rollout's running usage, so that token_count events add up as Codex's do."""

    def __init__(self):
        self.total = {}

    def count(self, last, hidden=None):
        """The token_count event after a call with usage `last`. `hidden` is usage Codex added to the total without an
        event of its own (a call of a turn that was aborted)."""
        for usage in (hidden or {}, last):
            for key, value in usage.items():
                self.total[key] = self.total.get(key, 0) + value
        return token_count(dict(self.total), last)

    def repeat(self, last):
        """A token_count that adds nothing: Codex sends the event again with the total unchanged."""
        return token_count(dict(self.total), last)


def codex_agent_message(author, recipient, text, encrypted=None):
    """A message from one Codex agent to another: a plain header, and the text or an encrypted payload."""
    content = [{"type": "input_text", "text": text}]
    if encrypted is not None:
        content.append({"type": "encrypted_content", "encrypted_content": encrypted})
    return {"type": "agent_message", "author": author, "recipient": recipient, "content": content}
