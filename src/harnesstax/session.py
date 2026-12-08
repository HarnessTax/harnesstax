"""What a coding agent's session log tells us about each model call.

Adapters (one per harness) turn a session log into a `Session`: a list of model calls, each with its token
usage and the items its input carried. The cost split (split.py) and the report (analysis.py) work only
on this representation, so they are the same for every harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The parts of a call's input, as in the paper (Appendix C). The prefix is what the harness sends before the
# model acts; the accumulated context grows as the session proceeds.
PREFIX = ("tool_defs", "system", "harness_prompt", "instructions")
CONTEXT = ("tool_output", "agent_message", "response", "reasoning", "summary")
PARTS = PREFIX + ("user",) + CONTEXT + ("compaction", "unlogged")

# Characters per token, used where a token count cannot be derived from the logged usage. The split replaces it
# with the session's own measured value when the log omits sizes (split.calibrate); Claude Opus 5.5 sessions
# measure 2.2-2.9, and older tokenizers produce about 30% fewer tokens for the same text.
CHARS_PER_TOKEN = 3.0

LABELS = {
    "tool_defs": "Tool definitions",
    "system": "System prompt",
    "harness_prompt": "System prompt and tools, not split",  # the prefix of calls whose log does not split it
    "instructions": "Instructions",
    "user": "User prompts",  # what you typed
    "tool_output": "Tool outputs",
    "agent_message": "Messages between agents",
    "response": "Earlier responses",
    "reasoning": "Earlier reasoning",
    "summary": "Compaction summaries",
    "compaction": "Compaction requests",
    "unlogged": "Input not in the log",
}
# The groups of parts (see `group`), in the order the dashboard stacks them: the report's order, which is also the
# order of a request (what every call re-sends, the user prompts, what piled up, the rest of the input, then the
# output).
GROUP_LABELS = {"prefix": "Prefix", "user": "User prompts", "context": "Accumulated context", "other": "Other",
                "output": "Output"}


def group(part: str) -> str:
    """The group a part belongs to: prefix, user, context, output or other."""
    if part in PREFIX:
        return "prefix"
    if part in CONTEXT:
        return "context"
    return part if part in ("user", "output") else "other"


@dataclass(eq=False)
class Item:
    """One piece of a call's input: a tool definition, the system prompt, a tool output, an earlier response.

    Items are compared by identity: a later call that re-sends an item holds the same object.
    `chars` is the item's length in characters, or None when the log does not record its content.
    """

    part: str
    chars: int | None
    name: str = ""  # tool name (tool_defs, tool_output, response), or the source of an instruction
    label: str = ""  # a short description, such as the command that produced a tool output


@dataclass
class Usage:
    """Tokens of one model call, as the provider bills them."""

    fresh: int = 0  # input tokens neither read from nor written to the cache
    cache_read: int = 0
    cache_write: int = 0  # cache writes with the default lifetime (5 minutes at Anthropic)
    cache_write_long: int = 0  # cache writes with the long lifetime (1 hour at Anthropic)
    output: int = 0  # all generated tokens, including reasoning
    reasoning: int | None = None  # the reasoning part of `output`, when the log reports it

    @property
    def input(self) -> int:
        """All input tokens, whether read from the cache, written to it, or neither."""
        return self.fresh + self.cache_read + self.cache_write + self.cache_write_long


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens."""

    input: float
    cache_read: float
    cache_write: float
    cache_write_long: float
    output: float


@dataclass(eq=False)
class Call:
    """One request to the model.

    Its input is `prefix` (tool definitions and system prompt) followed by the agent's messages. The messages
    are given as a change from the agent's previous call: keep its first `keep` messages, then append `new`.
    `response` holds what the call generated, as items that later calls re-send.
    """

    agent: str  # "main", or the id of a subagent
    model: str
    usage: Usage
    prefix: list[Item]
    keep: int
    new: list[Item]
    response: list[Item] = field(default_factory=list)
    role: str = "main"  # main, subagent or auxiliary (compaction and other harness requests)
    time: str = ""
    price: Price | None = None  # set by an adapter whose log records the price; otherwise looked up by model


@dataclass
class ToolCall:
    """A tool call the model made: the item of its response that holds the call, and the item that carried the
    output back."""

    agent: str
    name: str
    args: str  # canonical JSON of the arguments
    label: str = ""  # a short description, such as the command it ran
    request: Item | None = None
    output: Item | None = None


@dataclass
class Agent:
    """The main agent, or a subagent it (or another subagent) started."""

    id: str
    type: str  # "main", or the subagent's type, such as "Explore"
    parent: str | None = None
    description: str = ""


@dataclass
class Session:
    """A session as an adapter reads it: every agent's model calls in the order they were made."""

    harness: str  # "Claude Code", "Codex" or "Pi"
    path: str
    id: str
    calls: list[Call]
    agents: dict[str, Agent]
    tool_calls: list[ToolCall]
    compactions: int = 0
    cwd: str = ""  # the folder the session ran in
    tool_defs_logged: bool = False  # True when the log records each tool definition
    notes: list[str] = field(default_factory=list)  # what the log does not record


class Context:
    """The messages a harness sends, tracked as the session proceeds.

    Adapters append items as they appear in the log and cut the list back on compaction or rewind. At each
    model call, `take()` returns the change since the previous call: how many items it keeps, and the new ones.
    """

    def __init__(self) -> None:
        self.items: list[Item] = []
        self._low = 0  # the shortest length since the last call

    def append(self, item: Item) -> None:
        """Add an item at the end of the conversation."""
        self.items.append(item)

    def cut(self, n: int) -> None:
        """Keep only the first `n` items: after a compaction, or a move to another branch of the conversation."""
        del self.items[n:]
        self._low = min(self._low, n)

    def take(self) -> tuple[int, list[Item]]:
        """The change since the last call: how many items the next call keeps, and the items it adds."""
        keep, new = self._low, self.items[self._low :]
        self._low = len(self.items)
        return keep, new
