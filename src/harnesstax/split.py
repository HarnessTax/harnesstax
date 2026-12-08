"""Split each model call's cost between the parts of its input, and its output (paper, Appendix C).

Each call re-sends most of the previous call's input and appends new items. We give an item a token count
when it is first sent, and it keeps that count while later calls re-send it:

1. Items that the agent's previous calls already sent keep their token counts. If the input is smaller than
   they add up to, the oldest tool outputs shrink first, then other old context, then everything re-sent
   (prefix included) in proportion, so a call's parts always add up to its input.
2. The rest of the call's input tokens go to the new items. An earlier response receives the output tokens the
   model spent generating it. The other new items share the remainder in proportion to their length.
3. Items whose length the log does not record (tool definitions, in some harnesses) receive what the items with
   a known length do not account for. Input that no item can hold (fewer than MIN_CHARS_PER_TOKEN characters
   per token) is reported as "unlogged": the log does not keep everything the harness sent. That estimate needs
   the characters per token of the session's text, which we measure from the items whose token counts step 2
   determined (see `calibrate`).
4. The call's input cost is assigned by position: cache reads first, then cache writes, then fresh input.
   The parts therefore sum to the call's input cost, and the calls sum to the session's cost.

Reasoning counts twice: once as output when the model generates it, and again as input when a later call
re-sends it and the provider counts it. Auxiliary calls (such as compaction requests) are not split: their
whole input counts as the part "compaction".
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from . import prices
from .session import CHARS_PER_TOKEN, CONTEXT, Call, Item, Price, Session

MIN_CHARS_PER_TOKEN = 1.0  # no tokenizer packs more than one token into a character of text
# A measured number of characters per token is kept within this range, and measured only from at least
# CALIBRATION_TOKENS tokens of text; otherwise the split keeps CHARS_PER_TOKEN.
CHARS_PER_TOKEN_RANGE = (1.5, 6.0)
CALIBRATION_TOKENS = 1000
EPSILON = 1e-9  # tokens: what is left below this is rounding error


@dataclass
class ItemStats:
    """What an item weighed and cost over the calls that sent it."""

    tokens: float = 0.0  # tokens when last sent
    first_tokens: float = 0.0  # tokens when first sent: what the item weighed when it entered the context
    sends: int = 0  # number of calls that sent it
    cost: float = 0.0  # its input cost, summed over those calls
    first_call: int = -1
    output_cost: float = 0.0  # for an item of a response: what the model's generating it cost


@dataclass
class CallCost:
    """One call's cost (in dollars, or tokens when nothing has a price), split by part."""

    parts: dict[str, float]  # input cost by part
    tokens: dict[str, float]  # input tokens by part
    output: float  # output cost, including reasoning
    reasoning: float  # the reasoning part of the output cost
    priced: bool  # whether the call has a price

    @property
    def input(self) -> float:
        """The input cost: the parts add up to it."""
        return sum(self.parts.values())

    @property
    def total(self) -> float:
        """The input and output cost."""
        return self.input + self.output


@dataclass
class Split:
    """The cost of each call of a session (in the session's order), and what each item weighed and cost."""

    calls: list[CallCost]
    items: dict[Item, ItemStats]
    unit: str  # "$" when any call has a price, else "tokens"
    chars_per_token: float
    unpriced: set[str] = field(default_factory=set)  # models without a price


def split(session: Session) -> Split:
    """Split every call of the session. Where the log omits sizes, first measure the characters per token."""
    result = _split(session, CHARS_PER_TOKEN)
    if _needs_estimate(session):
        result = _split(session, calibrate(result))
    return result


def _needs_estimate(session: Session) -> bool:
    """Whether the log omits the size of some item: a prefix it does not keep, or reasoning it does not show."""
    for c in session.calls:
        if any(it.chars is None for it in c.prefix) or any(it.chars is None for it in c.new):
            return True
        if not c.usage.reasoning and any(it.part == "reasoning" and not it.chars for it in c.response):
            return True
    return False


def calibrate(result: Split) -> float:
    """Characters per token of the session's tool outputs and messages, whose token counts the usage determined."""
    chars = tokens = 0.0
    for item, s in result.items.items():
        if (item.part in ("tool_output", "user", "instructions") and item.chars and s.first_tokens > 0
                and s.first_call > 0):
            chars += item.chars
            tokens += s.first_tokens
    low, high = CHARS_PER_TOKEN_RANGE
    return min(high, max(low, chars / tokens)) if tokens > CALIBRATION_TOKENS else CHARS_PER_TOKEN


def _split(session: Session, chars_per_token: float) -> Split:
    """Split every call, taking `chars_per_token` as the size of a token where only characters are known."""
    call_prices = [call.price or prices.price(call.model, call.usage.input) for call in session.calls]
    # Dollars when any call has a price (unpriced calls then cost $0, and the report says so); tokens otherwise.
    unit = "$" if any(call_prices) or not session.calls else "tokens"
    unpriced = {c.model for c, p in zip(session.calls, call_prices) if p is None}
    messages: dict[str, list[Item]] = defaultdict(list)  # each agent's current messages
    tokens: dict[str, dict[Item, float]] = defaultdict(dict)  # token count of each item an agent has sent
    planned: dict[Item, float] = {}  # tokens of a response, known when the model generates it
    stats: dict[Item, ItemStats] = {}
    costs = []
    for i, call in enumerate(session.calls):
        agent_messages = messages[call.agent]  # the agent's messages as its previous call sent them
        del agent_messages[call.keep :]
        agent_messages.extend(call.new)
        context = call.prefix + agent_messages  # this call's whole input, in order
        price = call_prices[i]
        input_rates, output_rate = _rates(price, unit)
        reasoning = _plan_output(call, planned, chars_per_token)
        if call.usage.input == 0 and call.usage.output == 0:  # a request the log shows without usage
            costs.append(CallCost({}, {}, 0.0, 0.0, price is not None))
            continue
        for it in call.response:
            stats.setdefault(it, ItemStats()).output_cost = planned[it] * output_rate
        if call.role == "auxiliary":
            positions = [("compaction", None, float(call.usage.input))]
        elif call.usage.input == 0:  # output without input: no input to split, and earlier items keep their counts
            positions = []
        else:
            tok = tokens[call.agent]
            unlogged = _assign(context, call.usage.input, tok, planned, chars_per_token)
            positions = [(it.part, it, tok[it]) for it in context]
            if unlogged > 0:
                positions.append(("unlogged", None, unlogged))
        parts, part_tokens = _cost_by_position(positions, call, input_rates, stats, i)
        out = call.usage.output * output_rate
        share = reasoning / call.usage.output if call.usage.output else 0.0
        costs.append(CallCost(parts, part_tokens, out, out * share, price is not None))
    return Split(costs, stats, unit, chars_per_token, unpriced if unit == "$" else set())


def _rates(price: Price | None, unit: str) -> tuple[tuple[float, float, float, float], float]:
    """Dollars per token of input in billing order (cache read, long cache write, cache write, fresh), and of
    output. Counting tokens, every rate is 1; an unpriced call in a session counted in dollars costs 0."""
    if price is None:
        rate = 1.0 if unit == "tokens" else 0.0
        return (rate,) * 4, rate
    million = 1e6  # prices are per million tokens
    input_rates = (price.cache_read / million, price.cache_write_long / million, price.cache_write / million,
                   price.input / million)
    return input_rates, price.output / million


def _plan_output(call: Call, planned: dict[Item, float], chars_per_token: float) -> float:
    """Divide the call's output tokens among its response items; return the reasoning tokens."""
    total = call.usage.output
    answers = [it for it in call.response if it.part != "reasoning"]
    thoughts = [it for it in call.response if it.part == "reasoning"]
    answer_chars = sum(it.chars or 0 for it in answers)
    thought_chars = sum(it.chars or 0 for it in thoughts)
    reported = call.usage.reasoning
    if reported is not None and (reported > 0 or not thoughts):
        reasoning = min(total, reported)
    elif thoughts and thought_chars:
        reasoning = total * thought_chars / (thought_chars + answer_chars)
    elif thoughts:  # no reasoning text or count (some logs report 0): it is what the visible answer does not explain
        reasoning = max(0.0, total - answer_chars / chars_per_token)
    else:
        reasoning = 0.0
    _divide(answers, total - reasoning, planned)
    _divide(thoughts, reasoning, planned)
    return reasoning


def _divide(items: list[Item], amount: float, into: dict[Item, float]) -> None:
    """Divide `amount` among `items` in proportion to their length (equally if none has a length)."""
    if not items:
        return
    chars = sum(it.chars or 0 for it in items)
    for it in items:
        into[it] = amount * (it.chars or 0) / chars if chars else amount / len(items)


def _assign(context: list[Item], total: int, tok: dict[Item, float], planned: dict[Item, float],
            chars_per_token: float) -> float:
    """Give the call's new items their token counts; return the input tokens that no item accounts for. `tok` holds
    the token count of each item the agent has sent, `planned` those of the responses the model generated."""
    new = [it for it in context if it not in tok]
    available = total - sum(tok[it] for it in context if it in tok)  # what the items sent before leave of the input
    # The new items: the model's earlier responses and reasoning, whose tokens its output gave; then the items whose
    # length the log keeps, and those whose length it does not.
    answers = [it for it in new if it in planned and it.part != "reasoning"]
    thoughts = [it for it in new if it in planned and it.part == "reasoning"]
    known = [it for it in new if it not in planned and it.chars is not None]
    unknown = [it for it in new if it not in planned and it.chars is None]
    need_answers = sum(planned[it] for it in answers)
    need_thoughts = sum(planned[it] for it in thoughts)
    estimate = sum(it.chars for it in known) / chars_per_token  # the tokens the items of known length would take

    if available < 0:
        # The input shrank without a compaction in the log: the harness removed content we cannot see, such
        # as old tool outputs it clears. Take it from the oldest tool outputs, then from other old context.
        expected = need_answers + need_thoughts + estimate
        available += _shrink(context, tok, expected - available)
    if available < 0 and total > 0:  # (an input of 0 costs nothing; keep the items' counts for later calls)
        # Even the prefix holds more than this input: the provider counted the same text as fewer tokens
        # this time. Scale everything re-sent down to the input, so the call's parts add up to it.
        scale = total / (total - available)
        for it in dict.fromkeys(it for it in context if it in tok):  # each item once
            tok[it] *= scale
        available = 0.0

    rest = available
    rest -= _give(answers, need_answers, rest, planned, tok)
    # A provider may drop earlier reasoning from the input; count it only if the input grew enough to hold it.
    rest -= _give(thoughts, need_thoughts, max(0.0, rest - estimate), planned, tok)
    if unknown:
        rest -= _give(known, estimate, rest, None, tok)
        for it in unknown:
            tok[it] = max(0.0, rest) / len(unknown)
        return 0.0
    if known:
        if rest > 0 and sum(it.chars for it in known) / rest < MIN_CHARS_PER_TOKEN:
            # More tokens than the items' text could hold: the input carries content the log does not keep,
            # such as history trimmed from the file. The items get their estimate; the rest stays unlogged.
            rest -= _give(known, estimate, rest, None, tok)
            return max(0.0, rest)
        _give(known, rest, rest, None, tok)
        return 0.0
    return max(0.0, rest)


def _give(items: list[Item], want: float, limit: float, planned: dict[Item, float] | None,
          tok: dict[Item, float]) -> float:
    """Give `items` `want` tokens in all (at most `limit`): by plan if given, else by length. Return the total."""
    amount = max(0.0, min(want, limit))
    if not items:
        return 0.0
    if planned is not None and want > 0:
        for it in items:
            tok[it] = planned[it] * amount / want
    else:
        _divide(items, amount, tok)
    return amount


def _shrink(context: list[Item], tok: dict[Item, float], amount: float) -> float:
    """Remove up to `amount` tokens from old context items; return how many were removed."""
    removed = 0.0
    for parts in (("tool_output",), CONTEXT + ("user", "instructions")):
        for it in context:
            if removed >= amount:
                return removed
            if it in tok and it.part in parts:
                d = min(tok[it], amount - removed)
                tok[it] -= d
                removed += d
    return removed


def _cost_by_position(positions: list[tuple[str, Item | None, float]], call: Call, rates: tuple[float, ...],
                      stats: dict[Item, ItemStats], index: int) -> tuple[dict[str, float], dict[str, float]]:
    """Price each item by where it sits in the input: cache reads first, then writes, then fresh input. Return
    the cost and the tokens of each part. `rates` gives the dollars per token of each of those tiers."""
    u = call.usage
    tiers = [u.cache_read, u.cache_write_long, u.cache_write, u.fresh]  # tokens of each tier, in input order
    parts: dict[str, float] = defaultdict(float)
    part_tokens: dict[str, float] = defaultdict(float)
    tier, left_in_tier = 0, float(tiers[0])
    for part, item, n in positions:
        # The item's n tokens fill what is left of the current tier, then the tiers after it.
        cost, rest = 0.0, n
        while rest > EPSILON and tier < len(tiers):
            take = min(rest, left_in_tier)
            cost += take * rates[tier]
            rest -= take
            left_in_tier -= take
            if left_in_tier <= EPSILON:
                tier += 1
                left_in_tier = float(tiers[tier]) if tier < len(tiers) else 0.0
        cost += min(rest, 1.0) * rates[-1]  # a rounding remainder (under a token): fresh input
        parts[part] += cost
        part_tokens[part] += n
        if item is not None:
            s = stats.setdefault(item, ItemStats())
            if not s.sends:  # the first call that sends it
                s.first_tokens, s.first_call = n, index
            s.tokens = n
            s.sends += 1
            s.cost += cost
    return dict(parts), dict(part_tokens)
