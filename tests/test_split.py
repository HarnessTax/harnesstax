"""The cost split on small sessions whose answer we can work out by hand."""

import pytest

from harnesstax.analysis import analyze
from harnesstax.formatting import WIDTH
from harnesstax.report import render
from harnesstax.session import Agent, Call, Item, Price, Session, ToolCall, Usage
from harnesstax.split import split

# Easy numbers: $1 per million fresh input tokens, $0.10 cache read, $1.25 / $2 cache writes, $10 output.
PRICE = Price(input=1.0, cache_read=0.1, cache_write=1.25, cache_write_long=2.0, output=10.0)


def session(calls):
    for c in calls:
        c.price = PRICE
    return Session("Test", "test", "s", calls, {"main": Agent("main", "main")}, [])


def cost(u: Usage) -> float:
    return (u.fresh * PRICE.input + u.cache_read * PRICE.cache_read + u.cache_write * PRICE.cache_write
            + u.cache_write_long * PRICE.cache_write_long + u.output * PRICE.output) / 1e6


def test_parts_add_up_to_each_call_cost():
    tools, system = Item("tool_defs", 3000, "Bash"), Item("system", 1000)
    prefix = [tools, system]
    answer = Item("response", 100, "Bash")
    output = Item("tool_output", 2000, "Bash")
    calls = [
        Call("main", "m", Usage(cache_write=1300, output=50), prefix, 0, [Item("user", 600)], [answer]),
        Call("main", "m", Usage(cache_read=1300, cache_write=650, output=20), prefix, 1, [answer, output]),
    ]
    result = split(session(calls))
    for call, c in zip(calls, result.calls):
        assert c.total == pytest.approx(cost(call.usage))


def test_first_call_is_split_by_length_and_responses_keep_their_output_tokens():
    tools, system, user = Item("tool_defs", 3000, "Bash"), Item("system", 1000), Item("user", 1000)
    answer, output = Item("response", 100, "Bash"), Item("tool_output", 2000, "Bash")
    calls = [
        Call("main", "m", Usage(fresh=1000, output=50), [tools, system], 0, [user], [answer]),
        Call("main", "m", Usage(fresh=1250, output=10), [tools, system], 1, [answer, output]),
    ]
    result = split(session(calls))
    assert result.calls[0].tokens == pytest.approx({"tool_defs": 600, "system": 200, "user": 200})
    # The second call grew by 250 tokens: the earlier answer keeps its 50 output tokens, the tool output gets 200.
    assert result.calls[1].tokens["response"] == pytest.approx(50)
    assert result.calls[1].tokens["tool_output"] == pytest.approx(200)
    assert result.items[tools].sends == 2


def test_cost_follows_position_cache_reads_first():
    tools, user = Item("tool_defs", 900, "Read"), Item("user", 100)
    calls = [Call("main", "m", Usage(cache_read=900, fresh=100), [tools], 0, [user])]
    c = split(session(calls)).calls[0]
    assert c.parts["tool_defs"] == pytest.approx(900 * PRICE.cache_read / 1e6)
    assert c.parts["user"] == pytest.approx(100 * PRICE.input / 1e6)


def test_a_prefix_the_log_omits_gets_what_the_known_items_leave():
    hidden = Item("harness_prompt", None)
    calls = [Call("main", "m", Usage(fresh=1000), [hidden], 0, [Item("user", 300)])]
    result = split(session(calls))
    assert result.calls[0].tokens["user"] == pytest.approx(300 / result.chars_per_token)
    assert result.calls[0].tokens["harness_prompt"] == pytest.approx(1000 - 300 / result.chars_per_token)


def test_input_that_no_logged_text_can_hold_is_unlogged():
    calls = [Call("main", "m", Usage(fresh=10_000), [Item("system", 1000)], 0, [Item("user", 500)])]
    tokens = split(session(calls)).calls[0].tokens
    assert tokens["unlogged"] > 9000
    assert sum(tokens.values()) == pytest.approx(10_000)


def test_shrinking_input_takes_tokens_from_the_oldest_tool_outputs():
    system = Item("system", 400)
    first, second = Item("tool_output", 4000, "Bash"), Item("tool_output", 400, "Bash")
    calls = [
        Call("main", "m", Usage(fresh=100), [system], 0, []),
        Call("main", "m", Usage(fresh=1100), [system], 0, [first]),
        Call("main", "m", Usage(fresh=300), [system], 1, [second]),  # the harness cleared most of `first`
    ]
    result = split(session(calls))
    assert sum(result.calls[2].tokens.values()) == pytest.approx(300)
    assert result.items[first].tokens < 1000


def test_reasoning_reported_as_zero_is_estimated_from_the_visible_answer():
    thought, answer = Item("reasoning", 0), Item("response", 300, "text")
    calls = [
        Call("main", "m", Usage(fresh=100, output=1100, reasoning=0), [Item("system", 300)], 0, [], [thought, answer]),
        Call("main", "m", Usage(fresh=1200), [Item("system", 300)], 0, [thought, answer]),
    ]
    result = split(session(calls))
    assert result.calls[1].tokens["reasoning"] > result.calls[1].tokens["response"]


def test_compaction_requests_count_as_one_part():
    calls = [Call("main", "m", Usage(fresh=500, output=100), [], 0, [Item("user", 1000)], role="auxiliary")]
    c = split(session(calls)).calls[0]
    assert c.parts == pytest.approx({"compaction": 500 * PRICE.input / 1e6})


def test_unpriced_models_are_counted_in_tokens():
    calls = [Call("main", "no-such-model", Usage(fresh=1000, output=10), [Item("system", 100)], 0, [])]
    result = split(Session("Test", "t", "s", calls, {"main": Agent("main", "main")}, []))
    assert result.unit == "tokens"
    assert result.calls[0].total == pytest.approx(1010)


def test_an_input_smaller_than_its_resent_prefix_still_adds_up():
    """The provider can count the same prefix as fewer tokens on a later call: the parts still sum to the input."""
    tools, system, user = Item("tool_defs", 3000, "Bash"), Item("system", 1000), Item("user", 400)
    answer = Item("response", 20, "text")
    calls = [
        Call("main", "m", Usage(fresh=2185, output=5), [tools, system], 0, [user], [answer]),
        Call("main", "m", Usage(cache_read=1900, fresh=203, output=5), [tools, system], 1, [answer, Item("user", 40)]),
    ]
    result = split(session(calls))
    for call, c in zip(calls, result.calls):
        assert sum(c.tokens.values()) == pytest.approx(call.usage.input)
        assert c.total == pytest.approx(cost(call.usage))


def test_breakdowns_use_the_tokens_an_item_had_when_it_was_first_sent():
    """Old tool outputs that later calls shrink keep, in the report, the size they had when they entered."""
    tools, user = Item("tool_defs", 900, "Read"), Item("user", 100)
    answer, output = Item("response", 30, "Read"), Item("tool_output", 3000, "Read")
    calls = [
        Call("main", "m", Usage(fresh=1000, output=10), [tools], 0, [user], [answer]),
        Call("main", "m", Usage(cache_read=1000, fresh=1010, output=10), [tools], 1, [answer, output]),
        Call("main", "m", Usage(cache_read=1100, output=10), [tools], 3, [Item("user", 30)]),  # the output was cleared
    ]
    stats = split(session(calls)).items[output]
    assert stats.first_tokens == pytest.approx(1000)
    assert stats.tokens < stats.first_tokens


def test_the_note_on_unpriced_calls_names_no_empty_model():
    user = Item("user", 400)
    calls = [Call("main", "", Usage(fresh=100, output=5), [], 0, [user]),
             Call("main", "m", Usage(cache_read=100, fresh=10, output=5), [], 1, [Item("user", 40)])]
    s = session(calls)
    calls[0].price = None  # no model, no price
    notes = analyze(s, split(s))["notes"]
    assert any(n.startswith("No price for some calls (no model named);") for n in notes)


def test_a_tool_costs_its_definition_its_calls_and_its_outputs():
    defs = [Item("tool_defs", 3000, "Bash"), Item("tool_defs", 9000, "NotebookEdit")]
    request, output = Item("response", 300, "Bash", "ls"), Item("tool_output", 600, "Bash", "ls")
    calls = [  # 4,000 tokens of definitions (by length: Bash 1,000, NotebookEdit 3,000), a message of 100 tokens
        Call("main", "m", Usage(fresh=4100, output=100), defs, 0, [Item("user", 300)], [request], price=PRICE),
        Call("main", "m", Usage(fresh=4500, output=50), defs, 1, [request, output], [Item("response", 90, "text")],
             price=PRICE),  # the call's 100 tokens again, and 300 tokens of output
    ]
    s = Session("Claude Code", "x", "abcdef12", calls, {"main": Agent("main", "main")},
                [ToolCall("main", "Bash", "{}", "ls", request, output)], tool_defs_logged=True)
    tools = analyze(s, split(s))["tools"]
    [bash] = tools["by_tool"]
    assert bash["calls"] == 1
    assert bash["definition_cost"] == pytest.approx(2 * 1000e-6)  # sent with both calls
    assert bash["calls_cost"] == pytest.approx(100 * 10e-6 + 100 * 1e-6)  # written once, then sent again
    assert bash["outputs_cost"] == pytest.approx(300e-6)
    assert [t["name"] for t in tools["never_called"]] == ["NotebookEdit"]
    assert tools["never_called_cost"] == pytest.approx(2 * 3000e-6)
    assert tools["cost"] == pytest.approx(bash["cost"] + tools["never_called_cost"])
    assert all(len(line) <= WIDTH for line in render(analyze(s, split(s))).splitlines())


def test_a_call_with_output_but_no_input_costs_no_input():
    prefix = [Item("system", 3000)]
    calls = [
        Call("main", "m", Usage(cache_write=1000, output=10), prefix, 0, [Item("user", 300)]),
        Call("main", "m", Usage(output=40), prefix, 1, [Item("user", 30)]),  # a log that leaves the input out
        Call("main", "m", Usage(cache_read=1000, cache_write=10, output=10), prefix, 2, []),
    ]
    result = split(session(calls))
    assert result.calls[1].input == 0
    for call, c in zip(calls, result.calls):
        assert c.total == pytest.approx(cost(call.usage))
    assert result.calls[2].tokens["system"] == pytest.approx(result.calls[0].tokens["system"])  # counts kept
