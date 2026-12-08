# How HarnessTax splits a session's cost

The report follows the method of the HarnessTax paper (Appendix C). This page states it for session logs, and
lists what each harness's log keeps.

## The parts of a call

Every model call sends an input and receives an output. The input has two parts:

- The **prefix**, which the harness sends before the model acts:
  - tool definitions;
  - the system prompt;
  - instructions: text the harness adds to the conversation, such as reminders, the environment, project
    guidance files (CLAUDE.md, AGENTS.md) and the list of skills.
- The **accumulated context**, which grows as the session proceeds:
  - tool outputs;
  - messages between agents: the task an agent gives a subagent, the subagent's report, and other messages agents
    send each other;
  - the model's earlier responses (text and tool calls) and reasoning;
  - compaction summaries.

In Claude Code a subagent's report comes back as the output of the tool that started it, and a background task's
notification counts as output of the tool call that started the task; Codex sends a subagent's report as a message.

User prompts (what you typed) are counted on their own. The paper counts the task in the prefix; in a session, the user writes
many messages, and most of them come after the model has acted.

Two more parts appear when they apply:

- **compaction requests**: a request that summarizes the conversation (in Pi, also the branch the user leaves with
  `/tree`). Its whole input counts as one part.
- **input not in the log**: tokens the call was billed for that no logged item can hold (see rule 4).

## The split

Each call re-sends most of the previous call's input and appends new items. An item gets a token count when it is
first sent, and keeps it while later calls re-send it.

1. Items that the agent's earlier calls already sent keep their token counts.
2. The rest of the call's input tokens go to the new items. An earlier response gets the output tokens the model
   spent writing it. Earlier reasoning gets its tokens only if the input grew enough to hold it, because some
   providers drop it. The other new items share the remainder in proportion to their length in characters.
3. An item whose length the log does not record (for example, tool definitions that a release does not log) gets
   what the items of known length leave. This needs the characters per token of the session's text, which the
   split measures from the tool outputs and messages whose token counts rule 2 fixed.
4. If the remaining tokens would put fewer than one character in each token, the input carries text the log does
   not keep (for example, history that was trimmed from the file). The items get their estimated size, and the
   rest is reported as input not in the log.
5. If the input shrinks without a compaction in the log, the harness removed content we cannot see, such as old
   tool outputs it clears. The split takes those tokens from the oldest tool outputs first, then from other old
   context. If the input is smaller than even the re-sent prefix, everything re-sent is scaled down in proportion,
   so a call's parts always add up to its input.
6. The call's input cost is assigned by position: cache reads first, then cache writes, then fresh input. The parts
   therefore add up to each call's cost, and the calls add up to the session's cost.

Reasoning counts twice: once as output when the model writes it, and again as input whenever a later call re-sends
it and the provider counts it.

Rule 1 replaces the paper's matching of stored requests: a session log names each message, so a re-sent item is
recognized by identity instead of by finding the longest shared prefix.

## The report

1. **Where the cost goes**: the cost of each part, summed over all calls.
2. **First request**: the size of the first call of the conversation, by part; the instructions (text the harness
   adds besides its system prompt, such as the skills list or CLAUDE.md files) by source.
3. **Tools**: for each tool, how many times the model called it and what it cost, in three pieces: its definition,
   over every call that carried it; its calls, that is the output tokens the model spent writing them plus their
   cost each time a later call sent them again; and its outputs, over every call that sent them. The tools no agent
   called, with the cost of their definitions, and MCP servers none of whose tools were called. The most expensive
   output, and how many times calls sent it. A tool's cost thus draws on four rows of "Where the cost goes": tool
   definitions, earlier responses, tool outputs and output. Every count of tools is out of the tools the session
   declared or called.
4. **Context growth**: the first call by which the main agent's accumulated context had cost more than its prefix
   (paper, Appendix C.3), and how much the input grew.
5. **Subagents**: started, calls and cost by type; and subagent tool calls that repeat, with the same arguments, a
   call another agent made (counted when the output has at least 100 tokens).
6. **Calls by role**: main agent, subagents, and compaction requests.

## Every session

`harnesstax all` (`/ht all` in an agent) reads every session log the harnesses keep: Claude Code's in its config
folder and in any `~/.claude*` folder, Codex's in `sessions` and `archived_sessions` of `~/.codex` and of any
`~/.codex*` folder (some people keep one per account), and Pi's in `~/.pi/agent/sessions`. A subagent's log is read
with its session's, not on its own, and a session found twice (in a copy of a folder, say) counts once. It then
sums the reports:

- per harness and over all of them: each part's cost, and the cost per day (per week over more than 60 days),
  each call counted on the day it was made;
- how many sessions' accumulated context cost more than their prefix, and the median prefix of a first request;
- each tool across sessions: the sessions that called it, how often, and its definition, calls and outputs; the
  tools no session called; what sessions paid for tools they declared but never called;
- subagents by type.

It prints an overview and writes a dashboard, `~/.harnesstax/dashboard.html`: one page whose sections each have a
menu to pick a harness, and where each session opens to its report. Reports are kept in `~/.harnesstax/cache` and made again when
a log (or a subagent's log) changes, or the prices, the time zone or the version of HarnessTax do. Sessions whose
models have no price are counted but left out of the sums, and the overview names those models.

Costs use public API prices (`src/harnesstax/prices.json`, with the date they were read). On a subscription, they
are what the same tokens would cost through the API. Add or override prices in `~/.harnesstax/prices.json`, in the
same form as the bundled file; an entry for a model already there may give only the prices that change.

## What each harness logs

| | Claude Code | Codex | Pi |
|---|---|---|---|
| Session log | `~/.claude/projects/<project>/<id>.jsonl` | `~/.codex/sessions/…/rollout-*.jsonl`, older ones compressed (`.jsonl.zst`) | `~/.pi/agent/sessions/<project>/*.jsonl` |
| Usage per call | yes | yes (`token_count`; newer releases also log each response's usage) | yes, with Pi's own cost |
| Tool definitions | in releases that record request shapes | from release 0.170 (`additional_tools`) | recorded by the HarnessTax extension |
| System prompt | request shapes or prompt snapshots | yes (`base_instructions`) | recorded by the HarnessTax extension |
| Subagents | `<id>/subagents/agent-*.jsonl` | one rollout per thread; a forked thread's starts with a copy of its parent's records | none (a tool that calls a model counts as one) |
| Messages between agents | the subagent's task; its report is the output of the tool that started it | `agent_message` items | none |
| Compaction | boundary entry; its request's usage is not logged | local: summary call, then `compacted`; remote: `compacted` alone, with its request's usage in newer releases only | `compaction` entry with its usage; a branch left with `/tree`: `branch_summary` entry with its usage |

Codex compresses older rollouts with zstd. HarnessTax reads them with Python's own zstd module (Python 3.14 on),
the `zstandard` package or the `zstd` command, whichever is there; without any of them, it counts them as logs it
could not read.

In a Codex rollout, a few billed calls have no `token_count` of their own. When a turn is aborted while its tools
run, its last call gets none, but Codex adds that call's usage to the session's total: the report gives the call what
the total gained besides the next call's usage. A response that logged no items is counted from its usage alone. A
forked thread's rollout starts with a copy of its parent's records; they are context for the thread's first call, not
calls, compactions or tool calls of its own. In a remote compaction the model provider writes the summary, and older
releases log no usage for that request: the report says how many such compactions it could not count. Codex encrypts
some of what agents send each other; the report counts the encrypted text's length, a third longer or more than the
text itself.

A Pi session is a tree: `/tree` goes back to any entry, and each request sends the path from the root to the current
entry, from its latest compaction on.

When the log omits the tool definitions or the system prompt, the report estimates them as one piece from the first
call, and cannot list tools that were never called.
