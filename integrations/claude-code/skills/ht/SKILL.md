---
name: ht
description: HarnessTax report of this session - where its tokens and cost go (prefix, accumulated context, tool definitions never called, subagents); with "all", every session on this computer and a dashboard. Use when the user asks what this session, or all their sessions, cost or where the tokens went.
---
If the HarnessTax plug-in has already put the report in this conversation (it does when the user types /ht while
Remote Control is connected), show that report. Otherwise run
`python3 "${CLAUDE_PLUGIN_ROOT}/integrations/run_harnesstax.py" report --harness claude-code --session-id "${CLAUDE_SESSION_ID}"`,
or, if the user asked about all their sessions rather than this one,
`python3 "${CLAUDE_PLUGIN_ROOT}/integrations/run_harnesstax.py" all`, and show its output.

Show the report to the user exactly as printed, in a code block, with no commentary.
