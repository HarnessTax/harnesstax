---
name: ht
description: HarnessTax report of this Codex session - where its tokens and cost go (prefix, accumulated context, tool definitions never called, subagents); with "all", every session on this computer and a dashboard. Use when the user asks what this session, or all their sessions, cost or where the tokens went.
---
Run `python3 <root>/integrations/run_harnesstax.py report --harness codex` in the session's working directory, where
`<root>` is the plug-in's folder: the one that holds `integrations/` and `src/` (this file is
`<root>/integrations/codex/skills/ht/SKILL.md`).

If the user asked about all their sessions rather than this one, run `python3 <root>/integrations/run_harnesstax.py all`
instead. It cannot run in the sandbox: it writes the dashboard to `~/.harnesstax` and starts a server on this computer
for the dashboard's link. So run it outside the sandbox from the start: request escalation with
`sandbox_permissions: "require_escalated"` and the justification "Let HarnessTax write its dashboard to ~/.harnesstax
and serve it on this computer?". If the request is refused or cannot be made, do not run it in the sandbox; tell the
user to type `ht all` instead, which the plug-in answers by itself, outside the sandbox.

Show the output to the user exactly as printed, in a code block, with no commentary.
