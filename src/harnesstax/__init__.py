"""HarnessTax: where a coding agent session's tokens go.

How a report is made, module by module:

  adapters/     read a harness's session log (Claude Code, Codex, Pi) into a Session (session.py)
  split.py      split each model call's cost between the parts of its input, and its output
  analysis.py   turn the split into the session's report, as plain data
  report.py     write the report as text: `harnesstax`, and /ht in an agent
  overview.py   read every session and add their reports up: `harnesstax all`
  dashboard.py  the same sums as one HTML page, which serve.py shows at a link on this computer
  formatting.py how the text writes numbers, wraps its lines and colors them
  logs.py       where each harness keeps its logs; prices.py what each model costs
  cli.py        the commands, and the hooks the plug-ins run
"""

__version__ = "0.1.0"
