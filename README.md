<div align="center">

# HarnessTax

**An accountant for your coding agent's tokens.**

HarnessTax reads the logs that Claude Code, Codex and Pi already keep and shows where your tokens go.<br>
It runs locally and makes no model calls, so the analysis adds no cost.

[Website](https://harnesstax.github.io/accountant/) · [Paper](https://arxiv.org/abs/2612.05657) · [How it counts](docs/method.md) · [Guide](docs/guide.md)

</div>

## Understand every session on your host

```bash
uvx harnesstax all --open
```

The command prints an overview and opens a dashboard in your browser.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/terminal-all-dark.svg"><img alt="The overview that harnesstax all prints, with the cost of each agent and where the cost goes" src="docs/images/terminal-all-light.svg"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-dark.png"><img alt="The dashboard, with the total cost and where the cost goes for all agents and for each one" src="docs/images/dashboard-light.png" width="556"></picture>

<sub>The pictures show a sample of the paper's public runs.</sub>

## Understand the session you are in

| Agent | Install once | Then type |
|---|---|---|
| Claude Code | `/plugin marketplace add HarnessTax/harnesstax`<br>`/plugin install harnesstax@harnesstax` | `/ht` |
| Codex | `codex plugin marketplace add HarnessTax/harnesstax`<br>`codex plugin add harnesstax@harnesstax` | `ht` |
| Pi | `pi install npm:harnesstax` | `/ht` |

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/terminal-ht-dark.svg"><img alt="The report that /ht prints in Claude Code, with the cost of the session and where it goes" src="docs/images/terminal-ht-light.svg"></picture>

`/ht all` (`ht all` in Codex) shows the overview of every session and writes the dashboard. When you quit, the
session's report prints in your terminal.

While Remote Control is on, `/ht` in Claude Code costs one model call. The report then comes as Claude's reply, so
that your phone can show it.

## What it counts

HarnessTax splits the cost of each model call into the parts below, following the method of our paper. The parts of
a call add up to its cost.

| Part | What it is |
|---|---|
| **Prefix** | Tool definitions, the system prompt and instructions such as `CLAUDE.md` or `AGENTS.md`. The agent sends it again with every call. |
| **User prompts** | What you typed. |
| **Accumulated context** | Tool outputs, earlier responses and reasoning, messages between agents, and compaction summaries. Each later call sends it again. |
| **Other** | Compaction requests, and input that the log does not keep. |
| **Output** | What the model writes, reasoning included. |

We price calls with one fixed list of public API prices. On a subscription, the report shows what the same tokens
would cost through the API. [How it counts](docs/method.md) gives the method in full.

## Contributing

HarnessTax is plain Python with no dependencies. Each agent has an adapter in
[`src/harnesstax/adapters/`](src/harnesstax/adapters/) that reads its logs. The cost split and the reports are the same
for every agent. To add an agent, start with [`adapters/__init__.py`](src/harnesstax/adapters/__init__.py), which
describes what an adapter does. The plug-ins are in [`integrations/`](integrations/).

```bash
python3 -m pytest -q                        # run the tests
PYTHONPATH=src python3 -m harnesstax all    # run from a clone
```

## Citation

If you use HarnessTax, please cite our paper,
[*HarnessTax: How Much Does the Harness Matter for Coding Agents?*](https://arxiv.org/abs/2612.05657) The scripts in
[`paper/`](paper/) rebuild most of its figures and tables.

```bibtex
@misc{pan2026harnesstaxdoesharnessmatter,
      title={HarnessTax: How Much Does the Harness Matter for Coding Agents?},
      author={Melissa Z. Pan and Shuo Yang and Negar Arabzadeh and Wei-Lin Chiang and Ion Stoica and Matei Zaharia},
      year={2026},
      eprint={2612.05657},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.05657},
}
```

## License

[Apache 2.0](LICENSE)
