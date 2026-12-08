"""What each agent installs as the plug-in: its manifests, and the files they name."""

import json
import re
from pathlib import Path

import harnesstax

ROOT = Path(__file__).resolve().parent.parent


def test_codex_installs_src_alone_with_all_it_runs():
    """Codex copies a plug-in's folder, and asks to trust its hooks again whenever the copy's files change. A copy of
    the whole repository changes with every clone, through its .git: Codex's marketplace, which Codex reads before
    Claude Code's, names src/ as the plug-in, and every file the plug-in runs is in it."""
    market = json.loads((ROOT / ".agents" / "plugins" / "marketplace.json").read_text())
    assert [p["source"] for p in market["plugins"] if p["name"] == "harnesstax"] == ["./src"]
    plugin = ROOT / "src"
    manifest = json.loads((plugin / ".codex-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "harnesstax"
    assert (plugin / manifest["skills"] / "ht" / "SKILL.md").is_file()
    commands = [hook["command"] for entries in json.loads((plugin / manifest["hooks"]).read_text())["hooks"].values()
                for entry in entries for hook in entry["hooks"]]
    assert commands and all((plugin / re.search(r'"\$\{PLUGIN_ROOT\}/([^"]+)"', c)[1]).is_file() for c in commands)
    assert "integrations" not in (plugin / manifest["skills"] / "ht" / "SKILL.md").read_text()


def test_claude_code_keeps_the_repository_as_its_plug_in():
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert [p["source"] for p in market["plugins"] if p["name"] == "harnesstax"] == ["./"]
    manifest = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    assert (ROOT / manifest["hooks"]).is_file()


def test_every_package_has_the_same_version():
    codex = json.loads((ROOT / "src" / ".codex-plugin" / "plugin.json").read_text())["version"]
    npm = json.loads((ROOT / "package.json").read_text())["version"]
    assert codex == npm == harnesstax.__version__
