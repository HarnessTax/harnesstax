"""Every test keeps its cache, saved reports and dashboard in a folder of its own, never in ~/.harnesstax: a report a
test saved there would become the newest, and `harnesstax last` would show it."""

import pytest


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESSTAX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MCA_DATA_DIR", str(tmp_path / "mca"))
