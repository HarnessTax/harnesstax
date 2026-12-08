"""The list of figures and tables (items.py): every number once, every builder real, and output names that agree with
the code that writes them. These tests need no data."""

import inspect
import re
from pathlib import Path

import pytest

from harnesstax_paper import items

PACKAGE = Path(items.__file__).parent


def test_every_number_once():
    for kind, count in (("Figure", 22), ("Table", 41)):
        numbers = [i.number for i in items.ITEMS if i.kind == kind]
        assert sorted(numbers) == list(range(1, count + 1)), kind


@pytest.mark.parametrize("item", [i for i in items.ITEMS if i.builder], ids=lambda i: i.name)
def test_builder_writes_its_outputs(item):
    source = inspect.getsource(item.function())
    prefix = f"{item.kind.lower()}{item.number:02d}_"
    assert item.outputs and all(o.startswith(prefix) for o in item.outputs)
    for output in item.outputs:
        stem = output.rsplit(".", 1)[0]
        # a literal name, or an f-string whose fixed part is the name up to the varying end (Figure 13)
        assert f'"{stem}"' in source or any(f'f"{stem[:len(stem) - len(end)]}{{' in source
                                            for end in ("swe", "tb2")), (item.name, output)


def test_no_output_outside_the_list():
    """Every figure or table name in the code belongs to an item, so out/ holds nothing unlisted."""
    listed = {o.rsplit(".", 1)[0] for i in items.ITEMS for o in i.outputs}
    written = set()
    for path in PACKAGE.glob("*.py"):
        written |= set(re.findall(r'style\.(?:save\(fig, |write_table\()f?"((?:figure|table)\d\d_[a-z0-9_]+)', path.read_text()))
    assert all(any(o.startswith(w) for o in listed) for w in written), written - listed


def test_not_reproduced_say_why():
    for item in items.ITEMS:
        assert bool(item.builder) == (item.status != "not reproduced"), item.name
        assert item.status in ("reproduced", "reproduced, with differences", "not reproduced"), item.name
        assert (item.status == "reproduced") == (item.note == ""), item.name


def test_readme_lists_every_item():
    readme = (PACKAGE.parent / "README.md").read_text()
    assert "2612.05657v1" in readme and "2612.05657v1" in items.PAPER_VERSION
    missing = [row for row in items.readme_rows() if row not in readme]
    assert not missing, "README.md lacks these rows (print them with items.readme_rows()):\n" + "\n".join(missing)


def test_find():
    assert items.find("figure", 5).builder == "cost_breakdown.figure_steps_main"
    assert items.find("Table", 4).outputs == ("table04_dataset.tex",)
    with pytest.raises(KeyError):
        items.find("figure", 99)
