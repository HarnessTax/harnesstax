"""Rebuild the paper's figures and tables into paper/out/.

    python run_all.py                    every figure and table (about four minutes on a large machine)
    python run_all.py figure 5           one figure; also "table 3", or several: "figure 5 table 3"
    python run_all.py --list             every figure and table: where it is, what it shows, its code and its output

Figures and tables are named by the number that the paper prints (README.md says which version of the paper).
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harnesstax_paper import items  # noqa: E402


def listing() -> str:
    lines = []
    for item in items.ITEMS:
        where = f"{item.name:<10} {'Section' if item.section[0].isdigit() else 'Appendix'} {item.section}"
        if item.builder:
            outputs = ", ".join(f"out/{o}" for o in item.outputs)
            lines.append(f"{where:<32} {item.shows}\n{'':<32} {item.builder} -> {outputs}")
            if item.note:
                lines.append(textwrap.fill(f"partly: {item.note}", 120, initial_indent=" " * 33,
                                           subsequent_indent=" " * 41))
        else:
            lines.append(f"{where:<32} {item.shows}\n{'':<32} not reproduced: {item.note}")
    return "\n".join(lines)


def selected(words: list[str]) -> list[items.Item]:
    """The items named by words such as ["figure", "5", "table", "3"] (or "figure5", "fig 5", "tab 3")."""
    chosen, kind = [], None
    for word in " ".join(words).lower().replace(",", " ").split():
        letters, digits = word.rstrip("0123456789"), word[len(word.rstrip("0123456789")):]
        if letters:
            if not "figure".startswith(letters) and not "table".startswith(letters) or len(letters) < 3:
                raise SystemExit(f"not a figure or table: {word!r} (try --list)")
            kind = "figure" if "figure".startswith(letters) else "table"
        if digits:
            if kind is None:
                raise SystemExit(f"say figure or table before {digits} (try --list)")
            try:
                chosen.append(items.find(kind, int(digits)))
            except KeyError as e:
                raise SystemExit(f"{e.args[0]} (try --list)") from None
    return chosen


def build(item: items.Item) -> None:
    if not item.builder:
        print(f"{item.name}: not reproduced ({item.note})")
        return
    start = time.time()
    item.build()
    print(f"{item.name}: {', '.join(f'out/{o}' for o in item.outputs)} ({time.time() - start:.0f} s)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("item", nargs="*", help='what to build, such as "figure 5" or "table 3"; nothing builds everything')
    p.add_argument("--list", action="store_true", help="list every figure and table, and stop")
    args = p.parse_args()
    if args.list:
        print(f"Numbered as in {items.PAPER_VERSION}.\n")
        print(listing())
        return
    start = time.time()
    for item in selected(args.item) if args.item else items.ITEMS:
        build(item)
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
