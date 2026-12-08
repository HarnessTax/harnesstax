"""How the text output (the session report, the overview of every session) writes numbers and lines, and colors
them on a terminal. The dashboard writes its numbers the same way."""

from __future__ import annotations

import os
import re
import textwrap

from .session import GROUP_LABELS

WIDTH = 64  # Claude Code shows hook messages about this wide

# One meaning per color, as on the dashboard and in the paper. The parts of the cost wear the dashboard's colors, on
# their bars only: the prefix blue, the user prompts a lighter blue, the accumulated context gold, the output teal, and
# "other" a gray hatch (▒). Money spent on nothing is red, and gray text is what matters less. What matters most is
# bold, in the text's own color: titles, the total, the link. Text, red and gray come from Catppuccin
# (https://catppuccin.com/palette): Mocha on dark terminals, Latte on light ones. On a terminal whose background is
# unknown, mid-tones that read on dark and light alike, and no color of its own for the text: it keeps the
# terminal's.
PALETTES = {
    "dark": {"text": "#cdd6f4", "waste": "#f38ba8", "muted": "#a6adc8",
             "prefix": "#2c60b5", "user": "#5a92e4", "context": "#c48100", "output": "#239c8d", "other": "#8f8c84"},
    "light": {"text": "#4c4f69", "waste": "#d20f39", "muted": "#6c6f85",
              "prefix": "#2a70dd", "user": "#82b1f6", "context": "#de9f47", "output": "#049383", "other": "#8d8a82"},
    "unknown": {"text": None, "waste": "#d33f5f", "muted": "#7f849c",
                "prefix": "#2a70dd", "user": "#5a92e4", "context": "#c48100", "output": "#049383", "other": "#8d8a82"},
}
BOLD, END = "\x1b[1m", "\x1b[0m"
EIGHTHS = " ▏▎▍▌▋▊▉"  # a cell filled from the left by 0 to 7 eighths
FULL, HATCH = "█", "▒"

# The table of parts, "Where the cost goes", in the session report and the overview: each group of parts, then the
# parts under it, each with its cost and its percentage of the total cost. A row that stands for a group also draws
# it as a bar, BAR columns for the whole cost (a column is 5% of it), from BAR_START columns in, or further when a
# name is longer; the bar gives up a column when the table would otherwise be wider than WIDTH.
BAR, BAR_START = 20, 24
COST, SHARE = 11, 8

# A number as the text writes it ("1,071", "$4.54", "<$0.01", "(43%)", "16.3K", "11.4x"): a line never breaks between
# it and the word after it.
NUMBER = r"[(<~]*\$?\d[\d,.]*[%KMBx]?\)?"
GLUE = "\u00a0"  # a space that textwrap does not break at
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")  # control characters: C0, DEL and C1
SURROGATE = re.compile(r"[\ud800-\udfff]")  # half of a character: what Python makes of a byte that is not UTF-8


def dollars(x: float) -> str:
    """Dollars and cents; "<$0.01" for less than a cent, which three digits after the point made hard to read."""
    return "<$0.01" if 0 < x < 0.01 else f"${x:,.2f}"


def short_number(x: float) -> str:
    """A number shortened with K, M or B: 950, 16.9K, 2.4M."""
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:.0f}"


def percent(x: float) -> str:
    """A share in a sentence: "<1%" rather than a "0%" that is not nothing."""
    return "<1%" if 0 < x < 0.005 else f"{x:.0%}"


def plural(count: int, noun: str) -> str:
    """A count and its noun: '1 call', '1,200 calls'."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def listing(items: list[str], most: int | None = None) -> str:
    """Items in a sentence: 'a', 'a and b', 'a, b and c'. Past `most` items, the first `most` and how many more."""
    if most is not None and len(items) > most + 1:
        items = items[:most] + [f"{len(items) - most} more"]
    return " and ".join(items) if len(items) < 3 else ", ".join(items[:-1]) + " and " + items[-1]


def printable(text: str) -> str:
    """Text as a terminal may show it, without control characters. A log's text (a model's or a tool's name, a
    command) could use them to move the cursor, change the colors or set the clipboard (OSC 52). What is no
    character, such as a byte of a file name that is not UTF-8, shows as "�": it could not be printed."""
    return SURROGATE.sub("\ufffd", CONTROL.sub("", text))


def wrap(line: str) -> str:
    """Wrap a long line, indenting its continuation under the line's own indentation. It breaks only between words,
    and never between a number and its word ("2 compactions"); a line of items separated by " · " breaks only
    between items, after the "·"."""
    if len(line) <= WIDTH:
        return line
    indent = " " * (len(line) - len(line.lstrip()) + 2)
    if " · " not in line:
        return _fill(line, indent)
    items = line.strip().split(" · ")
    rows, row = [], line[: len(line) - len(line.lstrip())] + items[0]  # the first row starts with the first item
    for number, item in enumerate(items[1:], 2):  # each item after it, numbered from 2
        room = 0 if number == len(items) else len(" ·")  # a row broken after this item ends with " ·"
        if len(row) + len(" · ") + len(item) + room <= WIDTH:
            row += " · " + item
        else:
            rows.append(row + " ·")
            row = indent + item
    rows.append(row)
    return "\n".join(_fill(r, indent) if len(r) > WIDTH else r for r in rows)  # an item too long for a row of its own


def _fill(text: str, indent: str) -> str:
    """Text wrapped at word boundaries, continuation rows indented by `indent`, each number held to its word."""
    held = re.sub(rf"(?<!\S)({NUMBER}) (?=\S)", rf"\1{GLUE}", text)
    return textwrap.fill(held, WIDTH, subsequent_indent=indent, break_on_hyphens=False).replace(GLUE, " ")


def shorten(text: str, width: int) -> str:
    """Text cut to `width` characters at most, with "…" where it was cut. A path ("/home/me/src/a.py") first loses
    its leading folders ("…/src/a.py"), the longest path first: its end names the file. Then text that is a path
    keeps its end, other text (a command) its start."""
    if len(text) <= width:
        return text
    words = text.split(" ")
    while len(" ".join(words)) > width:
        paths = [(len(w), i) for i, w in enumerate(words) if _without_a_folder(w)]
        if not paths:
            break
        i = max(paths)[1]  # the longest path (the last of the longest)
        words[i] = _without_a_folder(words[i])
    text = " ".join(words)
    if len(text) <= width:
        return text
    if len(words) == 1 and "/" in text:
        return "…" + text[len(text) - width + 1:]
    return text[: width - 1] + "…"


def _without_a_folder(word: str) -> str:
    """A word that holds a path, with the path's first folder dropped ("…/b/c.py" from "a/b/c.py", "/a/b/c.py" or
    "…/a/b/c.py"); "" when that would not make it shorter. What comes before the path stays: a flag's "--out=", a
    quote. A link is not a path."""
    found = re.search(r"[^\s=:'\"(]*/", word)
    if not found or "://" in word:
        return ""
    head, path = word[: found.start()], word[found.start():]
    trail = "/" if path.endswith("/") and len(path) > 1 else ""
    parts = path[: len(path) - len(trail)].split("/")
    rest = parts[1:] if parts[0] in ("", "~", ".", "..", "…") else parts  # after a root, or from the first folder
    for k in range(1, len(rest)):
        shorter = f"{head}…/{'/'.join(rest[k:])}{trail}"
        if len(shorter) < len(word):
            return shorter
    return ""


def bar(share: float, width: int, hatch: bool = False) -> str:
    """A bar `share` of `width` cells long: solid, its last cell filled in eighths; or a hatch (the "other" parts),
    in whole cells. A share too small for an eighth (or for half a cell of hatch) has no bar."""
    if hatch:
        return HATCH * round(share * width)
    full, rest = divmod(round(share * width * 8), 8)
    return FULL * full + EIGHTHS[rest].strip()


def parts_table(rows: list[dict], total: float, money=dollars, bars: bool = True,
                split: bool = False) -> list[list[tuple[str, str]]]:
    """The table of parts, a row of pieces (text, role) per line. Each of `rows` has a group, a label, a cost and a
    depth: 0 for a row that stands for its group (the group, or a part shown alone), 1 for a part under its group, 2
    for the tools never called under the tool definitions. A row of depth 0 is bold, with a bar of its share in its
    group's color (a hatch for "other"), unless not `bars`; a part under 1% of the cost is gray, the tools never
    called red. With `split`, a bar of the whole cost, split into the groups, stands above the table, as wide as it
    is. `money` writes an amount: dollars, or tokens."""
    # The bars start at BAR_START, or a space after the longest name of depth 0 (indented by 2) if that is further in.
    start = max([BAR_START] + [2 + len(r["label"]) + 1 for r in rows if not r["depth"]])
    width = min(BAR, WIDTH - start - COST - SHARE)  # (an "Output (100% reasoning)" leaves the bar a column less)
    title = "Where the cost goes"
    head = f"{title:<{start + width}}{'cost':>{COST}}{'% cost':>{SHARE}}"
    groups: dict[str, float] = {}  # the cost of each group, in the table's order
    for r in rows:
        if not r["depth"]:
            groups[r["group"]] = groups.get(r["group"], 0.0) + r["cost"]
    out = [split_bar(groups, total, len(head))] if split and total else []
    out.append([(title, "title"), (head[len(title):], "muted")])
    for r in rows:
        share = percent(r["cost"] / total if total else 0.0)
        numbers = f"{money(r['cost']):>{COST}}{share:>{SHARE}}"
        if not r["depth"]:  # a group: its name, its bar, its numbers
            drawn = bar(r["cost"] / total, width, hatch=r["group"] == "other") if bars and total else ""
            out.append([("  ", ""), (r["label"], "headline"), (" " * (start - 2 - len(r["label"])), ""),
                        (drawn, r["group"]), (" " * (width - len(drawn)), ""), (numbers, "text")])
        else:  # a part, or under the tool definitions, those of the tools never called
            indent = 2 + 2 * r["depth"]
            if r["depth"] == 2:
                role = "waste"
            elif share == "<1%":
                role = "muted"
            else:
                role = "text"
            out.append([(" " * indent, ""), (f"{r['label']:<{start + width - indent}}{numbers}", role)])
    return out


def split_bar(groups: dict[str, float], total: float, width: int) -> list[tuple[str, str]]:
    """The whole cost as one bar `width` cells wide, split into the groups of parts (each group's cost, in the
    table's order) in their colors, as the dashboard's bar of all sessions. Each group gets its share of the cells,
    the cells rounding leaves going to the largest remainders; a group whose share reads 1% or more gets one cell at
    least, taken from the group with the most. Only in color: a bar of one character could not show where a group
    ends."""
    cells = share_out(list(groups.values()), width, total)
    for i, cost in enumerate(groups.values()):
        if not cells[i] and cost and percent(cost / total) != "<1%":
            cells[cells.index(max(cells))] -= 1
            cells[i] += 1
    return [((HATCH if g == "other" else FULL) * n, g) for g, n in zip(groups, cells) if n]


def share_out(values: list[float], width: int, total: float) -> list[int]:
    """`width` units shared out among `values` in proportion to their share of `total`, in whole units that add up
    to `width`: each its whole part, then the units rounding leaves to the largest remainders."""
    exact = [width * v / total for v in values]
    whole = [int(x) for x in exact]
    left_over = width - sum(whole)
    largest_remainder_first = sorted(range(len(exact)), key=lambda i: whole[i] - exact[i])
    for i in largest_remainder_first[:left_over]:
        whole[i] += 1
    return whole


def terminal_styles(palette: dict[str, str | None], body: bool) -> dict[str, tuple[str, str]]:
    """What starts and ends each role: terminal escape codes. Titles, the headline and what is hot are bold, in the
    text's color; each group of parts (prefix, user, context, other, output) is a role, for its bar. The plain text
    keeps the terminal's own color unless `body` asks for the palette's, and the palette has one: on a background it
    does not know, the terminal's own color is the only one sure to read."""
    fg = {role: foreground(color) if color else "" for role, color in palette.items()}
    text = fg["text"] if body else ""
    codes = {"": "", "text": text, "headline": BOLD + text, "title": BOLD + text, "hot": BOLD + text,
             "waste": fg["waste"], "muted": fg["muted"], **{g: fg[g] for g in GROUP_LABELS}}
    return {role: (code, END if code else "") for role, code in codes.items()}


def html_styles() -> dict[str, tuple[str, str]]:
    """What starts and ends each role: HTML spans, plain text left as it is."""
    spans = {role: (f'<span class="{role}">', "</span>") for role in ("headline", "title", "waste", "hot", "muted")}
    return {"": ("", ""), "text": ("", ""), **spans}


def foreground(color: str) -> str:
    """The escape code of a text color: exact where the terminal says it can show it, else the nearest of the
    terminal's 256 colors."""
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    if os.environ.get("COLORTERM") in ("truecolor", "24bit"):
        return "\x1b[38;2;{};{};{}m".format(*rgb)
    return f"\x1b[38;5;{_nearest(rgb)}m"


def _nearest(rgb: tuple[int, ...]) -> int:
    """The nearest of the 256 colors every terminal shows: a 6x6x6 cube (16 to 231), then 24 grays (232 to 255)."""
    levels = (0, 95, 135, 175, 215, 255)
    table = {16 + 36 * r + 6 * g + b: (levels[r], levels[g], levels[b])
             for r in range(6) for g in range(6) for b in range(6)}
    table.update({232 + n: (8 + 10 * n,) * 3 for n in range(24)})
    return min(table, key=lambda n: sum((x - y) ** 2 for x, y in zip(table[n], rgb)))


def paint(text: str, title: int, title_style: tuple[str, str], style: tuple[str, str], escape=str) -> str:
    """Color a wrapped line: its first `title` characters in `title_style`, the rest in `style`; indentation stays
    plain. `escape` makes the text safe for the output (html.escape for a page)."""
    out = []
    for k, piece in enumerate(text.split("\n")):
        head = piece[:title] if k == 0 else ""
        body = piece[len(head):]
        indent = body[: len(body) - len(body.lstrip())]
        out.append(_on(head, title_style, escape) + indent + _on(body[len(indent):], style, escape))
    return "\n".join(out)


def paint_spans(spans: list[tuple[str, tuple[str, str]]], escape=str) -> str:
    """A line made of pieces, each in its own style (a row of a table: its name, its bar, its numbers); spaces stay
    plain."""
    return "".join(_on(text, style if text.strip() else ("", ""), escape) for text, style in spans)


def _on(text: str, style: tuple[str, str], escape=str) -> str:
    """Text in a style: between its start and end codes, unless the style or the text is empty."""
    start, end = style
    return f"{start}{escape(text)}{end}" if start and text else escape(text)
