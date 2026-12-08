"""The look of the paper's figures and tables: a Times-like serif, sharp dark ink, one color per harness and per model,
and numbers rounded as the paper prints them."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out"

INK = "#111111"  # titles, legends, annotations
TEXT = "#2e2e2e"  # tick and axis labels
AXIS = "#4a4a4a"  # spines and ticks
GRID = "#ebebeb"  # value-axis gridlines
HARNESS_COLOR = {"cc": "#d97757", "codex": "#6f4bd8", "pi": "#6e6862", "cursor": "#2f7d6d"}
MODEL_COLOR = {"fable": "#BF4D43", "opus55": "#8C3F2B", "opus48": "#CC785C", "sonnet": "#BB8A68",
               "haiku": "#A29376", "sol": "#1B3C74", "luna": "#5695F2", "kimi": "#1FA463"}
COLUMN = 3.25  # inches: one column of the paper
PAGE = 6.75  # inches: both columns

plt.rcParams.update({
    "font.family": "STIXGeneral",  # ships with matplotlib, so every machine draws the same PDF
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,  # TrueType, never Type 3
    "font.size": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelsize": 7.5, "axes.labelcolor": TEXT,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.labelcolor": INK, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def num(x: float, digits: int = 1, signed: bool = False, math: bool = False) -> str:
    """`x` rounded half up to `digits` decimals, as the paper prints its numbers, never as -0; `signed` puts a + on
    positive values. In running text (the default) a minus is typeset as $-$ and a signed zero reads +0.0. Inside math
    mode (`math`, the Section 8 tables) a minus stays a hyphen and a zero has no sign."""
    d = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    d = abs(d) if d == 0 else d
    if math:
        return f"{d:+}" if signed and d != 0 else f"{d}"
    return (f"{d:+}" if signed else f"{d}").replace("-", "$-$")


def tint(colour: str, white: float) -> str:
    """The colour mixed with `white` (0-1) parts of white: light whiskers that do not darken where they cross."""
    rgb = [int(colour[k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{round(v + (255 - v) * white):02x}" for v in rgb)


def grid(ax, axis: str = "y") -> None:
    """Light gridlines on the value axis, behind the data."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name: str) -> Path:
    """Write out/<name>.pdf, where the name starts with the figure's number in the paper (items.py)."""
    path = OUT / f"{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def write_table(name: str, text: str) -> Path:
    """Write out/<name>.tex, where the name starts with the table's number in the paper (items.py)."""
    path = OUT / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path
