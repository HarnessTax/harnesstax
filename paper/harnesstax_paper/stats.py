"""The paper's statistics (Appendix G.3): paired task bootstrap, exact sign-flip test, Holm, equivalence.

Every comparison pairs two arms (two harnesses, or a variant and its control) on the same tasks. A task's runs stay
together: the unit is the per-task mean.

- The 95% interval comes from 10,000 bootstrap draws of tasks with replacement, from one random stream per comparison
  (seeded by the comparison's name, so results do not depend on the order of computation).
- A gap is statistically detectable when the two-sided exact sign-flip test over tasks gives p < 0.05.
- Two success rates are similar when the 90% interval of their difference lies strictly inside +-10%.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

SEED = 20261026
DRAWS = 10_000
ALPHA = 0.05
EXACT_MAX_TASKS = 36  # up to this many tasks, cost tests enumerate every sign pattern of the unrounded differences
COST_STEP = 1e-4  # beyond it, cost differences are rounded to $0.0001 and counted on that lattice
EPS = 1e-9


def rng_for(*key, seed: int = SEED) -> np.random.Generator:
    """One random stream per comparison, named by `key`. A few analyses of the paper seeded their streams with another
    number (`seed`); their modules name it."""
    digest = hashlib.sha256(repr((seed,) + key).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def bootstrap_rows(n: int, rng: np.random.Generator, draws: int = DRAWS) -> np.ndarray:
    """Task indices of each bootstrap draw: a (draws, n) matrix."""
    return rng.integers(0, n, size=(draws, n))


# ---------------------------------------------------------------------------------------------- exact sign-flip test


def signflip_exact(differences) -> float:
    """Two-sided p of the sign-flip test for rational per-task differences, counted exactly.

    Under no difference, each task's two arms are exchangeable, so each per-task difference keeps or flips its sign
    with probability 1/2. Tasks with no difference drop out; p = P(|sum| >= |observed sum|).
    """
    fractions = [Fraction(d) for d in differences]
    scale = math.lcm(*(f.denominator for f in fractions)) if fractions else 1
    ints = [abs(int(f * scale)) for f in fractions if f != 0]
    observed = abs(sum(int(f * scale) for f in fractions))
    counts = {0: 1}
    for a in ints:
        nxt: dict[int, int] = defaultdict(int)
        for s, c in counts.items():
            nxt[s + a] += c
            nxt[s - a] += c
        counts = nxt
    extreme = sum(c for s, c in counts.items() if abs(s) >= observed)
    return extreme / 2 ** len(ints)


def signflip_cost(differences) -> float:
    """Two-sided p for per-task cost differences (real numbers).

    Up to EXACT_MAX_TASKS tasks, every pattern is enumerated (meet in the middle). Beyond, the differences are rounded
    to COST_STEP dollars and the patterns are counted on that lattice, which alters no result in the paper.
    """
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    if len(d) == 0 or abs(d.sum()) <= EPS:
        return 1.0
    if len(d) <= EXACT_MAX_TASKS:
        return _meet_in_the_middle(d)
    units = np.rint(d / COST_STEP).astype(np.int64)
    sizes = np.abs(units[units != 0])
    total = int(sizes.sum())
    dist = np.ones(1)  # probability of each sum, index i <-> sum i - (sum of sizes so far)
    for a in sorted(int(x) for x in sizes):
        nxt = np.zeros(len(dist) + 2 * a)
        nxt[: len(dist)] += dist
        nxt[2 * a :] += dist
        dist = nxt * 0.5
    sums = np.abs(np.arange(-total, total + 1))
    return float(min(1.0, dist[sums >= abs(int(units.sum()))].sum()))


def _meet_in_the_middle(d: np.ndarray) -> float:
    target = abs(d.sum())
    half = len(d) // 2

    def all_sums(x):
        s = np.zeros(1)
        for v in x:
            s = np.concatenate([s + v, s - v])
        return s

    left, right = all_sums(d[:half]), np.sort(all_sums(d[half:]))
    count = 0
    for chunk in np.array_split(left, max(1, len(left) // 65536)):
        count += int((len(right) - np.searchsorted(right, target - EPS - chunk, side="left")).sum())
        count += int(np.searchsorted(right, -(target - EPS) - chunk, side="right").sum())
    return count / 2.0 ** len(d)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input's order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------------------------------------- two-arm comparisons


@dataclass
class SuccessGap:
    tasks: int
    a: float  # success rate of arm a (0-1)
    b: float
    gap: float  # a - b
    ci95: tuple[float, float]
    ci90: tuple[float, float]
    se: float
    p: float
    tasks_differ: int

    @property
    def detectable(self) -> bool:
        return self.p < ALPHA

    def similar(self, margin: float = 0.10) -> bool:
        return self.ci90[0] > -margin + EPS and self.ci90[1] < margin - EPS

    @property
    def floor_or_ceiling(self) -> bool:
        return (self.a < 0.10 and self.b < 0.10) or (self.a > 0.90 and self.b > 0.90)


@dataclass
class CostRatio:
    tasks: int
    ratio: float  # mean cost of a over mean cost of b
    ci95: tuple[float, float]
    p: float
    log_se: float

    @property
    def detectable(self) -> bool:
        return self.p < ALPHA


def success_gap(a: dict[str, Fraction], b: dict[str, Fraction], key: tuple) -> SuccessGap:
    """Compare per-task success rates (exact fractions: passes / runs) on the tasks both arms ran."""
    tasks = sorted(set(a) & set(b))
    xa = np.array([float(a[t]) for t in tasks])
    xb = np.array([float(b[t]) for t in tasks])
    d = xa - xb
    boot = d[bootstrap_rows(len(d), rng_for("success", *key))].mean(1)
    exact = [a[t] - b[t] for t in tasks]
    return SuccessGap(
        tasks=len(tasks), a=xa.mean(), b=xb.mean(), gap=d.mean(),
        ci95=tuple(np.percentile(boot, [2.5, 97.5])), ci90=tuple(np.percentile(boot, [5, 95])),
        se=float(boot.std(ddof=1)), p=signflip_exact(exact), tasks_differ=sum(1 for x in exact if x != 0),
    )


def cost_ratio(a: dict[str, float], b: dict[str, float], key: tuple) -> CostRatio:
    """Compare mean costs per run on the tasks where both arms have a recorded cost."""
    tasks = sorted(set(a) & set(b))
    ca = np.array([a[t] for t in tasks])
    cb = np.array([b[t] for t in tasks])
    rows = bootstrap_rows(len(tasks), rng_for("cost", *key))
    ratios = ca[rows].mean(1) / cb[rows].mean(1)
    return CostRatio(
        tasks=len(tasks), ratio=ca.mean() / cb.mean(), ci95=tuple(np.percentile(ratios, [2.5, 97.5])),
        p=signflip_cost(ca - cb), log_se=float(np.log(ratios).std(ddof=1)),
    )
