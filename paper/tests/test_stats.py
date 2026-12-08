"""The shared statistics: small cases worked by hand, then the paper's headline counts (Section 4)."""

from fractions import Fraction

import numpy as np
import pytest

from harnesstax_paper import data, stats


def test_signflip_counts_every_pattern():
    # Five tasks that all favor one arm: 2 of the 32 patterns are as extreme, so p = 1/16 and the gap is not
    # detectable. A gap resting on five or fewer tasks never is (Appendix G.3).
    assert stats.signflip_exact([1, 1, 1, 1, 1]) == pytest.approx(1 / 16)
    assert stats.signflip_exact([1] * 6) == pytest.approx(1 / 32)
    assert stats.signflip_exact([0, 0, 0]) == 1.0
    assert stats.signflip_exact([Fraction(1, 3), Fraction(-1, 3)]) == 1.0


def test_cost_test_agrees_with_enumeration_and_lattice():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, size=30)
    exact = stats.signflip_cost(d)
    brute = np.mean([abs((s * d).sum()) >= abs(d.sum()) - 1e-9
                     for s in rng.choice([-1, 1], size=(200_000, len(d)))])
    assert exact == pytest.approx(brute, abs=0.01)
    big = rng.normal(0.2, 1.0, size=50)  # beyond EXACT_MAX_TASKS: the $0.0001 lattice
    assert 0 <= stats.signflip_cost(big) <= 1


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def comparisons():
    e = data.end_to_end()
    for bench in ("swe", "tb2", "tb4"):
        sub = e[e.benchmark == bench]
        for m in data.MODELS:
            s = sub[sub.model == m]
            rate = {h: {t: Fraction(int(g.score.sum()), len(g)) for t, g in s[s.harness == h].groupby("task")}
                    for h in data.MAIN_HARNESSES}
            cs = s[data.has_cost(s)]
            cost = {h: cs[cs.harness == h].groupby("task").cost_usd.mean().to_dict() for h in data.MAIN_HARNESSES}
            for a, b in data.PAIRS:
                yield bench, stats.success_gap(rate[a], rate[b], (bench, m, a, b)), \
                    stats.cost_ratio(cost[a], cost[b], (bench, m, a, b))


@pytest.mark.skipif(not (data.DATA / "runs.parquet").exists(), reason="release not downloaded (python fetch.py)")
def test_headline_counts_of_section_4():
    rows = list(comparisons())
    assert len(rows) == 72
    similar = [g for _, g, _ in rows if g.similar()]
    assert len(similar) == 36  # Introduction: "In 36 of 72 comparisons, success rates are similar"
    ratios = [max(c.ratio, 1 / c.ratio) for _, g, c in rows if g.similar()]
    # "yet costs differ by up to 5.1x (median 1.33x)"
    assert round(float(np.median(ratios)), 2) == 1.33 and round(max(ratios), 1) == 5.1
    # Section 4: "cost gaps are statistically detectable ... in 51 of 72 comparisons (37 after Holm correction),
    # compared with only 2 of 72 for success-rate gaps"
    assert sum(g.detectable for _, g, _ in rows) == 2
    assert sum(c.detectable for _, _, c in rows) == 51
    holm_cost = sum(sum(p < 0.05 for p in stats.holm([c.p for b2, _, c in rows if b2 == b]))
                    for b in ("swe", "tb2", "tb4"))
    assert holm_cost == 37
