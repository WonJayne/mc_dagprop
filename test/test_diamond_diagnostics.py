"""Exact finite-population checks for the offline diamond audit."""

import json

import numpy as np
import pytest
from scripts.diamond_diagnostics import METRICS, attribute, classify

from mc_dagprop import ms


def _example(cut: int | None = None, fan_in: int = 2, release: bool = False) -> ms.AnalyticPropagator:
    # The common activity takes 0 or 10 ms with probabilities 4/5 and 1/5.
    last = fan_in + 3
    events = [ms.Event(str(i), ms.EventTimestamp.window(0, 0 if i == cut else 10)) for i in range(last + 1)]
    if release:
        events[2] = ms.Event("2", ms.EventTimestamp.window(1, 9))
    edges = [(0, 1)]
    for i in range(2, last - 1):
        edges.extend([(1, i), (i, last - 1)])
    edges.append((last - 1, last))
    activities = {edge: ms.Activity(i, 0, int(i == 0)) for i, edge in enumerate(edges)}
    pred: dict[int, list[tuple[int, int]]] = {}
    for i, (s, t) in enumerate(edges):
        pred.setdefault(t, []).append((s, i))
    ctx = ms.PropagationContext(events, activities, pred.items())
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 10], [4, 1])
    with pytest.warns(ms.StochasticDiamondWarning):
        return ms.AnalyticPropagator.from_context(
            ctx, reg, step_ms=1, overflow_rule=ms.OverflowRule.REMOVE, allow_stochastic_diamonds=True
        )


def test_json_pairs_retain_the_witness_and_are_frozen() -> None:
    pairs = json.loads("[[2, [[0, 0], [1, 1]]]]")
    ctx = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(3)],
        {(0, 2): ms.Activity(0, 10, 0), (1, 2): ms.Activity(1, 10, 0)},
        pairs,
    )
    pairs[0][1][0][0] = 1
    assert ctx.precedence_list == ((2, ((0, 0), (1, 1))),)
    plan = ms.AnalyticPropagator.from_context(ctx, ms.DelayFamilyRegistry(), step_ms=1)
    assert plan.presolve_report.removed_activities == (1,)
    assert plan.run()[2].pmf.values[0] == 10


@pytest.mark.parametrize("cut", [None, 1, 4, 5])
def test_common_shift_loss_and_downstream_attribution(cut: int | None) -> None:
    model = _example(cut)
    (record,) = classify(model)
    assert record.frontier == (1,)
    assert record.factorization == "additive prefix"
    if cut == 1:
        assert record.shared_survival == (0,)
        assert record.shared_cutoffs == (1,)
        assert not record.shared_time
    else:
        assert record.shared_time == (0,)
    draws = np.array([[0, 0, 0, 0, 10]], dtype=np.int64)
    durations = np.zeros((6, 5), dtype=np.int64)
    durations[0] = draws[0]
    times = np.repeat(draws, 6, axis=0)
    times[0] = 0
    rows = attribute(model, times, durations, [5])
    merge = rows[4]
    # The paired mass at 0 is 0.8, the product gives 0.64. The same
    # discrepancy becomes a survival loss wherever the cap first binds.
    assert merge["local_max_cdf"] == pytest.approx(0.16)
    assert merge["incoming_survival_gap"] == pytest.approx(-0.16 if cut == 1 else 0)
    assert merge["independent_overflow"] == pytest.approx(0.36 if cut == 4 else 0)
    assert merge["merge_survival"] == pytest.approx(0 if cut is None else -0.16)
    assert merge["merge_moment_s"] == pytest.approx(0.0016 if cut is None else 0)
    assert merge["shape_survival"] == pytest.approx(-0.16 if cut == 5 else 0)
    assert merge["retention_survival"] == pytest.approx(-0.16 if cut in (1, 4) else 0)
    for metric in METRICS:
        assert merge["sampling_" + metric] == pytest.approx(0)
        assert merge["numeric_" + metric] == pytest.approx(0)


def test_intermediate_release_blocks_the_additive_certificate() -> None:
    (record,) = classify(_example(release=True))
    assert record.arm_releases == (2,)
    assert record.factorization == "intermediate bounds"


def test_three_arms_and_several_targets() -> None:
    model = _example(fan_in=3)
    durations = np.zeros((8, 5), dtype=np.int64)
    durations[0, -1] = 10
    times = np.zeros((7, 5), dtype=np.int64)
    times[1:, -1] = 10
    rows = attribute(model, times, durations, [1, 5, 6])
    assert rows[5]["merge_moment_s"] == pytest.approx((0.8 - 0.8**3) * 0.010 * 2 / 3)
    assert rows[5]["merge_moment_mae_s"] == pytest.approx(rows[5]["merge_moment_s"])
    times[1, -1] = 0
    with pytest.raises(ValueError, match="scenario mismatch"):
        _ = attribute(model, times, durations, [5])


def test_multiple_shared_exits_block_an_invalid_factorization() -> None:
    edges = [(0, 1), (1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)]
    ctx = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(6)],
        {edge: ms.Activity(i, 0, 1) for i, edge in enumerate(edges)},
        [(1, [(0, 0)]), (2, [(1, 1)]), (3, [(1, 2), (2, 3)]), (4, [(2, 4)]), (5, [(3, 5), (4, 6)])],
    )
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 1], [1, 1])
    with pytest.warns(ms.StochasticDiamondWarning):
        model = ms.AnalyticPropagator.from_context(
            ctx, reg, step_ms=1, overflow_rule=ms.OverflowRule.REMOVE, allow_stochastic_diamonds=True
        )
    record = next(x for x in classify(model) if x.target == 5)
    assert record.frontier == (1, 2)
    assert record.factorization == "multiple shared exits"


def test_nested_defects_reconcile_with_marginal_sampling_and_clipping() -> None:
    # Two successive diamonds, stochastic arms, unequal windows and nonuniform
    # draws. The attribution must close without summing stand-alone local gaps.
    edges = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (4, 6), (5, 7), (6, 7)]
    bounds = [(0, 0), (0, 20), (0, 30), (0, 50), (0, 35), (5, 55), (0, 60), (10, 50)]
    events = [ms.Event(str(i), ms.EventTimestamp(lo, hi, lo)) for i, (lo, hi) in enumerate(bounds)]
    pred: dict[int, list[tuple[int, int]]] = {}
    for i, (s, t) in enumerate(edges):
        pred.setdefault(t, []).append((s, i))
    ctx = ms.PropagationContext(events, {p: ms.Activity(i, 0, 1) for i, p in enumerate(edges)}, pred.items())
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 10, 20], [3, 1, 1])
    with pytest.warns(ms.StochasticDiamondWarning):
        model = ms.AnalyticPropagator.from_context(
            ctx, reg, step_ms=1, overflow_rule=ms.OverflowRule.REMOVE, allow_stochastic_diamonds=True
        )
    runs = ms.MonteCarloPropagator.from_context(ctx, reg, step_ms=1).run_many(range(300))
    rows = attribute(model, np.asarray([r.realized for r in runs]).T, np.asarray([r.durations for r in runs]).T, [4, 7])
    assert len(classify(model)) == 2
    for metric in METRICS:
        key = "moment_gap_s" if "moment" in metric else "survival_gap"
        gaps = [float(r[key] or 0) for r in rows if r["selected"]]
        total = sum(abs(x) if "mae" in metric else x for x in gaps) / len(gaps)
        parts = sum(float(r.get(f"{p}_{metric}") or 0) for p in ("merge", "sampling", "numeric") for r in rows)
        assert parts == pytest.approx(total, abs=1e-12)
