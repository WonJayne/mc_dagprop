"""Offline diagnostics for fixed DAGs with lower TRUNCATE and upper REMOVE.

No solver policy changes. Use compiled supports for proofs and matched scenario
columns for error measurement. Indices always refer to the supplied context.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from mc_dagprop import ms
from mc_dagprop.ms._presolve import _State, _support

type Vector = NDArray[np.float64]
type Samples = NDArray[np.signedinteger]


def _check(model: ms.AnalyticPropagator) -> None:
    if model.underflow_rule is not ms.UnderflowRule.TRUNCATE or model.overflow_rule is not ms.OverflowRule.REMOVE:
        raise ValueError("diagnostics require lower TRUNCATE and upper REMOVE")


def _indices(bits: int) -> tuple[int, ...]:
    result: list[int] = []
    while bits:
        bit = bits & -bits
        result.append(bit.bit_length() - 1)
        bits ^= bit
    return tuple(result)


@dataclass(frozen=True)
class Structure:
    """Per-merge dependency witnesses and conservative common-prefix test."""

    target: int
    predecessors: tuple[int, ...]
    shared_time: tuple[int, ...]
    shared_survival: tuple[int, ...]
    time_survival: tuple[int, ...]
    shared_cutoffs: tuple[int, ...]
    frontier: tuple[int, ...]
    arm_releases: tuple[int, ...]
    arm_cutoffs: tuple[int, ...]
    nested_merges: tuple[int, ...]
    target_release: bool
    target_cutoff: bool
    factorization: str


def _overlaps(arms: list[tuple[int, int, int]]) -> tuple[int, int, int, int]:
    time = survival = cross = cutoffs = 0
    for (a, x, i), (b, y, j) in combinations(arms, 2):
        time |= a & b
        survival |= x & y
        cross |= (a & y) | (b & x)
        cutoffs |= i & j
    return time, survival, cross, cutoffs


def classify(model: ms.AnalyticPropagator) -> list[Structure]:
    """Find overlapping inputs and test for one common shift on every path.

    A shared ancestor with several exits can feed a branch below a later
    fork. Require one boundary event and no independent external path.
    Even then, intervening clipping or dependent submerges block certification.
    """
    _check(model)
    plan = model._plan
    incoming = model._incoming
    dominated = set(model.presolve_report.dominated_activities)
    flagged = {d.target for d in model.presolve_report.diamonds}
    limits = {law: _support(law) for law in dict.fromkeys(plan.increments)}
    states: dict[int, _State] = {}
    ancestors: dict[int, int] = {}
    losses: dict[int, int] = {}
    releases = cutoffs = merges = roots = 0
    records: list[Structure] = []
    for t in plan.context.order:
        preds = incoming[t]
        ts = plan.context.events[t].timestamp
        ancestors[t] = 1 << t
        if not preds:
            states[t] = _State(ts.earliest, ts.earliest)
            losses[t] = 0
            roots |= 1 << t
            continue
        low, high = [], []
        arms: list[tuple[int, int, int]] = []
        timing = survival = losses[t] = 0
        for s, e in preds:
            ancestors[t] |= ancestors[s]
            lo, hi = limits[plan.increments[e]]
            low.append(states[s].low + lo)
            high.append(states[s].high + hi)
            mask = states[s].timing | (1 << e if hi != lo else 0)
            if e in dominated:
                mask = 0
            timing |= mask
            survival |= states[s].survival
            losses[t] |= losses[s]
            arms.append((mask, states[s].survival, losses[s]))
        minimum, maximum = max(low), max(high)
        release = minimum < ts.earliest
        remove = maximum > ts.latest
        if release:
            releases |= 1 << t
        if remove:
            cutoffs |= 1 << t
            losses[t] |= 1 << t
            survival |= timing
        lo = min(ts.latest, max(ts.earliest, minimum))
        hi = min(ts.latest, max(ts.earliest, maximum))
        if lo == hi and not remove:
            arms = [(0, s, c) for _, s, c in arms]
        states[t] = _State(lo, hi, 0 if lo == hi else timing, survival, losses[t] == 0)
        if len(preds) < 2:
            continue
        merges |= 1 << t
        shared, alive, cross, common_losses = _overlaps(arms)
        if t not in flagged:
            continue
        if not (shared or alive or cross):
            raise ValueError("reported witness inconsistent with support analysis")
        # Walk backwards from each arm to the first common events. A root
        # outside their ancestry supplies an additional, unshifted input.
        common = 0
        for (a, _), (b, _) in combinations(preds, 2):
            common |= ancestors[a] & ancestors[b]
        inside = ancestors[t] & ~common & ~(1 << t)
        frontier = {s for v in (*_indices(inside), t) for s, _ in incoming[v] if (1 << s) & common}
        nested = inside & merges
        if len(frontier) != 1:
            verdict = "multiple shared exits"
        elif inside & roots:
            verdict = "external input"
        elif inside & (releases | cutoffs):
            verdict = "intermediate bounds"
        elif any(v in flagged for v in _indices(nested)):
            verdict = "dependent submerge"
        else:
            verdict = "additive prefix"
        records.append(
            Structure(
                t,
                tuple(s for s, _ in preds),
                _indices(shared),
                _indices(alive),
                _indices(cross),
                _indices(common_losses),
                tuple(sorted(frontier)),
                _indices(inside & releases),
                _indices(inside & cutoffs),
                _indices(nested),
                release,
                remove,
                verdict,
            )
        )
    return records


def _cdf(values: Samples, keep: NDArray[np.bool_], origin: int, step: int, width: int) -> Vector:
    """F(t) includes survival and folds all early arrivals into release."""
    ticks = np.maximum((values[keep].astype(np.int64, copy=False) - origin) // step, 0)
    counts = np.bincount(ticks[ticks < width], minlength=width)
    return counts.cumsum() / len(values)


def _integer_cdf(pmf: ms.DiscretePMF, origin: int, width: int) -> Vector:
    result = np.zeros(width, dtype=np.uint64)
    active = np.flatnonzero(pmf.weights)
    ticks = np.fromiter(((pmf.values[i] - origin) // pmf.step_ms for i in active), dtype=np.int64)
    result[ticks] = pmf.weights[active]
    return result.cumsum(dtype=np.uint64).astype(float) / ms.UNIT


def _shifts(law: ms.DiscretePMF, source: int, target: int) -> list[tuple[int, float]]:
    return [
        ((target - source - law.values[i]) // law.step_ms, int(law.weights[i]) / ms.UNIT)
        for i in np.flatnonzero(law.weights)
    ]


def _transport(values: Vector, shifts: list[tuple[int, float]], width: int) -> Vector:
    """Linear CDF transport. Beyond the parent window, only retained mass remains."""
    result = np.zeros(width)
    for offset, prob in shifts:
        start = max(0, -offset)
        end = min(width, len(values) - offset)
        if end > start:
            result[start:end] += prob * values[start + offset : end + offset]
        if end < width:
            result[max(0, end) :] += prob * values[-1]
    return result


def _pullback(weights: Vector, shifts: list[tuple[int, float]], dest: Vector) -> None:
    """Accumulate the transpose of transport for all evaluation metrics."""
    for offset, prob in shifts:
        start = max(0, -offset)
        end = min(weights.shape[1], dest.shape[1] - offset)
        if end > start:
            dest[:, start + offset : end + offset] += prob * weights[:, start:end]
        if end < weights.shape[1]:
            dest[:, -1] += prob * weights[:, max(0, end) :].sum(axis=1)


def _products(analytic: list[Vector], sample: list[Vector]) -> list[Vector]:
    """Average forward and reverse telescoping. Exact for any fan-in, symmetric for two."""
    left = np.ones_like(sample[0])
    right = np.ones_like(sample[0])
    pairs = []
    for a, b in zip(analytic, sample, strict=True):
        pairs.append((left, right))
        left = left * a
        right = right * b
    left = np.ones_like(left)
    right = np.ones_like(right)
    result = []
    for i in reversed(range(len(pairs))):
        x, y = pairs[i]
        result.append(0.5 * (x * right + y * left))
        left *= analytic[i]
        right *= sample[i]
    return result[::-1]


def _moment(cdf: Vector, seconds: float) -> float:
    """Unnormalized delay moment E[delay * alive] in seconds."""
    return float((cdf[-1] - cdf[:-1]).sum() * seconds)


def _conditional(cdf: Vector, seconds: float) -> float | None:
    return float(_moment(cdf, seconds) / cdf[-1]) if cdf[-1] > 0 else None


def _replay(model: ms.AnalyticPropagator, times: Samples, durations: Samples) -> NDArray[np.bool_]:
    plan = model._plan
    if (
        times.ndim != 2
        or not times.shape[1]
        or len(times) != len(plan.context.events)
        or durations.shape != (len(plan.increments), times.shape[1])
    ):
        raise ValueError("expected event and activity arrays with the same nonzero scenario count")
    if any(a.dtype.kind != "i" for a in (times, durations)):
        raise TypeError("expected signed integer samples")
    if any(np.any(row % plan.step_ms) for array in (times, durations) for row in array):
        raise ValueError("scenario times and durations must be on the model grid")
    alive = np.ones(times.shape, dtype=bool)
    for t in plan.context.order:
        ts = plan.context.events[t].timestamp
        for reduced, preds in enumerate((plan.incoming[t], model._incoming[t])):
            clock = np.full(times.shape[1], ts.earliest, dtype=np.int64)
            keep = np.ones_like(alive[t])
            for s, e in preds:
                keep &= alive[s]
                np.maximum(clock, np.add(times[s], durations[e], dtype=np.int64), out=clock)
            # The reduction guarantees times only on surviving paths.
            if np.any((clock != times[t]) & (keep if reduced else True)):
                raise ValueError(f"scenario mismatch at {t}")
            keep &= clock <= ts.latest
            if not reduced:
                alive[t] = keep
            elif not np.array_equal(keep, alive[t]):
                raise ValueError(f"survival mismatch at {t}")
    return alive


METRICS = ("survival", "survival_mae", "moment_s", "moment_mae_s")


def attribute(
    model: ms.AnalyticPropagator,
    times: Samples,
    durations: Samples,
    targets: Sequence[int],
    results: Sequence[ms.SimulatedEvent] | None = None,
) -> list[dict[str, float | int | None]]:
    """Decompose analytical minus paired empirical discrepancies by event.

    Use matched realized times and durations in ms, one scenario per column.
    The optional cached results must be from this model. Dense CDFs are
    built locally. Reverse weights are live until the last consumer.
    Intended for offline use with manageable window widths in ticks.
    """
    _check(model)
    plan = model._plan
    order = plan.context.order
    selected = set(targets)
    if not selected or len(selected) != len(targets) or not selected.issubset(order):
        raise ValueError("select distinct event indices")
    alive = _replay(model, times, durations)
    results = model.run() if results is None else results
    step = plan.step_ms
    seconds = step / 1000
    origins = [event.timestamp.earliest for event in plan.context.events]
    widths = [(event.timestamp.latest - origins[i]) // step + 1 for i, event in enumerate(plan.context.events)]
    if len(results) != len(order):
        raise ValueError("expected an analytical result for each event")

    def observed(t: int) -> Vector:
        return _cdf(times[t], alive[t], origins[t], step, widths[t])

    def predicted(t: int) -> Vector:
        return _integer_cdf(results[t].pmf, origins[t], widths[t])

    adjoints: dict[int, Vector] = {}
    rows: list[dict[str, float | int | None]] = []
    for t in reversed(order):
        preds = model._incoming[t]
        a, m = predicted(t), observed(t)
        weights = adjoints.pop(t, np.zeros((len(METRICS), widths[t])))
        delta = a - m
        moment = _moment(delta, seconds)
        if t in selected:
            scale = 1 / len(selected)
            weights[0, -1] += scale
            weights[1, -1] += np.sign(delta[-1]) * scale
            for i, v in ((2, scale), (3, np.sign(moment) * scale)):
                weights[i, :-1] -= v * seconds
                weights[i, -1] += v * seconds * (widths[t] - 1)
        row: dict[str, float | int | None] = {
            "event": t,
            "selected": int(t in selected),
            "mc_survival": float(m[-1]),
            "analytic_survival": float(a[-1]),
            "mc_conditional_s": _conditional(m, seconds),
            "analytic_conditional_s": _conditional(a, seconds),
            "survival_gap": float(delta[-1]),
            "moment_gap_s": moment,
        }
        rows.append(row)
        if not preds:
            if np.any(delta):
                raise ValueError("root distribution mismatch")
            continue
        kernels = [_shifts(plan.increments[e], origins[s], origins[t]) for s, e in preds]
        branches = [_transport(predicted(s), k, widths[t]) for (s, _), k in zip(preds, kernels, strict=True)]
        draws = [
            _cdf(np.add(times[s], durations[e], dtype=np.int64), alive[s], origins[t], step, widths[t])
            for s, e in preds
        ]
        paired_before = float(np.logical_and.reduce([alive[s] for s, _ in preds]).mean())
        product_before = float(np.prod([alive[s].mean() for s, _ in preds]))
        independent = np.prod(draws, axis=0)
        local = independent - m
        marginal = np.zeros_like(local)
        arithmetic = a - independent
        for (s, _), kernel, h, b, w in zip(preds, kernels, draws, branches, _products(branches, draws), strict=True):
            marginal += w * (_transport(observed(s), kernel, widths[t]) - h)
            arithmetic -= w * (b - h)
            if s not in adjoints:
                adjoints[s] = np.zeros((len(METRICS), widths[s]))
            _pullback(weights * w, kernel, adjoints[s])
        paired_mean, independent_mean = _conditional(m, seconds), _conditional(independent, seconds)
        row.update(
            incoming_survival_gap=product_before - paired_before,
            paired_overflow=paired_before - float(m[-1]),
            independent_overflow=product_before - float(independent[-1]),
            local_survival=float(local[-1]),
            local_max_cdf=float(np.abs(local).max()),
            local_conditional_s=(
                None if paired_mean is None or independent_mean is None else independent_mean - paired_mean
            ),
        )
        # Split the local CDF defect into retained mass and conditional
        # shape. With one distribution empty the entire defect is mass.
        retention = local
        if m[-1] and independent[-1]:
            retention = local[-1] * 0.5 * (m / m[-1] + independent / independent[-1])
        for label, term in (
            ("merge", local),
            ("retention", retention),
            ("shape", local - retention),
            ("sampling", marginal),
            ("numeric", arithmetic),
        ):
            for metric, value in zip(METRICS, (weights * term).sum(axis=1), strict=True):
                row[f"{label}_{metric}"] = float(value)
    return rows[::-1]
