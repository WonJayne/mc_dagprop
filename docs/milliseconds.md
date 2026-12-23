# Integer millisecond propagation

Import `ms` explicitly. Timestamps, durations, event bounds, realized times and bucket widths are checked signed 64-bit integer milliseconds. Quantiles are integer ticks. Conditional means are exact fractions of a millisecond. Both statistics return `None` for an empty distribution. The default bucket width is 1000 ms. Any positive integral width up to the signed limit is supported. A window is independent of that choice. `EventTimestamp.window(release_ms)` sets an inclusive one-hour window starting at release. Pass a different `horizon_ms` or explicit earliest, latest and actual times for other ranges.

```python
from mc_dagprop import ms

context = ms.PropagationContext(
    events=[ms.Event("A", ms.EventTimestamp.window(0)),
            ms.Event("B", ms.EventTimestamp.window(60_000))],
    activities={(0, 1): ms.Activity(idx=0, minimal_duration=60_000, activity_type=1)},
    precedence_list=[(1, [(0, 0)])],
)
registry = ms.DelayFamilyRegistry()
registry.add_empirical(1, values=[0, 1, 3_600_000], weights=[7, 2, 1])
analytic = ms.AnalyticPropagator.from_context(context, registry, step_ms=1)
analytic.validate_equivalence_domain()
arrival = analytic.run()[1].pmf
assert tuple(arrival.values) == (60_000, 60_001, 3_660_000)
assert arrival.total_mass == ms.UNIT
sampled = ms.MonteCarloPropagator.from_context(context, registry, step_ms=1)
assert sampled.run(42).realized[1] in arrival.values
```

## Migration and scope

- The 1.x package-root constructors are retired. An old import fails instead of reinterpreting the same integer as a different duration. Convert an existing 1.x context with `ms.PropagationContext.from_seconds(context)` and rebuild the registry explicitly. Use `ms.from_seconds` for absolute empirical delays. Submillisecond inputs are rejected. Dimensionless factors, shape and scale keep their meanings.
- Use whole grid multiples for all timestamps, minimal durations and absolute empirical delays. Integer addition checks for overflow before clipping. Continuous family parameters are evaluated during law construction only. Both backends consume the same rounded discrete law. A continuous Monte Carlo reference requires an independent model or a separate 1.x installation.
- The default `quantization="floor"` floors each stochastic extra delay. For constant factors, exponential and gamma distributions, `quantization="linear"` splits mass between adjacent ticks to preserve the first moment up to numerical precision and count rounding. This can add variance and place mass one grid point beyond the continuous cutoff. Continuous interval formulas incorporate the projection work from [PR 98](https://github.com/WonJayne/mc_dagprop/pull/98).
- Monte Carlo reuses each realized activity, enforces event releases and treats latest times as metadata. The analytic engine supports TRUNCATE, REMOVE and REDISTRIBUTE, defaulting to TRUNCATE on each side. Call `analytic.validate_equivalence_domain()` for the stricter comparison that also requires nonbinding bounds on the quantized law.
- Grid width and horizon control cost independently. One hour has 3,600,000 intervals at 1 ms and 3,600,001 support points with both endpoints. Empirical gaps stay sparse.

## Analytic presolve and shared randomness

`ms.AnalyticPropagator.from_context` runs two passes by default. Weighted transitive reduction drops a fixed-duration edge when another path from the same source guarantees at least its lag on every surviving realization. It checks positive counts in the compiled laws. For example, a 60 s edge is redundant if an alternative path guarantees 19.790 s followed by 60 s and no intermediate cap weakens that guarantee. A binding upper TRUNCATE can weaken a path. Presolve skips paths through potentially binding REDISTRIBUTE operations. Set `reduce_transitive=False` to disable this pass.

With REMOVE, every retained path still requires its source to survive. Removing a dominated copy preserves that requirement and avoids multiplying the same upstream survival probability twice. Losses are recorded where clipping occurs. The original context, Monte Carlo draw order and cause indices stay unchanged.

Support analysis bounds each branch by its earliest and latest possible arrival on survivors. It ignores timing dependencies absorbed by a release or cap. An input which cannot beat the guaranteed maximum is dominated, including ties. Presolve keeps one witness and only deletes a dominated branch if survival is guaranteed and checked addition is safe. With REMOVE, a fixed time may still carry random survival. With lower TRUNCATE the release also supplies a guaranteed floor. A release under REMOVE or REDISTRIBUTE cannot supply that floor.

Set `use_support_bounds=False` for weighted reduction alone. Set both switches to false for the original graph and structural ancestry check. See the [architecture description](architecture.md) for the reasoning and railway integration boundary.

After both passes, construction raises `ms.StochasticDiamondError` if incoming branches still share a relevant random activity. Inspect `exc.report` on the exception. The check is conservative. To explicitly accept the independence approximation for an exploratory run, use

```python
model = ms.AnalyticPropagator.from_context(
    context, registry, step_ms=1, allow_stochastic_diamonds=True
)
report = model.presolve_report
for witness in report.diamonds:
    print(witness.target, witness.predecessors, witness.shared_activity)
```

If any remain, construction emits one `ms.StochasticDiamondWarning`. The report contains one witness per affected merge and `removed_activities` lists all dropped activity indices. `dominated_activities` lists timing dominance certificates from support analysis, including any inputs retained for survival or checked arithmetic. `absorbed_events` lists varying incoming time intervals that collapse to one time bound. This does not guarantee any survivors. All indices refer to the input graph. The engine combines retained marginals independently in supplied order. Both arrival times and retained mass can be biased. Explicit acceptance leaves `validate_equivalence_domain()` strict.

## Integer mass contract

A unit distribution has exactly `UNIT = 2**64 - 1` counts. Construct from counts with `DiscretePMF(values, weights, step_ms)`, or normalize relative weights with `DiscretePMF.empirical`. Prefer integer inputs. Duplicates are combined before rounding. Read exact bucket counts with `pmf.counts()` or the read-only uint64 array `pmf.weights`. Convert to a probability only for reporting by dividing a count by UNIT.

Products are accumulated before division. The maximum counts ties once via p(X=t)F_Y(t) + p(Y=t)F_X(t-). The target mass is the nearest integer to the product of input masses divided by UNIT. Leftover counts go to the largest remainders, with earlier times first on ties. Each output bucket differs from its unrounded count by less than one unit per operation. Repeated rounding is not associative. Below one quantum (about 5.42e-20), individual outcomes can disappear. Continuous law generation still has finite floating-point accuracy.

Clipping conserves the incoming count exactly across retained, underflow and overflow. REMOVE preserves subdistributions even at zero. REDISTRIBUTE allocates in proportion to retained counts after truncation, falling back to the corresponding bound if nothing remains. Conditional convolution normalizes the accepted product before any quantization.

## Storage and runtime

Dense grids use a Python range for support and immutable uint64 counts. Read `pmf.values` as a sorted sequence of integer milliseconds. Depending on storage it can be a range, a tuple or a read-only memoryview over packed int64 timestamps. Use `tuple(pmf.values)` for an explicit copy. The native extension must be rebuilt when upgrading a source checkout. A complete inclusive hour at step_ms=1 takes 28,800,008 bytes for its weights. Construct it with `DiscretePMF.dense(origin_ms, counts, step_ms=1)` and register an extra-delay law with `registry.add_pmf(activity_type, law)`. Exact shifts share the buffer. The plan caches equivalent activity laws by type and base duration. Disjoint or irregular supports keep explicit times. Dense and sparse products share 128-bit accumulation and deterministic remainder selection. It is still quadratic for two wide dense supports. The native sampler draws uniformly over integer counts and caches cumulative weights. Seeds reproduce runs within this backend. They do not couple draws to the seconds backend.

### Analytical execution and statistics

`AnalyticPropagator.from_context` validates the grid, constructs the laws and applies presolve before compiling a serial C++ plan. Reuse the model for repeated runs with the same inputs. Rebuild it when the graph, distributions, grid or policies change.

| Call | Output | Retention |
|---|---|---|
| `model.run()` | Tuple of all simulated events by original index | All returned distributions |
| `model.run_selected(indices)` | Tuple of requested simulated events in request order | Selected results plus live intermediates |
| `model.evaluate(indices, metric)` | Tuple of metric return values in request order | Metric results plus live intermediates |

Indices are integers in the original context. Every mode processes the complete graph, including checks outside the selection. Duplicate indices reuse the same result. A callback receives the index and immutable clipped event once per distinct request, in topological order. An exception stops the traversal. Use a side-effect-free metric when partial callback effects would be undesirable. A metric retaining the PMF also retains its storage.

```python
from fractions import Fraction

from mc_dagprop import ms


def arrival(index: int, event: ms.SimulatedEvent) -> tuple[int, Fraction | None, int | None]:
    pmf = event.pmf
    return pmf.total_mass, pmf.conditional_mean_ms(), pmf.conditional_quantile_ms(Fraction(19, 20))


# Given an analytical model and original arrival indices
statistics = model.evaluate(arrival_indices, arrival)
```

The mean is an exact rational timestamp in milliseconds. Subtract the event release to report delay. Quantiles return the first tick whose cumulative surviving count reaches the requested fraction in (0, 1]. Both conditional statistics return `None` when no mass survives. `pmf.mass_before(t)` counts strictly earlier survivors and `inclusive=True` includes ties. For a strict late threshold, subtract the inclusive count from `total_mass`. These operations read physical blocks, including any interior zeros. No conditional operation changes the PMF.

For an equally weighted pool of events, sum the unnormalized counts at matching delay ticks, then divide by total surviving counts. Use arbitrary-precision integers or checked wide accumulators across events. A uint64 accumulator can overflow on the second event. Averaging conditional means with equal weights is only equivalent when survival is the same for all inputs.

### Occupied intervals in dense products

The dense logical grid is a range. Its physical representation is an offset and an immutable block of uint64 counts from the first positive tick to the last. Interior zeros remain in place. An empty distribution has an empty block and retains its logical grid. The native kernel validates both inputs and allocates wide accumulators only within the possible output interval. It trims the exterior zeros again after rounding.

Use `pmf.values` and `pmf.weights` for the complete logical histogram. Reading `weights` or calling `counts()` expands any implicit zeros on demand. The expanded array is read-only and is not cached. Use `pmf.stored_values` with `pmf.stored_weights` to iterate the physical block without expansion. The latter pair also works for sparse histograms, where it covers the explicit atoms. Never mix a logical timestamp sequence with a physical count array.

For example, `DiscretePMF.dense(-2, [0, 0, 3, 0, 1, 0], 1)` has logical ticks −2 through 3. It stores counts [3, 0, 1] at ticks 0 through 2. A shift shares those counts. Clipping away implicit zeros changes only the logical range and offset. Removing a positive tick reports its exact count as local loss. Signed overflow checks still apply to the logical endpoints.

For sums, add the two first ticks and the two last ticks. For maxima, take the later first tick and the later last tick. Initialize each cumulative count with the mass strictly before the first possible maximum. This includes all surviving mass of an earlier, disjoint arm. After `REMOVE` that mass can be less than `UNIT`. An entirely removed input produces a zero product on the full grid.

The product target uses the original totals. Excluded bins have zero remainders and cannot receive a rounding award. Translating every remaining index equally preserves the earlier-timestamp tie break. No positive count is excluded, even at one quantum. Dense product input validation and retained count storage scale with the physical blocks. Explicit full-grid exports and direct mixed sparse products can still materialize the logical range.

### Sparse execution policy

Direct `convolve` and `maximum` calls retain their structural support, including zero counts. Inside an analytical run, sparse products can omit exact zeros after integer rounding. There is no positive probability threshold. If a later addition might exceed the time range, the plan disables this compaction to preserve checked overflow. Compare results by positive time/count pairs, total mass and each local loss. Avoid relying on a particular number of zero bins.

Sparse convolution merges sorted shifted supports. Sparse maximum walks the ordered union once. For a dense input and a shorter gapped increment, native traversal accumulates nonzero shifts directly. The Python reference can pad just the increment and skip zero shifts. For intermediate products a dense span costs one count per tick, while packed sparse storage costs one time and one count per atom. The engine chooses dense storage when it fits that payload budget. Sparse clipping finds the window by binary search, sums the discarded counts and inserts a bound only when needed for truncation. Redistribution and empty windows retain their existing fallback.

### Reproducible checks

Run `python scripts/benchmark_ms.py` in an installed checkout. Its empirical chain uses the same five delay atoms at four widths and reports stored bins separately from runtime. The chain has no competing release offsets. An irregular network can produce much larger support as differently shifted branches meet. In the earlier dense-kernel benchmark on Windows x64 CPython 3.12, the 40-event synthetic chain at 1000 ms took 0.394 s in the reference implementation and 0.00171 s in the optimized implementation (median of three runs, construction excluded). At 250 ms those figures were 2.546 and 0.0169 s. The two-event exponential 1 ms case only measures a shift from a deterministic root. These timings do not predict the cost of wide convolutions, sparse networks or different platforms.
