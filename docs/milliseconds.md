# Integer millisecond propagation

Import `ms` explicitly. Times, duration increments, event bounds and results in this interface are signed 64-bit milliseconds. The default bucket width is 1000 ms. Any positive integral width up to the signed limit is supported. A window is independent of that choice. `EventTimestamp.window(release_ms)` sets an inclusive one-hour window starting at release. Pass a different `horizon_ms` or explicit earliest, latest and actual times for other ranges.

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

- Top-level 1.x types remain in seconds. Convert the shared graph with `ms.PropagationContext.from_seconds(context)` and rebuild the registry explicitly. Use `ms.from_seconds` for absolute empirical delays. Submillisecond inputs are rejected. Dimensionless factors, shape and scale keep their meanings.
- Use whole grid multiples for all timestamps, minimal durations and absolute empirical delays. Integer addition checks for overflow before clipping. Continuous family parameters are evaluated during law construction only. Both backends consume the same rounded discrete law. Use the seconds engine when a continuous Monte Carlo reference is required.
- The default `quantization="floor"` floors each stochastic extra delay. For constant factors, exponential and gamma distributions, `quantization="linear"` splits mass between adjacent ticks to preserve the first moment up to numerical precision and count rounding. This can add variance and place mass one grid point beyond the continuous cutoff. Continuous interval formulas incorporate the projection work from [PR 98](https://github.com/WonJayne/mc_dagprop/pull/98).
- Analytic propagation combines incoming marginals independently in supplied predecessor order. Shared stochastic ancestry can introduce model error. Monte Carlo reuses each realized activity. Latest times are sample metadata. The analytic engine uses the existing TRUNCATE, REMOVE and REDISTRIBUTE policies, defaulting to TRUNCATE on each side. Call `analytic.validate_equivalence_domain()` to check independent branches and nonbinding bounds on the quantized law.
- Grid width and horizon control cost independently. One hour has 3,600,000 intervals at 1 ms and 3,600,001 support points with both endpoints. Empirical gaps stay sparse.

## Integer mass contract

A unit distribution has exactly `UNIT = 2**64 - 1` counts. Construct from counts with `DiscretePMF(values, weights, step_ms)`, or normalize relative weights with `DiscretePMF.empirical`. Prefer integer inputs. Duplicates are combined before rounding. Read exact bucket counts with `pmf.counts()` or the read-only uint64 array `pmf.weights`. Convert to a probability only for reporting by dividing a count by UNIT.

Products are accumulated before division. The maximum counts ties once via p(X=t)F_Y(t) + p(Y=t)F_X(t-). The target mass is the nearest integer to the product of input masses divided by UNIT. Leftover counts go to the largest remainders, with earlier times first on ties. Each output bucket differs from its unrounded count by less than one unit per operation. Repeated rounding is not associative. Below one quantum (about 5.42e-20), individual outcomes can disappear. Continuous law generation still has finite floating-point accuracy.

Clipping conserves the incoming count exactly across retained, underflow and overflow. REMOVE preserves subdistributions even at zero. REDISTRIBUTE allocates in proportion to retained counts after truncation, falling back to the corresponding bound if nothing remains. Conditional convolution normalizes the accepted product before any quantization.

## Storage and runtime

Dense grids use a Python range for support and immutable uint64 counts. A complete inclusive hour at step_ms=1 takes 28,800,008 bytes for its weights. Construct it with `DiscretePMF.dense(origin_ms, counts, step_ms=1)` and register an extra-delay law with `registry.add_pmf(activity_type, law)`. Exact shifts share the buffer. The plan caches equivalent activity laws by type and base duration. Disjoint or irregular supports keep explicit times. Dense convolution uses full 128-bit products and deterministic remainder selection. It is still quadratic for two wide dense supports. The native sampler draws uniformly over integer counts and caches cumulative weights. Seeds reproduce runs within this backend. They do not couple draws to the seconds backend.

Run `python scripts/benchmark_ms.py` in an installed checkout. On a local Windows x64 CPython 3.12 build, the 40-event synthetic chain at 1000 ms took 0.394 s in the reference implementation and 0.00171 s in the optimized implementation (median of three runs, construction excluded). At 250 ms those figures were 2.546 and 0.0169 s. The two-event 1 ms case only measures a shift from a deterministic root. These timings do not predict the cost of wide convolutions, sparse networks or different platforms.
