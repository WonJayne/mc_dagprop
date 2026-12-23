# Millisecond and integer propagation agenda

Work in order. Preserve the existing marginal independence assumption. Keep the seconds API explicitly isolated during migration so existing callers cannot silently change units.

## Increment 1 — correctness and consistency

- Introduce checked signed 64-bit milliseconds for timestamps, absolute delays, durations, bounds and results. Use a positive integral grid width in ms, default 1000, minimum 1. Support a 3,600,000 ms operation horizon independently of bucket width. Specify alignment, overflow and per-activity projection.
- Separate continuous law evaluation from discrete propagation. Support flooring and mean-preserving projection. Keep dimensionless parameters distinct from absolute quantities.
- Store integer bucket counts with unit mass 2^64 - 1. Accumulate products at full precision. Round once per operation with deterministic largest remainders. Preserve subprobabilities, removed mass and zero-mass anchors.
- Use the direct, tie-safe maximum identity on sorted union support. Repair legacy floating-point tail cancellation. Check tiny positive bins explicitly.
- Give analytic and sampled propagation the same discrete input law and checked time arithmetic. Document compatibility, limitations and migration.
- Verify against exact examples, empirical and continuous inputs, exhaustive small DAGs, bound policies, invalid inputs, overflow, reproducibility and the existing regression suite.

## Increment 2 — performance

- Establish a reproducible baseline before optimization. Benchmark fine and coarse grids separately.
- Compact dense support to origin and step, retain sparse support, share immutable buffers for shifts and reuse repeated activity laws.
- Accelerate the dominant operations with checked native arithmetic where feasible. Validate bitwise equality against the reference. Measure memory and runtime on representative workloads, report limits and avoid unverified speed claims.
- Evaluate wide-kernel options separately where they cannot preserve exact integer results.

## Support bounds and dependence

1. Derive arrival intervals from positive counts. Prove when an input cannot affect the raw maximum and when clipping absorbs timing uncertainty. Preserve local loss accounting, shared survival dependencies and checked addition.
2. Compare strict decisions and integer outputs against exhaustive small DAGs, including both REMOVE policies, ties, caps and redistribution. Retain a weighted-only control.
3. Repeat the frozen Chur–Arosa matrix with matched discrete sampling and a survival replay. Report unresolved dependencies, accuracy, costs and resource limits.
4. Record the library boundary, Büker's conflict rules, correctness arguments and remaining risks in the [arc42 architecture description](architecture.md).

## Residual diamonds and increment 3

1. Freeze the post-presolve graph, grids, delay laws and seed blocks. Classify each flagged merge by shared timing and survival inputs, binding bounds and eligibility for a common additive prefix. Use graph structure and positive support only for proofs.
2. Quantify local errors using paired Monte Carlo scenarios and the product of the same incoming marginals. Replay REMOVE at every event. Separate survival, local losses and timing among survivors. Check a second seed block.
3. Reconcile local effects with the discrepancy at evaluated arrivals. Track propagation, interactions, sampling and any numerical residual separately. Preserve per-merge and per-arrival evidence with the private case.
4. Use the evidence to decide whether exact additive factorization warrants implementation. Require a generic proof and exhaustive tests before any rewrite. Optimize only after correctness.
5. Stop the implementation roadmap at additive factorization (dependence increment 3). Keep conditional propagation and joint-state methods as manual background in the [architecture description](architecture.md). Unresolved dependence retains the strict error and explicit warning policy.

### Decision after the audit

Both one-second profiles produced zero certified common additive prefixes. All flagged merges involved multiple shared exits and nested merges. The empirical case showed a reproducible survival deficit. Keep the increment 3 screen and require a positive generic use case before implementing a rewrite. See the [audit manual](diamond-diagnostics.md) for the attribution convention, failure modes and reference-only alternatives.

## Profiling after consolidation

1. Freeze the two presolve passes, original activity indices, warning policy and supported comparison domain. Keep the empirical graph and profiles unchanged.
2. Profile construction, presolve, propagation kernels, stored and positive support, and peak working set separately at 1,000, 250, 100 and 1 ms. Retain the 120 s and 2 GB comparison limits.
3. Target measured costs in the generic library. Require exact positive integer bucket counts, totals and local losses against the baseline and a separate reference before accepting performance gains.
4. Recheck the frozen case and document completed cells, partial runs, runtime and memory alongside the remaining limitations.

### Profiling outcome

Against baseline `73b4039`, the frozen empirical 1 ms trace stored 37.19 million bins across just 1,071 completed events. Only 7.81 million carried positive mass. The revised run stored 22.72 million bins for all 2,000 events and matched the integer reference on all four grids. The 1 ms median of three public propagation runs was 4.20 s at 424 MB peak working set on Windows x64 CPython 3.12.5. The baseline exceeded 2 GB before completion. Construction was measured separately. The same 110 unresolved merges remain. These measurements cover the bounded empirical case, with explicit approximation enabled.

## Duration-dependent bounded empirical profile

1. Freeze the 1 ms central profile, graph, one-hour REMOVE windows, two presolve passes, dependency policy and 128 targets at `1670abd`. Keep the previous fixed-delay law separate. No calibration or diamond changes.
2. Reproduce the last-use traversal and scoring in a fresh process. Check per-event integer results, local losses, presolve and all arrival metrics before interpreting timing. Cross-check the traversal against the public API on a feasible grid.
3. Separate construction, convolution, maximum, clipping, scoring and support growth. Measure peak working set and distinguish live storage from cumulative work. Compare with a coarser grid and the previous fixed-delay law.
4. Profile native arithmetic and rounding on representative operands. Test hypotheses in isolation, preserving the original kernels as reference. Require exact equivalence before crediting any improvement. Record reproducible evidence and prioritize generic work by measured cost.

### Findings on the central profile

The original 106.42 s last-use run reproduced in 99.29 s, including arrival scoring. In a separate trace, convolution took 87.86 s of 102.16 s in measured operations. Scoring took 8.15 s, maximum 4.00 s and clipping 2.15 s. Construction took a further 0.10 s including presolve. These are workload-specific observations on a shared Windows x64 host.

Duration-dependent offsets led to 1,896 dense event results. Across 2,000 events the trace counted 3.680 billion stored bins, including 1.120 billion positive bins and 2.557 billion trailing dense zeros. The earlier fixed absolute delay law had only 22.72 million stored bins. The stock and instrumented runs agreed on all event counts, timestamps, totals, local losses and the presolve report. Both grids reproduced the 128 frozen arrival rows.

The initial probe bounded dense convolution by the occupied interval while preserving logical support, checked overflow and deterministic rounding. Restoring external zeros gave identical arrays in eight paired probes. Seven were faster, with ratios ranging from 0.95× to 3.38×. The private study remains outside the repository.

### P1 and P2 — exact occupied intervals

The native kernel validates both inputs, finds the nonzero endpoints and bounds the 128-bit workspace, convolution, maximum and remainder selection by the possible product interval. Maximum includes earlier surviving mass in its initial cumulative counts. The full output grid and all clipping policies remain unchanged. See [dense products](milliseconds.md#occupied-intervals-in-dense-products).

The 1 ms central case, 100 ms control and 1 ms fixed-delay stress case matched all 6,000 baseline event fingerprints, including timestamps, structural zeros, count totals and local losses. The stress case exercised upper REMOVE at 1,061 events and produced the same 339 empty distributions. The central trace spent 41.71 s on convolution versus 87.86 s previously, and 2.78 s on maximum versus 4.00 s. These component measurements exclude verification and are separate from traversal timings.

In separate 1 ms last-use runs including scoring, the central profile took 84.05 s versus the original 106.42 s (99.29 s on a second pre-change run). Stronger disturbances took 82.64 s versus 100.41 s. The mild case took 30.65 s versus 30.01 s. These are individual measurements on a shared host. The approach still pays for validation, full output buffers and scoring.

### P3 — implicit exterior zeros

The logical range now survives independently of the dense count block. The native product returns the occupied interval after rounding. Shifts and clipping through implicit zeros share the block. Full exports still expand the original grid on demand. The sampler, presolve and compact propagation can read the stored counts and matching ticks directly.

On the central bounded 1 ms case, physical counts across all events fell from 3,679,741,959 to 1,122,551,302. A back-to-back comparison with `75e1978` took 48.18 s before and 35.51 s after, including scoring and last-use release. Peak process working set fell from 635 to 286 MB. These are single paired runs on Windows x64. The public API retains every event. The scaling study uses a separate traversal to release results after the last consumer.

All 6,000 event fingerprints across the central 1 ms case, 100 ms control and fixed 1 ms stress case matched. The old and new builds agreed on 22,500 clipping cases across all boundary policies. All three bounded 1 ms profiles reproduced the analytical arrival metrics and sampled arrivals for both 10,000-seed blocks. No change to stochastic dependence policy or integer precision.

### P4–P8 — native analytical execution

Freeze P3 as the control. Use the same bounded Chur–Arosa graph, duration-dependent laws, 1 ms grid, one-hour upper REMOVE, presolve, explicit diamond acceptance and 128 arrivals. Keep private inputs and raw traces outside the repository.

1. **P4.** Profile validation, allocation, accumulation, quotient extraction, remainder selection and packing inside the P3 extension. Check all event fingerprints before interpreting timings.
2. **P5.** Compute statistics from physical blocks. Preserve conditional arrival statistics and unconditional pooling, including empty survivors. Separate scoring from traversal.
3. **P6.** Optimize measured native bottlenecks, including reusable workspaces and short sparse increments. Compare paired runs and report regressions.
4. **P7.** Share a Python-independent integer histogram core between products and the executor. Preserve checked time, logical support, deterministic remainder ties and integer losses.
5. **P8.** Compile the presolved DAG for serial native execution behind the Python API. Support all results and last-use release for selected results. Compare against the reference traversal. Keep diagnostics in Python.

Gate performance claims on exact event and loss comparisons at 1 ms, a 100 ms control, the fixed-delay REMOVE stress case and generic differential tests. Separate setup, execution, scoring and peak memory. Compare like retention policies. Parallel execution (P9) is deferred.

### Native execution findings

P4 used an isolated instrumented copy of P3 (`17fd18a`) with the same optimization flags. Every event fingerprint matched before interpreting the profile. Within 45.96 s of convolution including shifts, the measured phases were 19.28 s for largest-remainder selection, 12.75 s for accumulation, 4.48 s for division and indexing, 3.94 s for scratch allocation and initialization, 2.88 s for packing and 1.74 s for validation. These nested timings exclude scoring. The trace additionally spent 120.78 s on diagnostics. The diagnostic wall time is unsuitable as a speed baseline.

P5 added [exact conditional statistics](milliseconds.md#analytical-execution-and-statistics) on physical counts. P6 groups large remainder sets by their high byte before exact selection, tiles shifted products and reuses scratch storage during traversal. P7 separates integer products, histogram representation and clipping from Python. P8 runs the retained edges in supplied order, releases intermediates at last use and exports requested events or metric results. Python retains model validation, presolve and a differential reference traversal. P9 remains deferred.

[Native execution tests](../test/test_ms_native.py) compare against the original traversal across both dense and sparse inputs, all nine clipping policies, signed grids and checked overflow. [Rounding tests](../test/test_ms_selection.py) exercise both sides of the partition threshold and highly concentrated ties. [Statistics tests](../test/test_ms_statistics.py) cover the last quantum, negative times, empty results and exact rank boundaries.

The final build matched the P3 presolve digests and all 6,000 event fingerprints. The fixed-delay control still had 1,061 events with upper REMOVE and 339 empty histograms. The central 1 ms profile had 47 warned merges and no observed removal. Its mean delay remained 90.889708 s and P95 remained 224.125 s.

| Fresh processes on Windows x64, 1 ms | P3 last-use traversal and original scoring | P8 evaluate and exact block scoring |
|---|---:|---:|
| First pair, P3 first | 43.11 s | 15.47 s |
| Second pair, P8 first | 38.18 s | 16.14 s |
| Mean wall time | 40.65 s | 15.81 s |
| Mean peak process working set | 285.8 MB | 194.3 MB |

These two pairs show 2.57× throughput for the same 128-arrival task, combining kernel, traversal and scoring changes. Both sides release intermediates after final use. Timings exclude construction and fingerprinting. They do not estimate full-retention `run()` cost or isolate the effect of the language boundary. Reported statistics agree to within 1e-10 in their output units, with exact integer histograms, quantiles and losses. A shared host and two pairs limit generalization.

## Acceptance

All changes stay on a work branch. Record test results, benchmark environment, outstanding constraints and follow-up decisions. No release or merge as part of this work.
