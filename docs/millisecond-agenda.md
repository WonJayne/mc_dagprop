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

## Acceptance

All changes stay on a work branch. Record test results, benchmark environment, outstanding constraints and follow-up decisions. No release or merge as part of this work.
