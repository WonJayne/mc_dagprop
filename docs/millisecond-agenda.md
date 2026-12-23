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

## Acceptance

All changes stay on a work branch. Record test results, benchmark environment, outstanding constraints and follow-up decisions. No release or merge as part of this work.
