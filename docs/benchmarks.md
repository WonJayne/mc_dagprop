# Serial analytical performance

**The gain depends on the workload.** Relative to P3 (`17fd18a`), P8 (`66435b6`) reduced elapsed time for bounded Chur–Arosa at 1 ms by 61%. On the public 200-event empirical chains the speedup ranged from 1.77× to 2.04×. Dense exponential chains at 100 and 250 ms were effectively unchanged. These comparisons measure analytical propagation. They do not establish a speedup for Monte Carlo, model construction or the retired seconds interface.

## Chur–Arosa

The frozen private DAG contains 2,000 events and 3,193 activities. Both runs use duration-dependent synthetic laws, lower TRUNCATE, one-hour upper REMOVE, both presolve passes and explicit acceptance of shared stochastic ancestry. Central presolve removed 1,128 activities and flagged 47 merges. The same 128 arrivals were scored after releasing intermediate results at last use. P3 used the study traversal and full-grid statistics. P8 used the public `evaluate` callback and stored counts. Neither retains every distribution.

| Order | P3 elapsed | P8 elapsed | P3 peak | P8 peak | Ratio |
|---|---:|---:|---:|---:|---:|
| P3 then P8 | 43.11 s | 15.47 s | 285.79 MB | 194.52 MB | 2.79× |
| P8 then P3 | 38.18 s | 16.14 s | 285.79 MB | 194.17 MB | 2.37× |
| Mean | 40.65 s | 15.81 s | 285.79 MB | 194.35 MB | 2.57× |

The ratio uses unrounded mean wall times. Peak process working set fell 32%. Measurements include scoring and exclude construction, hashing and report writing. One intermediate run with the optimized products and Python traversal took 18.94 s. Crediting the full improvement to native traversal would overstate its contribution. See the [native profile and decisions](millisecond-agenda.md#native-execution-findings). Earlier 106 s runs predate P1–P3 and were taken separately on a shared machine. They are historical observations, unsuitable as a paired baseline.

| Disturbance profile | P8 wall time | Analytical mean | Frozen MC mean | Analytical P95 | Frozen MC P95 |
|---|---:|---:|---:|---:|---:|
| Mild | 8.08 s | 43.966 s | 43.956 s | 116.220 s | 116.307 s |
| Central | 15.81 s | 90.890 s | 90.849 s | 224.125 s | 224.240 s |
| Stronger | 20.06 s | 131.753 s | 131.708 s | 309.817 s | 309.925 s |

Mild and stronger are single observations. Monte Carlo values are the previous 20,000-seed results per profile. No new calibration or dependence correction was applied. The synthetic profiles do not establish accuracy on operational data.

### Monte Carlo with 10,000 scenarios versus analytical propagation

A separate comparison on the central case at 1 ms used the same 128 targets, graph, laws, cutoffs and shared Windows host for both engines. Each timing covers one analytical evaluation or **10,000** scenarios. Four fresh processes per engine ran serially in alternating order, MC–analytic–analytic–MC then the reverse. We repeated the same two seed blocks for timing. There are 20,000 distinct scenarios in total. Setup, fingerprint checks and file output are excluded.

| Wall time, seconds | Run 1 | Run 2 | Run 3 | Run 4 | Mean |
|---|---:|---:|---:|---:|---:|
| Monte Carlo including survival and scoring | 7.93 | 7.01 | 6.69 | 6.96 | 7.15 |
| Analytical evaluation including scoring | 29.17 | 29.76 | 29.34 | 28.15 | 29.10 |

Monte Carlo took about **one quarter of the time** for these summaries. The public sampler used batches of 64 on the original graph. On average, sampling and returning Python results took 4.59 s, collecting int64 event times 2.50 s, applying upper REMOVE along every original predecessor 0.03 s and scoring 0.03 s. Lower TRUNCATE is already enforced by the sampler. All sampled target delays and survival indicators matched the frozen replay. The analytical callback spent 1.64 s scoring occupied blocks. Mean peak process working sets were 256 MB for sampling and 195 MB for propagation.

| Result | Pooled mean delay | Pooled P95 | Mean absolute difference across 128 arrival means | Mean absolute difference across 128 arrival P95s |
|---|---:|---:|---:|---:|
| Analytical | 90.890 s | 224.125 s | — | — |
| MC seeds 1123–11122 | 90.928 s | 224.328 s | 0.311 s | 1.021 s |
| MC seeds 11123–21122 | 90.770 s | 224.156 s | 0.439 s | 0.953 s |

The pooled quantile uses all surviving arrival delays. Per-arrival differences use the analytical marginal as the comparison point. Neither method is ground truth for this graph. Monte Carlo samples the shared ancestors directly but has sampling noise, particularly in tails. Propagation computes integer marginals with rounding and the 47 accepted independence approximations. No removal occurred in the bounded case. The earlier P3/P8 timing session above ran faster on the shared host. Use only within-session ratios.

### Bucket width on the bounded central case

Each row uses two fresh processes per engine in MC–analytic–analytic–MC order on the same Windows host. Each MC run uses one of the two 10,000-scenario seed blocks above. Times average the two evaluations including survival and scoring, excluding setup and I/O. Raw MC only samples and returns results. Host load varied, particularly in the last row. Speedups compare scored wall times within each row.

| Width | Propagation | MC 10,000 | Raw MC | Speedup | Pooled propagation mean / P95 |
|---:|---:|---:|---:|---:|---:|
| 10 ms | 1.833 s | 5.613 s | 3.657 s | 3.1× | 90.826 / 224.020 s |
| 100 ms | 0.186 s | 5.342 s | 3.512 s | 28.7× | 90.151 / 223.000 s |
| 250 ms | 0.151 s | 5.637 s | 3.650 s | 37.3× | 88.956 / 221.000 s |
| 1000 ms | 0.065 s | 7.855 s | 5.135 s | 120.7× | 83.233 / 212.000 s |

Each pair below gives the mean absolute difference in seconds for arrival means and arrival P95s across the 128 targets. MC differences are calculated separately for each block and then averaged. The fixed references use the earlier 1 ms results above.

| Width | vs same-grid MC | vs 1 ms MC | vs 1 ms propagation |
|---:|---:|---:|---:|
| 10 ms | 0.375 / 0.988 | 0.376 / 0.995 | 0.063 / 0.069 |
| 100 ms | 0.374 / 0.988 | 0.713 / 1.271 | 0.739 / 0.801 |
| 250 ms | 0.374 / 0.978 | 1.898 / 2.306 | 1.934 / 2.110 |
| 1000 ms | 0.370 / 0.941 | 7.616 / 8.408 | 7.657 / 8.239 |

Both engines share the grid. The study rounds event releases and durations to the nearest tick and floors duration-dependent empirical delay atoms to whole ticks. Coarsening therefore changes inputs and can systematically reduce delays across multiple operations. Same-grid agreement alone misses this shift. Neither engine lost target mass under REMOVE in these runs.

### Correctness controls

- All 6,000 event fingerprints and presolve report digests matched P3 for central 1 ms, central 100 ms and fixed-delay 1 ms. Each event comparison covers all logical timestamps, every integer count, total survival and both local losses.
- The bounded profiles had no observed removal. The fixed-delay stress case retained 1,061 upper losses and 339 empty distributions. A single scoring-free traversal took 2.77 s on P5 with the original P3 products and 2.27 s on P8. Peak memory rose from 82.6 to 83.8 MB.
- All 384 arrival comparisons matched loss and P95. The largest mean difference from the old floating-point reports was below 6e-14 s. The new summaries use integer counts and exact rational means before presentation.

## Public full-retention benchmark

Run [benchmark_ms.py](../scripts/benchmark_ms.py) against a separate release build of each revision using the same interpreter. Use this revision of the script for both builds. Run from outside the checkout with the desired wheel installed. Verify the final digest on every line before comparing measurements.

```bash
python /path/to/scripts/benchmark_ms.py
```

Each cell warms up once, then takes the median of 11 full `run()` calls. The table averages those medians from two fresh processes per build, in P3, P8, P8, P3 order. No scoring, setup or hashing is timed. The digest matched across all four processes for every workload. Main timings were collected on Windows x64, CPython 3.12.5, NumPy 2.4.3 and MSVC 14.44 release builds with one OpenBLAS thread. Small differences are sensitive to host load.

| Increment | Events | Grid | P3 | P8 | Ratio |
|---|---:|---:|---:|---:|---:|
| Exponential | 40 | 1000 ms | 3.676 ms | 2.717 ms | 1.35× |
| Exponential | 40 | 250 ms | 21.499 ms | 21.646 ms | 0.99× |
| Exponential | 40 | 100 ms | 120.192 ms | 120.356 ms | 1.00× |
| Exponential | 2 | 1 ms | 0.121 ms | 0.062 ms | 1.95× |
| Empirical | 200 | 1000 ms | 36.178 ms | 17.767 ms | 2.04× |
| Empirical | 200 | 250 ms | 29.116 ms | 16.413 ms | 1.77× |
| Empirical | 200 | 100 ms | 31.781 ms | 17.159 ms | 1.85× |
| Empirical | 200 | 1 ms | 34.029 ms | 18.235 ms | 1.87× |

The empirical atoms are multiples of 15 s. Refining the grid preserves sparse supports here, unlike the duration-dependent Chur–Arosa laws. The two-event exponential case mainly measures a shift of one law. It is not representative of a long chain of dense convolutions. Wide dense-by-dense products remain quadratic. Parallel execution is deferred.
