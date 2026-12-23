# mc_dagprop software architecture

This software architecture description follows the [arc42 structure](https://arc42.org/overview/). It covers the library as a whole and focuses on the `mc_dagprop.ms` propagation path. The [millisecond guide](milliseconds.md) defines the supported API. The [archived seconds contract](semantics.md) documents historical results.

## 1. Introduction and goals

Given an acyclic event graph with fixed precedence, compute event times under uncertain activity durations. Planning software needs reproducible scenario comparisons. Researchers need to identify which effects come from graph semantics, dependence, discretization, sampling and arithmetic. Library maintainers need a way to test those effects independently.

The priorities are correct time and survival semantics, explicit limits on analytical equivalence, reproducibility, then performance. A fast calculation with an invalid independence assumption can mislead a timetable comparison.

## 2. Constraints

- The caller supplies a valid DAG, complete predecessor lists, stable indices and the chosen train orders. Each activity draws independently. Reusing a delay family shares its law. Reusing an upstream event shares its realization.
- The 1.x package-root constructors are retired. The explicit `ms` namespace uses checked signed 64-bit milliseconds on one integral grid. Bucket width and event horizon are independent. Absolute inputs must align with the grid.
- The analytical engine stores marginal distributions. It cannot reconstruct a joint law from two marginals. Monte Carlo keeps each realized event once per scenario.
- The library has no infrastructure database, resource conflict resolver or dispatching policy.

## 3. Context and scope

```mermaid
flowchart LR
  O[OpenBus planning and conflict ordering] --> G[Fixed precedence graph]
  G --> P[Propagation context]
  D[Delay calibration] --> R[Delay family registry]
  P --> L[Discrete activity laws]
  R --> L
  L --> A[Analytic presolve and propagation]
  L --> M[Monte Carlo on original DAG]
  A --> E[Arrival and survival evaluation]
  M --> E
```

OpenBus owns route compatibility, occupation intervals, headway semantics, train identity, overtaking opportunities and the objective of a scenario comparison. It can export several precedence graphs for alternative orders. The [integration contract](openbus_integration.md) defines the interface. A numerical kernel cannot infer an overtaking opportunity from two event indices.

### Railway modelling guidance from Büker

[Büker, 2010, §5.3.4, pp. 83–86](https://publications.rwth-aachen.de/record/63831/files/3469.pdf#page=83) considers repeated conflict resolution for the same train pair. These are potential **upstream modelling rules**. They concern decisions about train order. A fixed minimum headway can remain mandatory even where order cannot change.

| Operational situation | Büker's treatment | Implication for an exporter |
|---|---|---|
| Shared route without an opportunity to exchange order | Avoid another order decision | Preserve all necessary separation constraints |
| Repeated service constraints within one overtaking section | Combine using the governing maximum | Verify the same order and compatible time references before combining headways |
| Only the leading passenger train stops, no scheduled overtake | Omit the earlier conflict in the case studied | Requires an explicit operating assumption about where a swap matters |
| Only the follower stops, no scheduled overtake | Omit the later conflict | A rare swap may still be possible |
| Both stop without scheduled overtaking | Often omit the later conflict | This assumes exceptional dwell extensions can be neglected |
| Both stop with scheduled overtaking | Retain both conflict locations | Model the order explicitly |

The stop rules are approximations tied to the operating assumptions. They do not authorize generic edge deletion. Train pair, common route, sequence, stops, reference events and the handling of rare overtakes must be available before applying them. This repository implements no automatic railway-specific omission.

## 4. Solution strategy

Compile one discrete law per activity type and base duration for a given run configuration. Apply the same quantization to sampling and analytical propagation. Analyze the graph before multiplying marginal CDFs. Preserve the original context for sampling, diagnostics and reproducible control runs.

Weighted reduction removes redundant path constraints. Support analysis then proves when timing uncertainty is absorbed or dominated. Residual shared random inputs cause strict rejection by default. An explicit approximation policy permits investigation and emits a warning. Neither sampled frequencies nor a probability cutoff can prove dominance.

## 5. Building blocks

| Component | Responsibility |
|---|---|
| [Millisecond model](../src/mc_dagprop/ms/_model.py) | Validate inputs, adapt explicitly from seconds and construct delay increments |
| [Propagation plan and engines](../src/mc_dagprop/ms/_propagation.py) | Share law construction, select the engine, run in topological order and validate the comparison domain |
| [Analytical presolve](../src/mc_dagprop/ms/_presolve.py) | Certify redundant arcs, propagate support and dependency sets, return original-index diagnostics |
| [Integer PMFs](../src/mc_dagprop/ms/_pmf.py) | Maintain sparse or dense histograms, shifts, products, maxima, clipping and removed mass |
| [Native extension](../src/mc_dagprop/monte_carlo/) | Bind sampling, integer products and serial analytical execution to Python |
| [Integer products](../src/mc_dagprop/monte_carlo/_ms_products.hpp) | Share wide accumulation, dense and sparse products, exact remainder selection and per-run scratch storage |
| [Native histograms](../src/mc_dagprop/monte_carlo/_ms_histogram.hpp) | Preserve logical ranges, sparse ticks, clipped counts and local losses |
| [Serial analytical plan](../src/mc_dagprop/monte_carlo/_ms_plan.hpp) | Traverse certified edges in order and release each predecessor at its final use |
| [Historical analytical implementation](../src/mc_dagprop/analytic/) | Supply continuous law construction and retain the 1.x reference for migration and tests |

## 6. Runtime view

1. **Compile.** Validate the graph, units and grid. Construct normalized delay laws, shift by minimum durations and retain the original activity indices.
2. **Analyze.** Traverse the DAG in topological order. For each merge, search backwards for weighted witnesses. Evaluate the surviving time interval, dominance and dependence on the retained inputs. Release dependency sets after their last consumer.
3. **Decide.** Inspect `PresolveReport`. An unresolved overlap raises `StochasticDiamondError` with the report. Explicit acceptance produces one `StochasticDiamondWarning`. The separate equivalence check still rejects unresolved overlap and checks bounds on the original graph.
4. **Propagate.** Convolve each retained predecessor distribution with its increment. Take the maximum in supplied order. Apply clipping once at the event. Export all events, selected events or selected [metric results](milliseconds.md#analytical-execution-and-statistics). Native traversal releases the Python interpreter lock during arithmetic and reacquires it to export requested results. Each invocation owns its workspace and live histograms.
5. **Sample independently.** Draw activity durations on the original DAG, reuse realized event times and preserve predecessor tie attribution. The sampler enforces releases. Latest times are metadata. To compare upper REMOVE, replay survival on sampled scenarios at every event.

## 7. Deployment view

The package runs in the caller's process. It requires Python 3.12 or later and the compiled extension for the target interpreter and platform. See the [build instructions](../README.md). The library needs no service or persistent database. Applications retain graph snapshots, law parameters, seeds and results. Private benchmark graphs stay outside the repository.

## 8. Crosscutting concepts

### Time and survival are separate

For an event with predecessors, the raw arrival is the maximum of predecessor times plus their activity durations. A root starts at release. A branch also requires its predecessor to survive. Under REMOVE, a target survives only if all predecessors survive and its raw arrival passes the relevant local cutoffs. The returned distribution can have mass below one. Local underflow and overflow count only losses at that event.

Suppose a shared delay survives with probability 0.8 and both branches reset to fixed departure times. The shared survival event still occurs once. Multiplying marginal survival would give 0.64. A reset therefore clears only the timing dependency. Dependence checks cover time against time, time against survival and survival against survival.

### Weighted path certificates

For a deterministic direct lag of 60 s, a path with minimum increments 19.790 s and 60 s enforces at least 79.790 s on survivors if no intermediate cap weakens the bound. Presolve can remove the direct lag. The retained path already requires its source to survive. A binding upper TRUNCATE can invalidate the lag argument. Potentially binding REDISTRIBUTE is a barrier to path reasoning because it reallocates mass.

### Support certificates

Before either deletion pass, walk the graph in reverse topological order. If the source's latest timestamp plus the last logical increment tick could exceed signed 64-bit time, preserve that edge and the incoming paths feeding its source. A zero-count endpoint can extend an upstream grid and overflow only after later shifts. Unrelated branches remain eligible for reduction.

For each input, add the first and last **positive-count** increments to its predecessor's lower and upper surviving time bounds. The maximum of the lower endpoints gives a guaranteed floor. The maximum of the upper endpoints bounds every realization. Clipping both endpoints gives a conservative enclosure on survivors. Empty survival is possible.

- **Absorption.** If the clipped interval is a point, downstream time has no remaining variability. If the event can remove mass, retain the relevant raw time inputs in its survival dependencies. A fixed timestamp alone cannot certify full mass.
- **Dominance.** An input whose upper endpoint is at most the guaranteed floor cannot increase the maximum, provided another witness maintains the floor. Keep a witness even on ties. Lower TRUNCATE also supplies the release as a floor. Under lower REMOVE or REDISTRIBUTE the raw value below release can matter.
- **Deletion.** A timing-dominated input can be omitted entirely when its predecessor is guaranteed to survive and the omission cannot hide checked overflow. Otherwise retain the input and its survival dependencies. A deterministic all-dead predecessor has no random ancestors and still has zero mass.
- **Diagnostics.** `removed_activities` lists actual omissions across both passes. `dominated_activities` lists certified timing dominance in the second pass, including retained arms. `absorbed_events` records collapsed intervals. `diamonds` contains one witness per unresolved merge. All indices refer to the original graph.

### Dependence and numerical accuracy

For independent incoming subdistributions define `F_i(t) = P(alive_i and T_i <= t)`. Multiplying their CDFs gives the probability that all survive and the maximum is at most t. With shared randomness the joint probability is needed. A structural overlap is a reason for caution even when its empirical effect looks small.

The unit count is `2**64 - 1`. Integer products precede deterministic rounding. Positive mass below one quantum can disappear and repeated rounding depends on operation order. Law construction for continuous families still uses floating point. [TrafIT's OnTime paper, §4.2](https://www.witpress.com/Secure/elibrary/papers/CR22/CR22019FU1.pdf#page=7) describes fixed-step discrete distributions and a probability cutoff. That numerical design does not establish how the product handles every dependence pattern.

### Diagnosing a residual diamond

The [offline diagnostic](../scripts/diamond_diagnostics.py) classifies the reduced graph without changing the solver. It records intersecting timing inputs, intersecting survival inputs and draws affecting time on one arm and survival on another. It also records shared cutoff events. A possible cutoff on the full support can be absent in every sampled run.

For an explicit approximation run, replay the sample with removal at each event. Compare the paired maximum with a product of those same empirical branch subdistributions. This isolates the local change from breaking the pairing. A reverse pass attributes the discrepancy at selected arrivals to merge effects, marginal sampling differences and arithmetic residuals. Adding local effects directly would double count propagated errors. See the [method, checks and limits](diamond-diagnostics.md).

### Execution cost of empirical distributions

Presolve runs once at analytical construction. Both passes and the equivalence check share the compiled positive-support limits. The plan checks whether removing zero-count endpoints could hide a later overflow. Runtime storage decisions cannot change the graph or relax its diamond policy.

A five-atom increment can still produce a broad arrival distribution. Distinct minimum durations, releases and maxima combine many shifted supports. On a fine grid these shifts coincide less often. Retaining every zero-count time through successive products creates additional work even after the corresponding probability has rounded to zero. The [storage policy](milliseconds.md#sparse-execution-policy) uses native ordered products and compact intermediate supports. Clipping still reports local losses in integer counts. A faster evaluation leaves the dependence approximation unchanged.

Dense products separate the logical grid from the [occupied interval](milliseconds.md#occupied-intervals-in-dense-products). A dense PMF owns a logical range, a tick offset and an immutable count block. Its logical range controls output coordinates, time overflow checks and clipping. The block controls the arithmetic and retained count storage. A maximum may combine disjoint blocks even on overlapping grids. Presolve and sampling use the same physical timestamps as the native products. The [interval tests](../test/test_ms_occupied.py) check integer enumeration and ties. The [storage tests](../test/test_ms_storage.py) cover expansion, shifts, partial and empty survival, clipping policies and reuse by the sampler.

## 9. Architecture decisions

### Unit boundary

The only supported propagation namespace is `mc_dagprop.ms`. Retiring the seconds constructors without reusing their root names prevents accidental thousandfold changes in duration. Validate the signed integer range before clipping. Keep continuous distribution parameters and explicit seconds conversion at the input boundary. A quantile selects an integer tick. A mean can lie between ticks and is returned as a rational number. The private seconds reference remains for regression checks.

### Native execution boundary

The [P4–P8 agenda](millisecond-agenda.md#p4p8--native-analytical-execution) keeps graph validation, discrete law construction, presolve and the diamond decision in Python. A serial native executor receives the certified graph, ordered incoming edges, grid, time windows, policies and immutable increments. The sampler still uses the original graph. Moving a merge or a rounding step can change integer results.

The full result contract retains all events in original index order. A selected evaluation may release each intermediate after its last consumer. It must still process the graph and preserve event losses. Summary statistics can consume occupied counts directly. Their normalization must never feed back into propagation. Full retention, last-use release and scoring have separate performance budgets. Parallel scheduling is outside this decision.

The plan owns a validated copy of each distinct input law. Shifts can share count blocks. For an unchanged input block Python reuses the original read-only weights. Computed results are exported as immutable buffers independent of the scratch workspace. A callback may retain them. This copy costs memory at export but prevents a later product from mutating a prior result.

Large products group remainders by their most significant byte. Groups above the cutoff receive their awards in full. Within the cutoff group the original exact order applies, including the earlier timestamp on ties. Highly concentrated remainders fall back to selection across the entire workspace. Grouping never discards low bits. The kernel processes shifted counts in tiles but rounds only once per product.

### Modelling decisions

| Decision | Reason and consequence |
|---|---|
| Keep railway rules upstream | Büker's operating assumptions require data outside the fixed graph. Generic presolve relies on support proofs. |
| Apply weighted reduction before support analysis | An alternative path can imply both lag and survival, even where the incoming time intervals overlap. |
| Check the relevant inputs before multiplying marginals | A dominated time can be harmless at the current merge. Loss carried by the same input may still matter. |
| Default to strict rejection | Users can inspect the exception report. Approximation is an explicit, warned choice. |
| Keep reduction switches independent | Disable support analysis to reproduce weighted-only behavior. Disable both reductions to diagnose the original graph. Monte Carlo always uses the input graph. |
| Limit the dependence roadmap to increment 3 | Consider a common additive shift only with a support certificate. Keep conditional and joint-state methods as reference material. The number of joint states can grow multiplicatively. |
| Keep analysis separate from execution | The audit is an offline research tool. Sample measurements never relax the strict check. |

### Increment 3 decision

The candidate identity is `max(X + Y, X + Z) = X + max(Y, Z)`. A marginal implementation also requires disjoint residual random inputs independent of the common prefix. Apply prefix survival exactly once and preserve the target's own clipping. The conservative screen requires a unique shared boundary event on every arm, no bypass, no potentially binding internal release or removal and no unresolved inner merge. The fork itself may carry prior loss. This certificate describes only the local operation. It cannot repair an inaccurate upstream distribution.

No production rewrite is enabled. The frozen case supplied no certified candidates. Require a generic use case and exhaustive validation before adding a rewrite. A failed screen leaves strict rejection in place. The [manual](diamond-diagnostics.md) describes later alternatives and their limitations.

[Büker's Figure 8.6 and §8.2.1](https://publications.rwth-aachen.de/record/63831/files/3469.pdf#page=159) illustrate a common delay reaching a later conflict twice and discuss conditioning on selected activity durations. A possible extension is to condition on a separating state, evaluate conditionally independent arms, and combine them using the state's surviving mass once. A bypass carrying a shared draw defeats that decomposition. Nested merges need their own checks.

[Table 8.1 and §8.3.4](https://publications.rwth-aachen.de/record/63831/files/3469.pdf#page=169) compare approximations for repeated conflicts. The small gains in those experiments do not prove that omitting the second conflict preserves all realizations. [Büker and Seybold (2012)](https://www.sciencedirect.com/science/article/abs/pii/S2210970612000182) also discuss violations of independence and known train sequencing conditions.

## 10. Quality requirements

| Scenario | Acceptance check |
|---|---|
| Shared arrival is absorbed before reconvergence | Keep the correct marginal and clear only irrelevant time dependencies |
| A dominated arm can die | Match full joint enumeration of survival and local losses, including zero survivors |
| A shared removal remains after a reset | Reject in strict mode and warn on explicit acceptance |
| Several inputs tie | Keep a witness and preserve Monte Carlo cause attribution on the original graph |
| A grid or graph changes | Recompute certificates from the compiled positive support |
| Selected analytical evaluation | Match full traversal for every requested index, preserve unselected overflow checks and release intermediates on completion or exceptions |
| Comparing two engines | Use matching discrete laws, inspect the equivalence domain and replay relevant bounds before interpreting differences |

The [native execution tests](../test/test_ms_native.py) compare serial execution with the Python reference across clipping policies and selections. The [benchmark report](benchmarks.md) separates instrumented phase costs, exact differential checks and paired end-to-end runs. Use the same output retention contract on both sides of a comparison.

The [presolve tests](../test/test_ms_presolve.py) exercise these contracts against small joint enumerations and path witnesses. The [kernel tests](../test/test_ms_kernels.py) check arithmetic, storage and sampling. The [sparse tests](../test/test_ms_sparse.py) check the native products against integer joint enumeration, including compact and direct execution, signed limits and loss policies. Measure performance separately from correctness. Record the graph version, laws, projection, grid, bounds, seeds, construction and run times, resource limits and incomplete cells.

## 11. Risks and technical debt

- **Residual dependence.** In the frozen Chur–Arosa sensitivity case, weighted reduction left 119 flagged merges. Support proofs left 62 on a one-second floored exponential law and 110 on bounded empirical inputs. The alert count depends on support. Fewer alerts alone do not imply more accurate probabilities.
- **Removal bias.** With explicit approximation, overlapping losses can still produce empty analytical arrivals even when sampled survivors exist. Report survival and empty counts before conditional means or quantiles.
- **Evidence for the scope decision.** All 62 exponential and 110 empirical one-second flags had multiple shared exits and nested merges. In two blocks of 10,000 scenarios, the signed contribution assigned to flagged merges was +5.3 and +15.5 ms for exponential mean delay, and −4.22 and −4.17 percentage points for empirical survival. These are sample-based allocations under a stated convention. They are neither transferable error bounds nor forecasts of the gain from a rewrite.
- **State growth.** Sparse activity inputs can lead to wide intermediate supports. A one-hour window at 1 ms has 3,600,001 possible ticks. A legal grid does not imply an affordable network run.
- **Model transfer.** Benchmark delay laws are sensitivity cases. Agreement with samples of the same quantized law does not establish accuracy against continuous time or operational observations.

## 12. Glossary

| Term | Meaning |
|---|---|
| Activity | Directed precedence with a minimum duration and optional independent random increment |
| Support | Times with positive counts in the represented distribution |
| Diamond | Branches that split and reconverge with a common stochastic input |
| Witness | A retained constraint proving a bound, or an activity identifying shared randomness in a diagnostic |
| Survival | The realization has passed all required upstream and local REMOVE checks |
| Subdistribution | A histogram whose total represents surviving probability and may be zero |
| SAD | Software architecture description |
