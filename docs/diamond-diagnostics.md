# Diagnosing shared delays and removal

The [arc42 architecture description](architecture.md) sets the implementation boundary. This guide describes the [offline audit](../scripts/diamond_diagnostics.py) and records alternatives outside that boundary.

## Use the audit

Run from a built checkout with a millisecond context and registry. The script uses internal plan data from the same checkout. It supports the standard two presolve passes, lower TRUNCATE and upper REMOVE. Supply any distinct evaluation targets and matched discrete samples. The example opts into approximation so the audit can inspect the residuals.

```python
import numpy as np
from mc_dagprop import ms
from scripts.diamond_diagnostics import attribute, classify

settings = dict(step_ms=1000, quantization="floor")
model = ms.AnalyticPropagator.from_context(
    context, registry, **settings,
    overflow_rule=ms.OverflowRule.REMOVE,
    allow_stochastic_diamonds=True,
)
records = classify(model)
sampler = ms.MonteCarloPropagator.from_context(context, registry, **settings)
samples = sampler.run_many(range(1000))
times = np.asarray([r.realized for r in samples], dtype=np.int64).T
durations = np.asarray([r.durations for r in samples], dtype=np.int64).T
rows = attribute(model, times, durations, targets)
```

Both matrices have one scenario per column and original event or activity indices as rows. Batch large sample sets. The offline comparison materializes dense CDFs for the current event and its inputs and retains reverse weights for pending ancestors. Check memory and time budgets before auditing wide windows. The structural pass needs no samples or dense CDFs.

## Classify before measuring

The structural audit uses all positive counts, independently of the sampled scenarios. It compares the random inputs of each pair of arms, retaining original indices. For larger fan-in, the result contains unions across pairs.

- **T** means that a draw affects time on two arms.
- **S** means that a draw can affect survival on two arms.
- **X** means that a draw can affect time on one arm and survival on another.
- `shared_cutoffs` identifies common upstream events with potentially binding upper REMOVE. This differs from shared random draws. Two separate cutoffs can depend on the same draw.

These are conservative influence sets. One merge can exhibit all three relationships. The `frontier` is the set of shared events with edges into an exclusive arm or directly into the target. Its size is a graph diagnostic, not the minimum dimension of a conditioning state.

### Increment 3 eligibility

For a common time X and residual durations Y and Z, the pathwise identity is

```text
max(X + Y, X + Z) = X + max(Y, Z).
```

A marginal rewrite must also establish that the residual distributions can be combined independently of one another and the shared state. Apply survival up to the fork once. If the shared prefix survives with probability 0.8 and neither arm can die, the correct survival is 0.8. A product of the unconditioned arm marginals gives 0.64.

The screen first requires exactly one shared exit. Every path must pass through it. An additional root on an exclusive arm, a potentially binding internal release or cutoff, or an unresolved inner merge prevents certification. Bounds at the final target can be applied after reconstruction. A positive result is a candidate for a future implementation. It does not establish accuracy upstream of the fork. A negative result can reflect conservatism, for example when structurally distinct exits have identical values.

Any future implementation must preserve checked arithmetic, every requested intermediate result and its local losses, then pass exhaustive enumeration on independent graphs. It must leave the sampler's indices and cause attribution unchanged. No case-specific whitelist is allowed.

## Quantify the discrepancy

Use the sign **analytical minus sampled**. For every scenario, replay survival at every event. All predecessors must be alive and the time must be within the local cutoff. A late realization upstream can invalidate an arrival even if that arrival would meet its own latest bound. Check the original and reduced DAGs against the same draws.

### Local effect

At a target threshold t, let H_i(t) be the fraction of scenarios where predecessor i survived and its time plus the sampled increment is at most t. Let M(t) be the fraction in which all arms jointly meet these conditions in the same scenario. Evaluate thresholds from release through the inclusive cutoff.

```text
local(t) = product_i H_i(t) − M(t)
```

The product breaks the pairing while preserving the empirical marginals. At the cutoff the difference is the local survival gap. Before clipping compare the product of predecessor survival fractions to joint predecessor survival. The change in that gap at the cutoff is the negative of the change in local overflow. Conditional means are undefined when surviving mass is zero. The empirical product includes sampling noise even for independent inputs.

### Contribution at evaluation targets

Overlapping diamonds make raw local gaps non-additive. The audit propagates weights backwards from the selected objectives. For two arms let A and B be analytical branch CDFs obtained by transporting the analytical parent distributions through the compiled increment laws, and H and K the corresponding sampled branch CDFs. At every tick,

```text
A B − H K = (A − H) (B + K)/2 + (B − K) (A + H)/2.
```

For more arms, average telescoping products in forward and reverse predecessor order. This allocates interactions without division by survival. With three or more arms, changing the order can change the allocation. For transport L and upstream analytical and sampled CDFs P and Q, split each branch difference as

```text
L(P) − H = L(P − Q) + [L(Q) − H].
```

The first term carries upstream discrepancies. The second captures the difference between integrating the compiled increment and using its observed draws. Applying the transpose of L sends weights back through shifts, releases and the upper window. Add the local pairing defect separately. The difference between the engine CDF and the real-valued transported product is recorded as a numerical residual, including floating-point reporting effects. The sum should reconcile with the observed discrepancy within numerical tolerance. The allocation is descriptive and depends on the chosen convention. It is not the causal effect of independently fixing each merge.

| Output | Interpretation |
|---|---|
| `merge_*` | Contribution of breaking the local pairing at this event |
| `retention_*`, `shape_*` | Two parts of `merge_*`. Split the local subdistribution into total survival and conditional timing using the same symmetric product identity. If either is empty, assign the whole difference to retention |
| `sampling_*` | Contribution of the branch law versus the sampled increment at this event |
| `numeric_*` | Contribution of the numerical residual |
| `*_survival`, `*_moment_s` | Signed contributions to average survival and the unnormalized delay moment in seconds |
| `*_survival_mae`, `*_moment_mae_s` | Contributions to the mean absolute discrepancy using the sign of the total discrepancy at each evaluated event |

The delay moment is the expectation of delay times the survival indicator. It equals mean delay when all mass survives. Never substitute it for a conditional mean under removal. Use disjoint seed blocks, report both signs and retain all targets, including zero-mass results. See the [finite-population regression tests](../test/test_diamond_diagnostics.py).

## Reference only — approaches beyond increment 3

**Conditional propagation.** [Büker §8.2.1](https://publications.rwth-aachen.de/record/63831/files/3469.pdf#page=160) reviews enumerating selected shared random durations and weighting the resulting subnetworks. For a sufficient separating state Z, compute each branch's conditional subdistribution given Z and survival up to Z. Multiply only conditionally independent branches. Sum over Z weighted by its surviving mass exactly once. An unrepresented bypass can invalidate the calculation.

**Joint states.** Multiple shared exits may require a joint distribution of times and survival indicators. Marginalizing a state too early loses information needed at a later merge. The state count can grow as a product of support sizes. Sparse storage helps only when few combinations occur. Threshold pruning would introduce another approximation.

Both methods require additional proof and validation. They are outside the implementation roadmap. For an unresolved merge, keep strict rejection, opt explicitly into an approximation with a warning, or use matched scenario sampling with the required bound replay.
