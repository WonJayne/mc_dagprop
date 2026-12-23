# mc_dagprop

[Software architecture description (arc42)](docs/architecture.md)

[![PyPI version](https://img.shields.io/pypi/v/mc_dagprop.svg)](https://pypi.org/project/mc_dagprop/)  
[![Python Versions](https://img.shields.io/pypi/pyversions/mc_dagprop.svg)](https://pypi.org/project/mc_dagprop/)  
[![License](https://img.shields.io/pypi/l/mc_dagprop.svg)](https://github.com/WonJayne/mc_dagprop/blob/main/LICENSE)

**mc_dagprop** evaluates fixed-precedence event graphs with two native C++ engines. Analytical propagation computes discrete event distributions. Monte Carlo samples the same activity laws. Python handles validation, presolve, diagnostics and results.

**Breaking change for 2.x.** Use `from mc_dagprop import ms`. The former package-root constructors for seconds have been retired. An existing 60-second duration must be converted to 60,000 ms. The default bucket width is 1,000 ms and can be set to 1 ms independently of the event window.

[Migration and timing contract](docs/milliseconds.md) · [Benchmarks](docs/benchmarks.md)

## Background

**mc\_dagprop** was developed as part of the
[SORRI project](https://www.ivt.ethz.ch/en/ts/projects/sorri.html) at
the Institute for Transport Planning and Systems (IVT), ETH Zurich. The SORRI project—
*Simulation-based Optimisation for Railway Robustness Improvement*
—focuses on learning real-life constraints and objectives to determine timetables optimized 
for robustness interactively. This research is supported by the
[SBB Research Fund](https://imp-sbb-lab.unisg.ch/de/research-fund/), 
which promotes innovative studies in transport management and the future of mobility in Switzerland.

---

## Installation

Use CPython 3.12–3.14 and a C++20 compiler. Install this development version from the checkout.

```bash
python -m pip install .
```

## Shared construction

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

## Exact statistics

```python
from fractions import Fraction

from mc_dagprop import ms

law = ms.DiscretePMF.empirical([0, 1], [1, 2], step_ms=1)
assert law.conditional_mean_ms() == Fraction(2, 3)
assert law.conditional_quantile_ms(Fraction(19, 20)) == 1
```

## Survival at a cutoff

```python
from mc_dagprop import ms

law = ms.DiscretePMF.empirical([0, 1, 2], [1, 1, 1], step_ms=1)
event = law.clip(0, 1, overflow_rule=ms.OverflowRule.REMOVE)
assert event.overflow == ms.UNIT // 3
assert event.pmf.total_mass + event.overflow == ms.UNIT
```

For large graphs use `model.run_selected(indices)` or `model.evaluate(indices, metric)` to release intermediate histograms after their last use. `run()` retains every result. Shared stochastic ancestry that survives presolve requires an explicit approximation decision.

## Building wheels for Windows, macOS, and Linux

Cross-platform wheel builds are configured through GitHub Actions in
`.github/workflows/build-wheels.yml` using `cibuildwheel`.

- **Windows AMD64** (`windows-latest`)
- **macOS x86_64 and ARM64** (native Intel and Apple Silicon runners)
- **Linux x86_64 and ARM64** (`manylinux_2_28`)

To run a local source build without the CI workflow:

```bash
python -m pip install --upgrade build
python -m build
```

The Python examples in this README and the non-interactive demo paths are
executed in CI. The repository uses the same Black, Ruff, BasedPyright, and
pytest check pattern as OpenBus:

```bash
./scripts/check.sh
python -m pytest --cov=mc_dagprop --cov-branch --cov-fail-under=85
```

The vendored C++ dependency notices are retained in
[`THIRD_PARTY_NOTICES.md`](https://github.com/WonJayne/mc_dagprop/blob/main/THIRD_PARTY_NOTICES.md).

## References

[^1]: Büker, T., et al. (2018). Delay propagation in stochastic railway networks.
[^2]: Subsequent extensions used in SORRI for timetable robustness analysis.
[^3]: De Wilde, B., et al. Event-based simulation approaches for railway delay analysis.


## Scope and contracts

`mc_dagprop` evaluates fixed-precedence event-activity DAGs. OpenBus constructs operational graphs upstream, resolves or selects resource precedence orders, and passes deterministic or stochastic separation activities into `PropagationContext`. The current kernel evaluates fixed precedence graphs. Dynamic conflict-order selection and dispatching policies are outside `mc_dagprop` and must be represented by alternative graphs or future policy layers.

The complete timestamp, bound, unit, activity-type, seed, overflow, thread-safety,
and qualified-equivalence contracts are described in
[`docs/semantics.md`](https://github.com/WonJayne/mc_dagprop/blob/main/docs/semantics.md).
In particular, analytic `latest` is a
hard bound while Monte Carlo retains it as metadata, and universal equivalence
outside the validated domain is not claimed.

See
[`docs/openbus_integration.md`](https://github.com/WonJayne/mc_dagprop/blob/main/docs/openbus_integration.md)
and [`RELEASE_NOTES.md`](https://github.com/WonJayne/mc_dagprop/blob/main/RELEASE_NOTES.md)
for integration and release details.
