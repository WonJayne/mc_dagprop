# OpenBus fixed-precedence integration contract

`mc_dagprop` evaluates a fixed event-activity DAG. OpenBus constructs that DAG upstream, detects infrastructure/resource conflicts, and exports the selected conflict orders as deterministic or stochastic precedence/separation activities.

Use `from mc_dagprop import ms` and export every event time, activity duration and empirical delay in integer milliseconds. Convert seconds explicitly using `ms.from_seconds`. A one-hour window and a 1 ms grid are independent choices.

`ms.PropagationContext` must not contain unresolved disjunctions. To evaluate a different conflict order, OpenBus must build a different graph.

A resource precedence activity is just an activity:

- `source`: release event of the preceding train/resource occupation;
- `target`: acquire event of the following train/resource occupation;
- `minimal_duration`: separation or reoccupation time;
- `activity_type`: may be unregistered, making the stochastic extra delay deterministic zero.

Unregistered activity types therefore still contribute deterministic `minimal_duration`; registered delay families add stochastic extra delay only. The graph must be acyclic.

Activity types must be non-negative. OpenBus should set `earliest` to the event's
release time, `latest` to the analytic hard bound, and `actual` to reference
metadata within that interval. For cross-backend validation, OpenBus must call
`model.validate_equivalence_domain()` on the analytical model; event bounds must be nonbinding and incoming
branches at a merge must not share stochastic activity ancestry.

For the millisecond API, call `ms.AnalyticPropagator.from_context` and inspect the presolve report. Shared time or survival dependencies remaining after reduction raise by default. See [millisecond propagation](milliseconds.md) for controls and the [architecture description](architecture.md) for the boundary between railway conflict modelling and generic support proofs.

The current kernel evaluates fixed precedence graphs. Dynamic conflict-order selection and dispatching policies are outside `mc_dagprop` and must be represented by alternative graphs or future policy layers.
