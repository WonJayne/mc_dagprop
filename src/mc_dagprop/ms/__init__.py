"""Integer millisecond API. All absolute quantities are in ms and weights are counts."""

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.frontend import EquivalenceDomainError

from ._model import HOUR_MS, Activity, DelayFamilyRegistry, Event, EventTimestamp, PropagationContext, from_seconds
from ._pmf import UNIT, DiscretePMF, SimulatedEvent
from ._presolve import PresolveReport, StochasticDiamond, StochasticDiamondError, StochasticDiamondWarning
from ._propagation import AnalyticPropagator, MonteCarloPropagator, SimResult

__all__ = [
    "HOUR_MS",
    "UNIT",
    "Activity",
    "AnalyticPropagator",
    "DelayFamilyRegistry",
    "DiscretePMF",
    "EquivalenceDomainError",
    "Event",
    "EventTimestamp",
    "MonteCarloPropagator",
    "OverflowRule",
    "PresolveReport",
    "PropagationContext",
    "SimResult",
    "SimulatedEvent",
    "StochasticDiamond",
    "StochasticDiamondError",
    "StochasticDiamondWarning",
    "UnderflowRule",
    "from_seconds",
]
