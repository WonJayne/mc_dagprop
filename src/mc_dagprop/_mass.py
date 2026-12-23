"""Deterministic allocation of a fixed mass budget."""

from collections.abc import Iterable


def allocate(numerators: list[int], denominator: int, target: int) -> list[int]:
    """Largest remainders, breaking ties by increasing support time."""
    counts = [n // denominator for n in numerators]
    missing = target - sum(counts)
    if missing:
        order = sorted(range(len(counts)), key=lambda i: numerators[i] % denominator, reverse=True)
        for i in order[:missing]:
            counts[i] += 1
    if sum(counts) != target:
        raise ArithmeticError("inconsistent integer mass allocation")
    return counts


def from_binary(masses: Iterable[float], target: int) -> list[int]:
    """Normalize binary weights exactly before allocating the integer target."""
    values = list(masses)
    denominator = max(p.as_integer_ratio()[1] for p in values)
    numerators: list[int] = []
    for probability in values:
        n, d = probability.as_integer_ratio()
        numerators.append(n * (denominator // d))
    total = sum(numerators)
    if total <= 0:
        raise ArithmeticError("no representable mass to allocate")
    return allocate([n * target for n in numerators], total, target)
