"""Roofline model: is a workload limited by compute or by memory bandwidth?

attainable = min(peak_compute, arithmetic_intensity * bandwidth)
Units here are per clock cycle, so the numbers do not depend on a chosen
frequency: peak = 2 * PEs ops/cycle, bandwidth = DRAM bytes/cycle.
"""
from __future__ import annotations


def peak_ops_per_cycle(pes: int) -> int:
    return 2 * pes


def ridge_point(pes: int, bytes_per_cycle: float) -> float:
    """Arithmetic intensity at which the memory roof meets the compute roof."""
    return peak_ops_per_cycle(pes) / bytes_per_cycle


def attainable(intensity: float, pes: int, bytes_per_cycle: float) -> float:
    return min(peak_ops_per_cycle(pes), intensity * bytes_per_cycle)


def bound(intensity: float, pes: int, bytes_per_cycle: float) -> str:
    return "compute-bound" if intensity >= ridge_point(pes, bytes_per_cycle) else "memory-bound"
