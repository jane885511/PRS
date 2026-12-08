"""Module 4A Part 1 PoC: Blind-spot ray-casting and T3 interval speed gate."""

from pocs.poc_03_shadow.shadow import (
    compute_blind_shadow,
    compute_degraded_2d_sector,
    evaluate_t3_interval_gate,
    evaluate_t3_single_point,
)

__all__ = [
    "compute_blind_shadow",
    "compute_degraded_2d_sector",
    "evaluate_t3_interval_gate",
    "evaluate_t3_single_point",
]
