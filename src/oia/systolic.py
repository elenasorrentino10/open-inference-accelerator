"""Cycle-level model of a weight-stationary systolic array.

Each processing element (PE) holds one int8 weight, multiplies it by the int8
activation coming from the left, adds the int32 partial sum coming from above,
and passes the activation right and the partial sum down. Activation row i
enters i cycles late (skew), so a diagonal wavefront sweeps the array.

For one tile (X: M x K, W: K x N, with K <= rows and N <= cols):
    weight load   = K cycles          (one row of weights shifted in per cycle)
    compute       = M + K + N - 2     (fill + steady state + drain)
The simulator moves real registers cycle by cycle and checks this formula.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TileTrace:
    """What happened while one tile ran."""

    output: np.ndarray                 # int32, M x N
    load_cycles: int
    compute_cycles: int
    macs: int                          # useful multiply-accumulates
    active_per_cycle: list[int] = field(default_factory=list)   # PEs doing useful work each cycle
    snapshots: list[np.ndarray] = field(default_factory=list)   # boolean PE-activity maps (if recorded)

    @property
    def cycles(self) -> int:
        return self.load_cycles + self.compute_cycles


class SystolicArray:
    def __init__(self, rows: int, cols: int):
        if rows < 1 or cols < 1:
            raise ValueError("array needs at least one PE")
        self.rows, self.cols = rows, cols

    @property
    def pes(self) -> int:
        return self.rows * self.cols

    def run_tile(self, x: np.ndarray, w: np.ndarray, record: bool = False) -> TileTrace:
        """Run X (M x K, int8) times W (K x N, int8) on the array."""
        if x.dtype != np.int8 or w.dtype != np.int8:
            raise TypeError("the array computes on int8 operands")
        m, k = x.shape
        k2, n = w.shape
        if k != k2:
            raise ValueError(f"inner dimensions differ: {k} vs {k2}")
        if k > self.rows or n > self.cols:
            raise ValueError(f"tile {k}x{n} does not fit a {self.rows}x{self.cols} array; use tiling.gemm")

        weights = np.zeros((self.rows, self.cols), dtype=np.int32)
        weights[:k, :n] = w                        # stationary: loaded once per tile
        a = np.zeros((self.rows, self.cols), dtype=np.int32)       # activation registers
        valid = np.zeros((self.rows, self.cols), dtype=bool)       # is the activation real data?
        p = np.zeros((self.rows, self.cols), dtype=np.int32)       # partial-sum registers
        out = np.zeros((m, n), dtype=np.int32)
        compute = m + k + n - 2
        trace = TileTrace(out, load_cycles=k, compute_cycles=compute, macs=m * k * n)

        rows_idx = np.arange(self.rows)
        for t in range(compute):
            # activations move one PE to the right; row i receives X[t - i, i] on the left edge
            a[:, 1:], valid[:, 1:] = a[:, :-1].copy(), valid[:, :-1].copy()
            src = t - rows_idx
            ok = (rows_idx < k) & (src >= 0) & (src < m)
            a[:, 0] = 0
            a[ok, 0] = x[src[ok], rows_idx[ok]]
            valid[:, 0] = ok
            # partial sums move one PE down and pick up this PE's product
            above = np.vstack([np.zeros((1, self.cols), dtype=np.int32), p[:-1]])
            p = above + weights * a
            # bottom of the used block: column j emits the result for X row t - (k - 1) - j
            for j in range(n):
                row = t - (k - 1) - j
                if 0 <= row < m:
                    out[row, j] = p[k - 1, j]
            busy = valid.copy()
            busy[:, n:] = False
            trace.active_per_cycle.append(int(busy.sum()))
            if record:
                trace.snapshots.append(busy)
        return trace
