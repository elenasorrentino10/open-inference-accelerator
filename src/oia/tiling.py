"""Matrices larger than the array: split W into array-sized tiles and count traffic.

Memory model (deliberately simple, stated in the README):
- DRAM holds X, W and the int8 output; an on-chip scratchpad (SRAM) is large
  enough to hold one operand set, so every DRAM byte is moved once.
- SRAM traffic counts what the array actually streams: each weight tile is read
  once, X is re-read once per column tile, and int32 partial sums are written
  per K tile (and read back for every K tile after the first).
- With `double_buffer=True` the next weight tile loads while the current one
  computes, so load cycles are hidden except for the first tile.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

from .systolic import SystolicArray


@dataclass
class GemmStats:
    output: np.ndarray       # int32 accumulators, M x N
    cycles: int
    macs: int
    tiles: int
    utilization: float       # useful MACs / (cycles * PEs)
    dram_bytes: int
    sram_bytes: int

    @property
    def ops(self) -> int:
        return 2 * self.macs  # one multiply + one add

    @property
    def arithmetic_intensity(self) -> float:
        """Operations per DRAM byte: the x axis of a roofline plot."""
        return self.ops / self.dram_bytes


def tile_cycles(m: int, k: int, n: int) -> tuple[int, int]:
    """Analytic (load, compute) cycles of one tile; systolic.py reproduces it."""
    return k, m + k + n - 2


def gemm(x: np.ndarray, w: np.ndarray, array: SystolicArray, double_buffer: bool = True,
         simulate: bool = True) -> GemmStats:
    """X (M x K) @ W (K x N) in int8 with int32 accumulation.

    simulate=True moves every register (exact, slower); simulate=False uses the
    analytic cycle formula and NumPy for the values (same numbers, fast).
    """
    m, k = x.shape
    _, n = w.shape
    out = np.zeros((m, n), dtype=np.int32)
    cycles, tiles = 0, 0
    sram = 0
    for j0 in range(0, n, array.cols):
        j1 = min(j0 + array.cols, n)
        for i0 in range(0, k, array.rows):
            i1 = min(i0 + array.rows, k)
            xt, wt = x[:, i0:i1], w[i0:i1, j0:j1]
            if simulate:
                tr = array.run_tile(xt, wt)
                part, load, comp = tr.output, tr.load_cycles, tr.compute_cycles
            else:
                part = xt.astype(np.int32) @ wt.astype(np.int32)
                load, comp = tile_cycles(m, i1 - i0, j1 - j0)
            out[:, j0:j1] += part
            hidden = double_buffer and tiles > 0 and load <= comp
            cycles += comp + (0 if hidden else load)
            sram += wt.size + xt.size                      # int8 reads
            sram += 4 * m * (j1 - j0) * (1 if i0 == 0 else 2)  # int32 psum write (+ read back)
            tiles += 1
    macs = m * k * n
    dram = x.size + w.size + m * n                         # int8 in, int8 out
    return GemmStats(out, cycles, macs, tiles, macs / (cycles * array.pes), dram, sram)


def n_tiles(k: int, n: int, array: SystolicArray) -> int:
    return ceil(k / array.rows) * ceil(n / array.cols)
