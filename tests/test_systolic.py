import numpy as np
import pytest

from oia.memory import attainable, bound, ridge_point
from oia.systolic import SystolicArray
from oia.tiling import gemm, n_tiles, tile_cycles


def rand_int8(rng, shape):
    return rng.integers(-127, 128, shape, dtype=np.int64).astype(np.int8)


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (5, 4, 4), (7, 3, 2), (16, 8, 8), (3, 8, 1)])
def test_tile_is_bit_exact_and_matches_cycle_formula(m, k, n):
    rng = np.random.default_rng(m * 100 + k * 10 + n)
    x, w = rand_int8(rng, (m, k)), rand_int8(rng, (k, n))
    tr = SystolicArray(8, 8).run_tile(x, w, record=True)
    assert np.array_equal(tr.output, x.astype(np.int32) @ w.astype(np.int32))
    assert (tr.load_cycles, tr.compute_cycles) == tile_cycles(m, k, n)
    assert sum(tr.active_per_cycle) == m * k * n        # every useful MAC happens exactly once
    assert len(tr.snapshots) == tr.compute_cycles


def test_extreme_values_do_not_overflow_int32():
    x = np.full((4, 8), -127, np.int8)
    w = np.full((8, 4), -127, np.int8)
    assert SystolicArray(8, 4).run_tile(x, w).output[0, 0] == 8 * 127 * 127


def test_tile_too_large_is_rejected():
    with pytest.raises(ValueError):
        SystolicArray(4, 4).run_tile(np.zeros((2, 5), np.int8), np.zeros((5, 2), np.int8))


def test_float_operands_are_rejected():
    with pytest.raises(TypeError):
        SystolicArray(4, 4).run_tile(np.zeros((2, 2)), np.zeros((2, 2)))


def test_tiled_gemm_simulated_equals_analytic_and_numpy():
    rng = np.random.default_rng(7)
    x, w = rand_int8(rng, (10, 21)), rand_int8(rng, (21, 13))
    arr = SystolicArray(8, 4)
    sim, fast = gemm(x, w, arr, simulate=True), gemm(x, w, arr, simulate=False)
    ref = x.astype(np.int32) @ w.astype(np.int32)
    assert np.array_equal(sim.output, ref) and np.array_equal(fast.output, ref)
    assert sim.cycles == fast.cycles and sim.tiles == n_tiles(21, 13, arr) == 12
    assert 0 < sim.utilization <= 1


def test_double_buffering_hides_weight_loads():
    rng = np.random.default_rng(8)
    x, w = rand_int8(rng, (64, 32)), rand_int8(rng, (32, 32))
    arr = SystolicArray(8, 8)
    on, off = gemm(x, w, arr, simulate=False), gemm(x, w, arr, double_buffer=False, simulate=False)
    assert off.cycles - on.cycles == (on.tiles - 1) * 8


def test_roofline():
    assert ridge_point(256, 16) == 32
    assert bound(10, 256, 16) == "memory-bound" and bound(64, 256, 16) == "compute-bound"
    assert attainable(1000, 256, 16) == 512
