"""Workloads: a small trained model on synthetic spectra, and GEMM shapes.

The dataset imitates a common scientific task (classifying 1-D spectra by the
position of their peaks, as in spectroscopy or particle-detector pulses). It is
synthetic and seeded: no real measurement is used. The model is trained here in
float32 with NumPy, then frozen: the accelerator only runs inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quant
from .systolic import SystolicArray
from .tiling import gemm

SEED = 42
BINS, CLASSES, HIDDEN = 64, 8, 32


def spectra(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n spectra of BINS bins; class c has two Gaussian peaks at fixed positions."""
    centers = np.linspace(6, BINS - 6, CLASSES * 2).reshape(CLASSES, 2)
    centers[:, 1] = centers[::-1, 0] + 3          # second peak mirrors the first
    grid = np.arange(BINS)
    y = rng.integers(0, CLASSES, n)
    amp = rng.uniform(0.6, 1.4, (n, 2))
    shift = rng.normal(0, 1.0, (n, 2))
    x = np.zeros((n, BINS))
    for p in range(2):
        mu = centers[y, p] + shift[:, p]
        x += amp[:, [p]] * np.exp(-0.5 * ((grid - mu[:, None]) / 2.0) ** 2)
    x += rng.uniform(-0.2, 0.2, (n, 1)) * grid / BINS   # baseline drift
    x += rng.normal(0, 0.08, x.shape)                    # detector noise
    return x.astype(np.float32), y


@dataclass
class MLP:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def hidden(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x @ self.w1 + self.b1, 0)

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.hidden(x) @ self.w2 + self.b2


def train(seed: int = SEED, n: int = 4000, steps: int = 400, lr: float = 0.5) -> tuple[MLP, tuple, tuple]:
    """Full-batch gradient descent on softmax cross-entropy. Returns model, train, test."""
    rng = np.random.default_rng(seed)
    xtr, ytr = spectra(n, rng)
    xte, yte = spectra(1000, rng)
    m = MLP(rng.normal(0, np.sqrt(2 / BINS), (BINS, HIDDEN)).astype(np.float32), np.zeros(HIDDEN, np.float32),
            rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, CLASSES)).astype(np.float32), np.zeros(CLASSES, np.float32))
    onehot = np.eye(CLASSES, dtype=np.float32)[ytr]
    for _ in range(steps):
        h = m.hidden(xtr)
        z = h @ m.w2 + m.b2
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = (p - onehot) / n
        gw2, gb2 = h.T @ g, g.sum(0)
        gh = (g @ m.w2.T) * (h > 0)
        gw1, gb1 = xtr.T @ gh, gh.sum(0)
        m.w1 -= lr * gw1
        m.b1 -= lr * gb1
        m.w2 -= lr * gw2
        m.b2 -= lr * gb2
    return m, (xtr, ytr), (xte, yte)


@dataclass
class Int8Result:
    logits: np.ndarray
    cycles: int
    macs: int
    utilization: float
    dram_bytes: int


def infer_int8(m: MLP, x: np.ndarray, calib: np.ndarray, array: SystolicArray,
               per_channel: bool = True, simulate: bool = True) -> Int8Result:
    """Integer inference: int8 operands, int32 accumulators, one requantization between layers.

    Scales are calibrated once (max-abs) on `calib`, as a post-training
    quantization tool would do; biases are stored as int32 in the accumulator scale.
    """
    axis = 0 if per_channel else None
    sx = quant.scale_for(calib)
    sh = quant.scale_for(m.hidden(calib))
    qw1, sw1 = quant.quantize_tensor(m.w1, axis)
    qw2, sw2 = quant.quantize_tensor(m.w2, axis)
    qx = quant.quantize(x, sx)

    l1 = gemm(qx, qw1, array, simulate=simulate)
    acc1 = l1.output + np.rint(m.b1 / (sx * sw1)).astype(np.int32)
    qh = quant.requantize(np.maximum(acc1, 0), sx, sw1, sh)          # ReLU, then back to int8
    l2 = gemm(qh, qw2, array, simulate=simulate)
    logits = l2.output * (sh * sw2) + m.b2                           # dequantize the last layer
    cycles = l1.cycles + l2.cycles
    macs = l1.macs + l2.macs
    return Int8Result(logits.astype(np.float32), cycles, macs, macs / (cycles * array.pes),
                      l1.dram_bytes + l2.dram_bytes)


# GEMM shapes (M, K, N) used for the utilization and roofline figures.
# Sizes are illustrative: a batch-1 dense layer, a batched one, and a 3x3
# convolution lowered to GEMM with im2col (M = output pixels, K = 3*3*C_in).
SHAPES = {
    "dense, batch 1": (1, 256, 256),
    "dense, batch 64": (64, 256, 256),
    "conv 3x3 via im2col": (28 * 28, 3 * 3 * 16, 32),
    "this MLP, batch 1000": (1000, BINS, HIDDEN),
}


def im2col_shape(h: int, w: int, c_in: int, c_out: int, k: int = 3) -> tuple[int, int, int]:
    """GEMM dimensions of a 'same'-padded k x k convolution, stride 1."""
    return h * w, k * k * c_in, c_out
