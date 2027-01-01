"""Symmetric int8 quantization, as used by most inference accelerators.

A real value x is stored as an integer q with a scale s:  x ~= s * q,  q in [-127, 127].
The zero point is 0 (symmetric scheme), which keeps the integer matmul free of
cross terms: (s_x * q_x) @ (s_w * q_w) = s_x * s_w * (q_x @ q_w).
"""
from __future__ import annotations

import numpy as np

QMAX = 127  # -128 is left unused so that the range is symmetric


def scale_for(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Max-abs calibration: one scale per tensor (axis=None) or per slice along `axis`."""
    amax = np.max(np.abs(x)) if axis is None else np.max(np.abs(x), axis=axis, keepdims=True)
    amax = np.where(amax == 0, 1.0, amax)
    return (np.asarray(amax, dtype=np.float64) / QMAX).astype(np.float32)


def quantize(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Round to nearest, saturate to [-127, 127], store as int8."""
    return np.clip(np.rint(x / scale), -QMAX, QMAX).astype(np.int8)


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scale


def quantize_tensor(x: np.ndarray, axis: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    s = scale_for(x, axis)
    return quantize(x, s), s


def requantize(acc: np.ndarray, in_scale: np.ndarray, w_scale: np.ndarray, out_scale: np.ndarray) -> np.ndarray:
    """int32 accumulator -> int8 output of the next layer.

    Hardware does this with a fixed-point multiplier and a shift; here the
    multiplier (in_scale * w_scale / out_scale) is kept in float for clarity.
    """
    m = (in_scale * w_scale) / out_scale
    return np.clip(np.rint(acc * m), -QMAX, QMAX).astype(np.int8)


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB: 10 log10(P_signal / P_noise)."""
    noise = np.mean((ref.astype(np.float64) - approx) ** 2)
    signal = np.mean(ref.astype(np.float64) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(signal / noise))


def fake_quant(x: np.ndarray, bits: int = 8, axis: int | None = None) -> np.ndarray:
    """Quantize then dequantize with `bits` bits (symmetric), to measure the error alone."""
    qmax = 2 ** (bits - 1) - 1
    amax = np.max(np.abs(x)) if axis is None else np.max(np.abs(x), axis=axis, keepdims=True)
    s = np.where(amax == 0, 1.0, amax) / qmax
    return np.clip(np.rint(x / s), -qmax, qmax) * s
