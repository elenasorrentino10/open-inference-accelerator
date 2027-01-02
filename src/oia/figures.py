"""Generate every figure and the results table of the README, with a fixed seed.

    python -m oia.figures            # writes docs/img/*-light.png, *-dark.png and docs/results.json

All numbers come from the simulator; nothing is typed in by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import memory, quant  # noqa: E402
from .systolic import SystolicArray  # noqa: E402
from .tiling import gemm  # noqa: E402
from .workloads import SEED, SHAPES, infer_int8, train  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs"
BYTES_PER_CYCLE = 16  # assumed DRAM bandwidth for the roofline (stated in the figure)

# Palette shared by the author's repos: one brand accent (s[0]) for what the chart is about,
# greys (s[1], s[2]) for the comparisons; light and dark steps. No grey shares the accent's
# luminance, so the highlight stays visible in greyscale and for colour-blind readers.
THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#6e7781", grid="#d0d7de", idle="#eaeef2",
                  s=["#12A594", "#57606a", "#c9d0d7"]),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#8d96a0", grid="#30363d", idle="#21262d",
                 s=["#7CC1BA", "#e6edf3", "#484f58"]),
}


def _style(t):
    plt.rcParams.update({
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["fg"], "axes.labelcolor": t["fg"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.edgecolor": t["grid"], "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
        "axes.titlelocation": "left", "font.family": ["Segoe UI", "DejaVu Sans"],
    })


def fig_wavefront(t, ax_row):
    """PE activity of an 8x8 array at four moments of one tile."""
    rng = np.random.default_rng(SEED)
    x = rng.integers(-127, 128, (12, 8)).astype(np.int8)
    w = rng.integers(-127, 128, (8, 8)).astype(np.int8)
    tr = SystolicArray(8, 8).run_tile(x, w, record=True)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([t["idle"], t["s"][0]])
    moments = [(2, "fill"), (8, "filling"), (14, "steady state"), (22, "drain")]
    for ax, (c, name) in zip(ax_row, moments, strict=True):
        ax.imshow(tr.snapshots[c], cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5, 8), minor=True)
        ax.set_yticks(np.arange(-.5, 8), minor=True)
        ax.grid(which="minor", color=t["bg"], linewidth=2)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(f"cycle {c + 1}: {name}\n{tr.active_per_cycle[c]}/64 PEs busy", fontsize=9, fontweight="normal")
        for s in ax.spines.values():
            s.set_visible(False)
    return tr


def fig_utilization(t, ax):
    ms = np.unique(np.logspace(0, 10, 30, base=2).astype(int))
    rng = np.random.default_rng(SEED)
    w = rng.integers(-127, 128, (256, 256)).astype(np.int8)
    colour = {8: t["s"][2], 16: t["s"][0], 32: t["s"][1]}  # accent on the 16x16 array used for the model
    for size in (8, 16, 32):
        arr = SystolicArray(size, size)
        u = [gemm(rng.integers(-127, 128, (m, 256)).astype(np.int8), w, arr, simulate=False).utilization for m in ms]
        ax.plot(ms, np.array(u) * 100, color=colour[size], label=f"{size}x{size} array",
                linewidth=2.6 if size == 16 else 1.8)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("rows streamed through the array (batch x tokens), K = N = 256")
    ax.set_ylabel("PE utilization, %")
    ax.set_title("Bigger arrays need bigger batches to stay busy: at batch 1 every array is under 7% busy")
    ax.legend(loc="upper left")


def fig_roofline(t, ax, arr):
    ai = np.logspace(-1, 3, 200)
    peak = memory.peak_ops_per_cycle(arr.pes)
    ax.plot(ai, [memory.attainable(a, arr.pes, BYTES_PER_CYCLE) for a in ai], color=t["muted"], linewidth=2)
    ridge = memory.ridge_point(arr.pes, BYTES_PER_CYCLE)
    ax.axvline(ridge, color=t["grid"], linestyle="--", linewidth=1)
    ax.text(ridge * 1.1, peak * 0.05, f"ridge point\n{ridge:.0f} ops/byte", color=t["muted"], fontsize=8)
    rng = np.random.default_rng(SEED)
    pts = {}
    offsets = {"dense, batch 1": (8, -4), "dense, batch 64": (8, -14), "conv 3x3 via im2col": (8, 8),
               "this MLP, batch 1000": (-8, 8)}
    for name, (m, k, n) in SHAPES.items():
        st = gemm(rng.integers(-127, 128, (m, k)).astype(np.int8), rng.integers(-127, 128, (k, n)).astype(np.int8),
                  arr, simulate=False)
        achieved = min(st.ops / st.cycles, memory.attainable(st.arithmetic_intensity, arr.pes, BYTES_PER_CYCLE))
        pts[name] = dict(intensity=st.arithmetic_intensity, ops_per_cycle=achieved,
                         bound=memory.bound(st.arithmetic_intensity, arr.pes, BYTES_PER_CYCLE))
        ax.scatter(st.arithmetic_intensity, achieved, s=60, color=t["s"][0], edgecolor=t["bg"], linewidth=2, zorder=3)
        ax.annotate(name, (st.arithmetic_intensity, achieved), xytext=offsets.get(name, (6, -12)),
                    textcoords="offset points", fontsize=8, color=t["fg"],
                    ha="right" if name.startswith("this") else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity, int8 ops per DRAM byte")
    ax.set_ylabel("ops per cycle")
    ax.set_title(f"Batch-1 inference is starved; bigger batches and convolutions approach the compute roof\n"
                 f"{arr.rows}x{arr.cols} array, {BYTES_PER_CYCLE} B/cycle DRAM bandwidth (assumed)",
                 linespacing=1.5)
    return pts


def fig_quant(t, ax_bits, ax_hist, model, ref, r):
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 1, (256, 64)) * np.exp(rng.normal(0, 1.0, 64))   # channels of unequal size
    bits = np.arange(3, 9)
    for i, (axis, lab) in enumerate(((None, "per-tensor scale"), (0, "per-channel scale"))):
        ax_bits.plot(bits, [quant.sqnr_db(w, quant.fake_quant(w, b, axis)) for b in bits], marker="o",
                     markersize=7, color=t["s"][1 - i], label=lab, markeredgecolor=t["bg"], markeredgewidth=2)
    ax_bits.set_xlabel("bits per weight")
    ax_bits.set_ylabel("SQNR, dB (higher is better)")
    ax_bits.set_title("~6 dB per bit; per-channel scales add 7-12 dB")
    ax_bits.legend(loc="upper left")
    err = (r.logits - ref).ravel()
    ax_hist.hist(err, bins=60, color=t["s"][0], edgecolor=t["bg"], linewidth=0.5)
    ax_hist.set_xlabel("int8 logit minus float32 logit")
    ax_hist.set_yscale("log")
    ax_hist.set_ylabel("count (log scale)")
    ax_hist.set_title("Trained model: int8 error is small and centred")


def save(fig, name, theme):
    OUT.joinpath("img").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "img" / f"{name}-{theme}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _round(o, nd: int = 4):
    """Round floats so results.json is stable across platforms (CI checks it has not changed)."""
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    return o


def main() -> dict:
    model, (xtr, _), (xte, yte) = train()
    arr = SystolicArray(16, 16)
    ref = model.logits(xte)
    runs = {pc: infer_int8(model, xte, xtr[:500], arr, per_channel=pc, simulate=True) for pc in (False, True)}
    r = runs[True]
    results = {
        "seed": SEED,
        "array": "16x16 weight-stationary, int8 x int8 -> int32",
        "test_samples": int(len(yte)),
        "accuracy_float32": float((ref.argmax(1) == yte).mean()),
        "accuracy_int8_per_tensor": float((runs[False].logits.argmax(1) == yte).mean()),
        "accuracy_int8_per_channel": float((r.logits.argmax(1) == yte).mean()),
        "top1_agreement_int8_vs_float32": float((r.logits.argmax(1) == ref.argmax(1)).mean()),
        "logit_sqnr_db_per_tensor": quant.sqnr_db(ref, runs[False].logits),
        "logit_sqnr_db_per_channel": quant.sqnr_db(ref, r.logits),
        "max_abs_logit_error": float(np.max(np.abs(r.logits - ref))),
        "cycles": r.cycles, "macs": r.macs, "utilization": r.utilization, "dram_bytes": r.dram_bytes,
        "weight_bytes_int8": int(model.w1.size + model.w2.size),
        "weight_bytes_float32": int(4 * (model.w1.size + model.w2.size)),
    }
    for theme, tk in THEMES.items():
        _style(tk)
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
        fig_wavefront(tk, axes)
        fig.suptitle("The wavefront enters diagonally, keeps most PEs busy, then drains "
                     "(8x8 weight-stationary array, 12 input rows)", fontweight="bold", x=0.01, ha="left")
        save(fig, "wavefront", theme)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig_utilization(tk, ax)
        save(fig, "utilization", theme)
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        results["roofline"] = fig_roofline(tk, ax, arr)
        save(fig, "roofline", theme)
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
        fig_quant(tk, a, b, model, ref, r)
        save(fig, "quantization", theme)
    OUT.joinpath("results.json").write_text(json.dumps(_round(results), indent=2) + "\n", encoding="utf8")
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
