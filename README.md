# open-inference-accelerator

[![version](https://img.shields.io/badge/version-v0.1-blue)](#status)
[![ci](https://github.com/elenasorrentino10/open-inference-accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/elenasorrentino10/open-inference-accelerator/actions/workflows/ci.yml)
[![code: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25871396.svg)](https://doi.org/10.5281/zenodo.25871396)
[![docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey)](docs/LICENSE-docs)

**Simulates, cycle by cycle, an int8 accelerator running an already-trained model and checks it bit by bit against NumPy; plus a sourced policy brief on open hardware for science.** It follows the idea of the challenge *"Towards an Open Source GPU for Science"*: don't rebuild a GPU, build something small, open and checkable that runs **already-trained** models.

<a id="status"></a>
> **Status: v0.1.** Complete and tested for this version: simulator, figures and policy brief (first edition, sources checked January 2027). Next steps are listed in the [Roadmap](#roadmap-and-next-steps). Independent project, not affiliated with or submitted to the challenge.

<p align="center">
  <img src="docs/img/demo.gif" width="900"
       alt="Animated diagram, 20 seconds. Eight boxes light up one after another: 1 trained float32 model, 2 quantize to int8 with a max-abs scale, 3 split the weights into 16x16 tiles, 4 load the weights into the processing elements, 5 stream the inputs through the array as a diagonal wavefront (a small grid of squares lights up diagonally), 6 accumulate int32 partial sums, 7 requantize to int8 with ReLU, 8 check against NumPy: bit-exact, 40 dB logit SQNR, 99.9% top-1 agreement, 87% PE utilization.">
</p>

<details>
<summary>Still diagram (for readers who prefer no animation)</summary>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pipeline-dark.png">
  <img src="docs/img/pipeline-light.png" width="900" alt="The same eight-stage pipeline as the animation, all stages highlighted.">
</picture>
</details>

## Contents
[Quick start](#quick-start) · [Challenge summary](#summary-of-the-challenge-paraphrased-from-the-challenge-card) · [Traceability](#traceability-what-the-challenge-asks--where-it-is-answered) · [How it works](#how-it-works) · [Results](#results) · [Policy brief](#policy-brief) · [Related work](#related-work) · [Limits](#limits) · [Roadmap](#roadmap-and-next-steps) · [How to cite](#how-to-cite) · [Licence](#licence)

## Quick start

```bash
git clone https://github.com/elenasorrentino10/open-inference-accelerator
cd open-inference-accelerator
python -m pip install -e ".[dev]"
make test        # 18 tests: bit-exactness, cycle formula, quantization bounds, trained model
make figures     # regenerates docs/img/*.png and docs/results.json (seed 42)
make demo-gif    # optional: needs Chrome and Node 22+; rebuilds the GIF and the still diagram
```

```python
import numpy as np
from oia.systolic import SystolicArray

x = np.random.default_rng(0).integers(-127, 128, (12, 8)).astype(np.int8)   # 12 input rows
w = np.random.default_rng(1).integers(-127, 128, (8, 8)).astype(np.int8)    # 8x8 weight tile
t = SystolicArray(8, 8).run_tile(x, w)
assert (t.output == x.astype(np.int32) @ w.astype(np.int32)).all()          # bit-exact
print(t.load_cycles, t.compute_cycles)                                      # 8, 26  (= M + K + N - 2)
```

## Summary of the challenge (paraphrased from the challenge card)

**Source:** Université de Genève, challenge *"Towards an Open Source GPU for Science"*, Geneva AI Hackathon, 2nd edition, Swiss {ai} Weeks, 25–27 September 2026, Campus Biotech / Giga Connectivity Centre, organised by Giga and Impact Hub Geneva ([event page](https://ai-weeks.ch/events/geneva-hackathon)).

**Independent project, not affiliated with or submitted to the challenge.** No logos are used. The text below is **a paraphrase by the author** of the challenge card, not a quotation: it keeps the content and structure of the card in different words.

**Context.** GPUs have become critical scientific infrastructure, but they are proprietary and controlled by a few companies. Access is unequal, and closed hardware and software create risks for reproducibility.

**Approach.** Instead of replicating a full GPU, the goal is an accelerator for the **inference of already-trained models**.

**How might we** design an open-source accelerator that is accessible, reproducible and free from proprietary hardware?

**Desired outcome.** Not to beat commercial GPUs, but to make useful, inspectable and reproducible computation possible.

**Hackathon Questions**
1. Which scientific applications would benefit most?
2. What minimum features are needed?
3. Which open-chip projects, architectures and toolchains already exist?
4. How could a prototype be built on an FPGA?
5. What are the technical, legal, financial and manufacturing barriers?
6. Which organisations should be involved?
7. What standards, governance and funding are needed?
8. What is the roadmap from FPGA to silicon?

**Hackathon Outcomes**
- Arguments in favour
- A first credible target, with a demo
- Stakeholders and initiatives
- Barriers and solutions
- A roadmap for the AI for Good Global Summit (Geneva, 21–24 June 2027)
- A community on DoraHacks

*Teams foreseen: hardware, software and policy.*

## Traceability: what the challenge asks → where it is answered

| Challenge item | How this repo covers it | Where | Status |
|---|---|---|---|
| Inference of already-trained models | model trained once in float32, then frozen and run in int8 | [`workloads.py`](src/oia/workloads.py) | done |
| Inspectable, reproducible computation | cycle-level simulator, bit-exact tests, seeded figures, CI checks `results.json` | [`systolic.py`](src/oia/systolic.py), [`tests/`](tests), [CI](.github/workflows/ci.yml) | done |
| Q1 Scientific applications | sourced list + selection criteria; synthetic spectra as a stand-in workload | [policy §1](docs/policy.md#1-which-scientific-applications-benefit-most) | done |
| Q2 Minimum features | feature table mapped to code | [policy §2](docs/policy.md#2-what-minimum-features-are-needed), [`quant.py`](src/oia/quant.py) | done |
| Q3 Open-chip projects, architectures, toolchains | table of 15+ projects with sources | [policy §3](docs/policy.md#3-which-open-chip-projects-architectures-and-toolchains-exist) | done |
| Q4 FPGA prototype | written plan; the simulator is the golden model the RTL must match | [policy §4](docs/policy.md#4-how-to-prototype-on-an-fpga), [architecture §5](docs/architecture.md#5-from-this-model-to-hardware) | partial (no board, no RTL yet) |
| Q5 Barriers | technical, legal, financial, manufacturing, each with evidence and a proposed fix | [policy §5](docs/policy.md#5-what-are-the-technical-legal-financial-and-manufacturing-barriers) | done |
| Q6 Organisations | grouped by role, with sources; no endorsement implied | [policy §6](docs/policy.md#6-which-organisations-should-be-involved) | done |
| Q7 Standards, governance, funding | licences, interfaces, foundation model, funding channels | [policy §7](docs/policy.md#7-standards-governance-and-funding) | done |
| Q8 FPGA → silicon roadmap | five stages with exit criteria | [policy §8](docs/policy.md#8-roadmap-from-fpga-to-silicon) | done |
| Outcome: arguments in favour | summary of the brief | [policy summary](docs/policy.md#summary) | done |
| Outcome: first credible target + demo | the simulator, figures and GIF | this README, [`figures.py`](src/oia/figures.py), [`demo/`](demo) | done |
| Outcome: stakeholders | as Q6 | [policy §6](docs/policy.md#6-which-organisations-should-be-involved) | done |
| Outcome: barriers and solutions | as Q5 | [policy §5](docs/policy.md#5-what-are-the-technical-legal-financial-and-manufacturing-barriers) | done |
| Outcome: roadmap for AI for Good 2027 | what is realistic by June 2027 | [policy §9](docs/policy.md#9-hackathon-outcomes-answered) | done |
| Outcome: DoraHacks community | not applicable: the author did not take part in the hackathon | — | out of scope |
| Hardware team | cycle-level model and architecture; no RTL | [`architecture.md`](docs/architecture.md) | partial |
| Software team | quantization, tiling, reference runtime in Python | [`src/oia/`](src/oia) | partial (no compiler) |
| Policy team | policy brief with 28 sources | [`policy.md`](docs/policy.md) | done |

## How it works

```mermaid
flowchart LR
    M["trained model<br/>float32"] --> Q["quantize<br/>int8 + scale"]
    Q --> T["tile<br/>16x16 blocks"]
    T --> L["load weights<br/>into PEs"]
    L --> S["stream inputs<br/>diagonal wavefront"]
    S --> A["accumulate<br/>int32"]
    A --> R["requantize + ReLU<br/>int8"]
    R -->|next layer| T
    R --> C["check vs NumPy<br/>bit-exact, SQNR, top-1"]
```

1. **Quantize.** Symmetric int8 with max-abs calibration: `x ≈ s·q`, `q ∈ [−127, 127]`. Weights can use one scale per tensor or one per output channel.
2. **Tile.** The weight matrix is cut into blocks the size of the array; partial sums from successive K tiles are added in int32.
3. **Run.** In a weight-stationary array, weights stay in the PEs, inputs flow right and partial sums flow down. One tile takes `K` cycles to load and `M + K + N − 2` cycles to compute. The simulator moves real registers every cycle and the tests check both the values and this formula.
4. **Requantize.** The int32 accumulator is scaled back to int8 for the next layer (hardware does this with a fixed-point multiplier and a shift).
5. **Check.** Integer results must equal NumPy's integer matmul **bit for bit**. Against the float32 model the metrics are logit SQNR, top-1 agreement and accuracy.

More detail, including the PE and the memory model: [`docs/architecture.md`](docs/architecture.md).

<details>
<summary><b>Why these design choices (deeper dive)</b></summary>

- **Weight-stationary dataflow** is the one used by the TPU v1. Each weight read from memory is reused for every input row that streams past, which cuts memory traffic. Alternatives are output-stationary (partial sums stay put) and row-stationary (Eyeriss); they trade register reuse differently.
- **Symmetric quantization, zero point 0**, keeps the integer matmul free of cross terms, at the cost of one unused code (−128) and a slightly worse fit for skewed activations (ReLU outputs are all ≥ 0). Asymmetric activation quantization would recover that bit.
- **Integer accumulation is associative**, so int32 results do not depend on the order of additions. Floating-point reduction order is a known source of GPU run-to-run differences. For science, that is a reproducibility argument, not only a cost one.
- **Utilization and not TOPS.** Peak TOPS counts every MAC on every cycle. Real inference at batch 1 leaves most of an array idle (see the utilization figure), so a serious comparison reports utilization and the roofline position alongside peak numbers.
</details>

## Results

All numbers come from `make figures` (seed 42) and are stored in [`docs/results.json`](docs/results.json); CI fails if they change.

**Trained model on synthetic spectra** (64 bins, 8 classes, MLP 64→32→8, 1,000 test samples, 16×16 array):

| Metric | float32 | int8 per-tensor | int8 per-channel |
|---|---|---|---|
| Accuracy | 97.5% | 97.6% | 97.6% |
| Top-1 agreement with float32 | — | 99.9% | 99.9% |
| Logit SQNR | — | 39.4 dB | 40.2 dB |
| Weight memory | 9,216 B | 2,304 B | 2,304 B (+ 40 scales) |

The 0.1-point accuracy gain of int8 is one test sample: noise, not an improvement. The honest reading is **no measurable loss, 4× less weight memory**. Running the 1,000 samples takes 10,316 cycles for 2.3 M MACs: **87% PE utilization**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/wavefront-dark.png">
  <img src="docs/img/wavefront-light.png" width="900" alt="Four 8x8 grids of squares at cycles 3, 9, 15 and 23 of one tile. Busy PEs are filled in the accent colour. The busy region grows as a diagonal from the top-left corner (6 of 64 busy), fills most of the grid (58 of 64), then drains towards the bottom-right corner (10 of 64).">
</picture>

*The wavefront, straight from the simulator's registers: fill, steady state, drain.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/utilization-dark.png">
  <img src="docs/img/utilization-light.png" width="700" alt="Line chart of PE utilization (0 to 100%) against the number of input rows streamed (1 to 1024, log scale) for 8x8, 16x16 and 32x32 arrays. All curves rise in an S shape; at 1 row utilization is under 7%; at 1024 rows it is 94 to 99%. Larger arrays sit lower at every batch size.">
</picture>

*Bigger arrays are only worth it with bigger batches: at batch 1 a 32×32 array is almost idle.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/roofline-dark.png">
  <img src="docs/img/roofline-light.png" width="700" alt="Roofline chart on log-log axes. A sloped memory roof meets a flat compute roof of 512 ops per cycle at a ridge point of 32 ops per byte. The batch-1 dense layer sits at about 2 ops per byte, far below the roofs. The batch-64 dense layer, a 3x3 convolution via im2col and this MLP at batch 1000 sit right of the ridge, close to the compute roof.">
</picture>

*Batch-1 inference is starved: at ~2 ops per DRAM byte it would be memory-bound even with a perfectly busy array, and here it is also below the memory roof because the array is mostly idle. Bandwidth (16 B/cycle) is an assumption, stated in the chart.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/quantization-dark.png">
  <img src="docs/img/quantization-light.png" width="900" alt="Left: SQNR in dB against bits per weight from 3 to 8, for a weight matrix with channels of very different size. Both lines rise about 6 dB per bit; per-channel scaling sits about 7 to 12 dB above per-tensor. Right: histogram, log scale, of int8 minus float32 logits for the trained model; almost all errors are within plus or minus 0.2, with a few outliers up to about 1.">
</picture>

*Left: the ~6 dB-per-bit rule, and why per-channel scales matter when channels differ in size. Right: on the trained model the int8 error is small and centred.*

## Policy brief

[`docs/policy.md`](docs/policy.md) answers the eight Hackathon Questions with 28 numbered sources, and keeps facts apart from the author's assessment. In short:

- the compute gap between industry and academia is documented, and integer datapaths make results reproducible bit for bit;
- inference needs a much smaller feature set than a GPU;
- most building blocks are already open (Gemmini, VTA, Vortex, RISC-V, Yosys/nextpnr, OpenROAD, open PDKs);
- Geneva and Switzerland are a credible home (CERN-OHL, RISC-V International in Zurich, PULP at ETH Zurich, SwissChips);
- the first credible target is a verified reference model, then RTL, then FPGA, then a shared-wafer tile.

## Related work

**From the hackathon itself.** No public results for this track, checked January 2027. The organiser's GitHub organisation ([Swiss-ai-Weeks](https://github.com/Swiss-ai-Weeks)) holds challenges from other cities only, and no public repository or ranking for this challenge was found.

**Technical references** (details and more in the [policy sources](docs/policy.md#sources)):

| Work | Relation to this repo |
|---|---|
| Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, ISCA 2017 ([arXiv](https://arxiv.org/abs/1704.04760)) | the weight-stationary int8 systolic design modelled here, at a much larger scale (65,536 MACs) |
| Jacob et al., *Integer-Arithmetic-Only Inference*, CVPR 2018 ([arXiv](https://arxiv.org/abs/1712.05877)) | the quantization scheme family used here |
| Gemmini, UC Berkeley, DAC 2021 ([repo](https://github.com/ucb-bar/gemmini)) | open systolic-array generator taken to silicon; the natural next reference for RTL |
| VTA / Apache TVM ([docs](https://tvm.apache.org/docs/topic/vta/index.html)) | open GEMM accelerator with a compiler stack |
| NVDLA ([licence](https://nvdla.org/license.html)) | open-sourced inference accelerator under a custom, non-OSI licence |
| Vortex, Georgia Tech, MICRO 2021 ([repo](https://github.com/vortexgpgpu/vortex)) | the closest thing to an open GPU today, on FPGA |
| hls4ml ([paper](https://arxiv.org/abs/1804.06913)) and FINN ([repo](https://github.com/Xilinx/finn)) | trained network → FPGA, used in physics |
| Yosys + nextpnr, OpenROAD, SKY130, IHP SG13G2 | the open toolchain and PDKs a future tapeout would use |

## Limits

- **Teaching model, not a chip.** Cycle counts are exact for the modelled datapath; energy, area, clock frequency, DMA latency and memory banking are not modelled.
- **Synthetic data.** The spectra are generated with a fixed seed to imitate a scientific task; no real measurement is used.
- **One small model.** An MLP; convolution appears only as a GEMM shape (im2col) in the roofline.
- **No RTL, no FPGA, no compiler.** They are the next stages, listed below.
- **Policy brief, first edition.** Sources were checked in January 2027; licences, shuttles and funding programmes change quickly.

## Roadmap and next steps

- [x] **v0.1** Cycle-level int8 systolic simulator, tiling and roofline, trained model on synthetic spectra, 18 tests, figures and GIF, policy brief with sources, CI, Zenodo DOI
- [ ] **v0.2** RTL of the datapath, verified against v0.1 (no board needed)
- [ ] **v0.3** Open FPGA flow on a real board (needs a board)
- [ ] later: ONNX import for a small operator set, asymmetric activations, per-access energy model

### Next: v0.2, RTL verified against the simulator

The v0.1 simulator becomes the **golden model**: it states, cycle by cycle, what the hardware must produce.

- **Design:** a processing element (int8 × int8 multiply, int32 accumulate, pass-through registers) and a parameterised R × C weight-stationary array in Verilog.
- **Verification:** Verilator runs the RTL; cocotb drives it from Python and compares every output with `oia.systolic` bit for bit, on directed cases (extreme values, 1×1, non-square tiles) and on constrained-random tiles.
- **Cycle check:** the RTL must reproduce the v0.1 timing, `K` load cycles plus `M + K + N − 2` compute cycles per tile.
- **CI:** the RTL tests run on every push next to the Python tests.
- **Done when:** bit-exact and cycle-exact against v0.1 on all test tiles; then a `v0.2.0` release with its own DOI version.

### After that: v0.3, a real FPGA

- **Target:** a small Lattice board (iCE40 or ECP5), chosen because the whole flow is open source: Yosys for synthesis, nextpnr for place and route, IceStorm or Trellis for the bitstream, so the bitstream itself is reproducible.
- **Scope:** a small array (for example 4 × 4 or 8 × 8, as the chip allows), weights and inputs loaded over a serial link from a host script, results read back and checked against v0.1.
- **Report:** resources used, maximum clock frequency, cycles and throughput measured on the board against the model's predictions.
- **Prerequisite:** buying a board; it starts only then.

**Connection to [vibra](https://github.com/elenasorrentino10/vibra)** (predictive maintenance of motors, edge AI).
- **What exists:** a shared concept. vibra needs int8 inference on a microcontroller next to the machine; this repo explains int8 quantization, how much accuracy it costs and why memory is usually the bottleneck.
- **What is planned:** vibra's v0.3 will quantize its int8 network with `oia.quant` and report the loss with the same metrics used here (accuracy, top-1 agreement, SQNR).
- **What is not claimed:** vibra does not run on this accelerator. The ESP32 is a general-purpose microcontroller; the systolic array modelled here is the architecture of dedicated accelerators such as the TPU or Gemmini.

## How to cite

If you reuse the simulator, the figures or the policy brief (for a talk, a report, a hackathon or a paper), please cite this repository. The work is archived on Zenodo with a permanent DOI: **[10.5281/zenodo.25871396](https://doi.org/10.5281/zenodo.25871396)** (all versions; version 0.1.0 is [10.5281/zenodo.25871397](https://doi.org/10.5281/zenodo.25871397)). GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX; the plain form is:

> Sorrentino, E. (2027). *open-inference-accelerator* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25871396

```bibtex
@software{sorrentino_open_inference_accelerator_2027,
  author  = {Sorrentino, Elena},
  title   = {open-inference-accelerator: a teaching simulator of an int8 systolic-array inference accelerator, with a policy brief on open hardware for science},
  year    = {2027},
  version = {0.1.0},
  doi     = {10.5281/zenodo.25871396},
  publisher = {Zenodo},
  url     = {https://github.com/elenasorrentino10/open-inference-accelerator}
}
```

The licences already require attribution: keep the MIT notice when you reuse code, and for the documentation and figures (CC BY 4.0) give credit, link the licence and say whether you changed anything.

## Licence

- Code (`src/`, `tests/`, `demo/`): [MIT](LICENSE).
- Documentation and figures (`docs/`): [CC BY 4.0](docs/LICENSE-docs).
- Cited works keep their own licences.
