# Towards an open inference accelerator for science: a policy brief

*Independent analysis written in answer to the Université de Genève challenge "Towards an Open Source GPU for Science" (Geneva AI Hackathon, 2nd edition, Swiss {ai} Weeks, 25–27 September 2026). Not affiliated with or submitted to the challenge. Version 0.1, January 2027. Licence: [CC BY 4.0](LICENSE-docs).*

**How to read this brief.** Every factual claim carries a numbered source ([S1], [S2], …), listed at the end. Sentences marked *Assessment* are the author's reasoning, not facts. No figure, organisation or commitment has been invented: where a number was not found in a source, the brief says so instead of estimating it.

---

## Summary

1. **The problem is real and documented.** Compute-intensive AI research is concentrating in industry; academic-only work on compute-heavy topics has declined as the compute gap grew [S1]. GPU software stacks are also a known source of run-to-run non-determinism [S2], which is a reproducibility problem for science.
2. **Inference is the right first target.** Inference of an already-trained model needs a much smaller feature set than a full GPU: integer matrix multiplication, accumulation, requantization, a few activation functions and a memory system [S3][S4]. Google's first TPU, an inference-only chip, was built around exactly this [S3].
3. **Most building blocks are already open.** Open accelerator generators (Gemmini [S5], VTA [S6], NVDLA [S7]), an open GPGPU (Vortex [S8]), open ISAs (RISC-V [S9]), open FPGA flows (Yosys/nextpnr [S10]), open ASIC flows (OpenROAD [S11]) and open process design kits (SKY130 [S12], IHP SG13G2 [S13]) exist. What is missing is an **integrated, maintained, science-oriented** stack and the institutions to sustain it.
4. **Geneva and Switzerland are a credible home.** CERN wrote the reference open-hardware licence [S14]; RISC-V International is incorporated in Switzerland [S9]; ETH Zurich co-leads one of the largest open RISC-V hardware efforts, PULP [S15]; and the federal SwissChips initiative funds chip design [S16].
5. **First credible target:** a small, documented int8 inference core with a cycle-level reference model (this repository's simulator), then RTL verified against it, then an FPGA board, then a shared-wafer tapeout. Section 9 turns this into a roadmap to the AI for Good Global Summit (Geneva, 21–24 June 2027 [S17]).

---

## 1. Which scientific applications benefit most?

**Facts.**
- **Real-time trigger and data reduction in physics.** hls4ml translates trained neural networks into FPGA firmware; its founding paper shows a jet-substructure classifier with latency on the order of 100 ns, inside the resource budget of modern FPGAs, for the LHC trigger [S18].
- **Fast ML across experimental science.** The Fast ML for Science community review covers ML in the real-time data-processing loop of experiments in several domains, together with the techniques and hardware needed to deploy it [S19].
- **Edge instruments.** Integer-only inference is designed for devices with no floating-point unit (microcontrollers, the Edge TPU) and cuts model memory by about 4x compared with 32-bit floats [S4][S20].

**Assessment.** Good candidates share four traits: (a) the model is **already trained** and changes rarely; (b) **latency or energy** matters more than peak throughput; (c) the data are **large or sensitive** and better processed where they are produced (detectors, telescopes, microscopes, field sensors, hospital devices); (d) **auditability** matters, because a published result depends on the inference step. The simulator in this repository uses a stand-in for this class: classifying 1-D spectra by their peaks (synthetic data).

**Not a good first target:** training large models, and workloads that depend on a mature floating-point GPU software ecosystem.

## 2. What minimum features are needed?

*Assessment, grounded in the TPU v1 design [S3] and the integer-only inference scheme [S4]:*

| Feature | Why it is needed | In this repo |
|---|---|---|
| int8 × int8 multiply, int32 accumulate | the core operation of quantized inference | `src/oia/systolic.py` |
| A spatial array of MACs (systolic or vector) | reuse each operand many times per memory read | `systolic.py` (weight-stationary) |
| Requantization (scale and saturate int32 → int8) | feed the next layer in int8 | `quant.requantize` |
| Activation functions (ReLU at minimum) | non-linearity between layers | `workloads.infer_int8` |
| On-chip scratchpad + DMA to DRAM | keep the array fed; DRAM bandwidth is the usual limit | `tiling.py`, `memory.py` (counters only) |
| Tiling and double buffering | run matrices larger than the array, hide weight loads | `tiling.gemm` |
| A host interface and a compiler path from a standard model format | make it usable by scientists | out of scope for v0.1 |
| A bit-exact reference model | make results **reproducible and checkable** | the simulator itself + tests |

The TPU v1 is a useful scale reference: a 65,536-MAC 8-bit matrix unit with 28 MiB of on-chip memory [S3]. A first open core should be several orders of magnitude smaller (for example 8×8 to 32×32 MACs), which is what an FPGA or a shared-wafer tile can host.

**Why integer-only arithmetic helps reproducibility.** Integer addition is associative, so an int32 accumulation gives the same bits whatever the order of operations. Floating-point accumulation is not associative, which is one root cause of GPU non-determinism [S2]. *Assessment:* for science, this is a reason to prefer integer datapaths, not just a cost saving.

## 3. Which open-chip projects, architectures and toolchains exist?

| Layer | Project | What it offers | Source |
|---|---|---|---|
| Accelerator architecture | Gemmini (UC Berkeley) | open systolic-array generator for DNN inference, RISC-V integrated, fabricated in test SoCs | [S5] |
| | VTA (Apache TVM) | open GEMM-core accelerator with a full compiler stack, FPGA deployment | [S6] |
| | NVDLA (NVIDIA) | Verilog, C model, compiler and drivers under NVIDIA's own licence with a royalty-free patent grant, **not** a standard OSI licence | [S7] |
| | FINN (AMD Research) | framework that generates dataflow accelerators for quantized networks on AMD FPGAs | [S21] |
| Open GPU | Vortex (Georgia Tech) | RISC-V-based GPGPU running OpenCL on FPGA; six new instructions over standard RISC-V | [S8] |
| ISA and cores | RISC-V; PULP (ETH Zurich + University of Bologna); OpenHW Foundation CORE-V; CHIPS Alliance | open ISA; open cores and many-core clusters | [S9][S15][S22][S23] |
| ML → hardware | hls4ml | trained network → FPGA firmware through HLS | [S18] |
| FPGA flow | Yosys + nextpnr (iCE40 via IceStorm, ECP5 via Trellis) | fully open synthesis, place and route for some commercial FPGAs | [S10] |
| ASIC flow | OpenROAD | autonomous open RTL-to-GDSII flow, supports open PDKs | [S11] |
| Process design kits | SkyWater SKY130 (Apache 2.0, 2020); GF180MCU (2022); IHP SG13G2 (Apache 2.0) | open PDKs that make a tapeout with open tools possible | [S12][S13] |

*Assessment:* the gap is not any single block but the integration: a documented path from a trained model to a verified, fabricated, open accelerator, maintained for scientific users.

## 4. How to prototype on an FPGA?

*Assessment, with the tools above:*
1. **Reference model first.** A bit-exact, cycle-level model (this repo) defines the expected output of every cycle. This is what makes later RTL checkable.
2. **RTL of one processing element, then the array**, verified against the model with an open simulator (for example Verilator with cocotb) in CI. No board is needed yet.
3. **Small open-toolchain FPGA** (Lattice iCE40 or ECP5 with Yosys + nextpnr [S10]): fully open, so the bitstream itself is reproducible, but small.
4. **Larger vendor FPGA** for realistic sizes, accepting proprietary tools for that step, as hls4ml, FINN and Vortex do today [S8][S18][S21].
5. **Benchmark** against the reference model (bit-exactness) and against a CPU (throughput per watt), reporting utilization honestly.

## 5. What are the technical, legal, financial and manufacturing barriers?

| Barrier | Evidence | Possible solution (*assessment*) |
|---|---|---|
| **Technical: verification** | open flows exist, but verified, documented IP is the scarce part [S11][S23] | bit-exact reference models, shared testbenches, CI on every change |
| **Technical: software stack** | GPU-class usability needs compilers and drivers; VTA and NVDLA show the size of that effort [S6][S7] | target one standard model format and a narrow operator set first |
| **Legal: licences** | hardware needs hardware-specific licences; CERN-OHL v2 comes in permissive, weakly and strongly reciprocal variants, all OSI-approved [S14]; NVDLA's custom licence shows the alternative [S7] | choose the licence family at the start; CERN-OHL-W or -P for the RTL |
| **Legal: export controls** | US rules since October 2022 restrict advanced computing chips and tools to some destinations [S24] | a small, older-node inference core sits far from those thresholds; still needs a legal check before tapeout |
| **Legal: PDK access** | open PDKs removed NDAs for a few older nodes only [S12][S13] | design for open nodes (130–180 nm) first |
| **Financial** | academic compute gap [S1]; the Chips Act design platform and SwissChips are new public funding channels [S16][S25] | apply as a consortium, not as a single lab |
| **Manufacturing** | community shuttles are fragile: Efabless, the back end of Tiny Tapeout, shut down in early 2025 [S26]; EUROPRACTICE offers academic multi-project wafer runs in Europe [S27] | plan for two fabrication routes (for example EUROPRACTICE and an open-PDK shuttle) |

## 6. Which organisations should be involved?

*Listed because their public role matches a need, not because any of them has endorsed this project.*

- **Science users:** CERN and the Fast ML for Science community [S18][S19]; University of Geneva research groups (challenge owner).
- **Open hardware and ISA:** RISC-V International (Zurich) [S9]; PULP platform (ETH Zurich, University of Bologna) [S15]; OpenHW Foundation (Eclipse) [S22]; CHIPS Alliance (Linux Foundation) [S23].
- **Tooling and PDKs:** OpenROAD [S11]; YosysHQ [S10]; IHP (open PDK, Europe) [S13]; SkyWater/Google (SKY130) [S12].
- **Fabrication access:** EUROPRACTICE [S27]; Tiny Tapeout [S26].
- **Funding and policy:** SwissChips (SERI, ETH Zurich, EPFL, CSEM) [S16]; Chips Joint Undertaking / Chips for Europe [S25]; ITU's AI for Good as a convening venue [S17].

## 7. Standards, governance and funding

- **Licensing standard:** CERN-OHL v2 for hardware [S14]; MIT or Apache 2.0 for software, as most projects above use.
- **Interface standards:** the RISC-V ISA for the host and control [S9]; a standard model format at the compiler input (*assessment*: ONNX is the obvious candidate; not yet verified against scientific users' needs).
- **Governance (*assessment*):** a neutral foundation model (as RISC-V International, OpenHW/Eclipse and CHIPS Alliance do [S9][S22][S23]), with a technical steering committee, public roadmaps and an IP-contribution policy. A science-facing project could live inside an existing foundation rather than create a new one.
- **Funding:** SwissChips: SERI plans CHF 26 million for chip design, with a further CHF 7.8 million from ETH Zurich, EPFL and CSEM [S16]. EU Chips Act (Regulation (EU) 2023/1781) with its design platform and pilot lines [S25] (Swiss eligibility depends on association status; to be checked). On 3 June 2026 the Commission proposed a "Chips Act 2.0" (COM(2026) 504) that would repeal and replace the 2023 Regulation while keeping its three-pillar structure; it is still in the ordinary legislative procedure, so the funding instruments may change [S28]. DARPA funded OpenROAD's start in 2018 [S11], a precedent for public money building open tools.

## 8. Roadmap from FPGA to silicon

| Stage | Output | Gate to the next stage |
|---|---|---|
| 0. Reference model | cycle-level, bit-exact simulator (**this repo, v0.1**) | tests green, results reproducible from a seed |
| 1. RTL in simulation | Verilog PE and array, Verilator/cocotb against stage 0 | bit-exact on random and real layers |
| 2. Open FPGA | iCE40/ECP5 with Yosys + nextpnr | runs one scientific model end to end |
| 3. Larger FPGA | realistic array size, host link, compiler for a small operator set | throughput per watt measured against a CPU |
| 4. Shared-wafer tapeout | a tile on an open PDK (SKY130, GF180 or IHP SG13G2) via a shuttle | silicon works, design and measurements published |
| 5. Dedicated run | larger die through an academic MPW service | a user community exists |

## 9. Hackathon outcomes, answered

| Outcome asked | Answer in this brief |
|---|---|
| Arguments in favour | Summary points 1–4; section 1 |
| A first credible target, with a demo | Stage 0 of section 8: the simulator, figures and GIF in this repository |
| Stakeholders and initiatives | Section 6 |
| Barriers and solutions | Section 5 |
| Roadmap for AI for Good (21–24 June 2027 [S17]) | By June 2027, stages 0–1 (reference model, verified RTL) plus a written FPGA plan are realistic for a small team; stages 2–5 need a board, money and partners (*assessment*) |
| Community on DoraHacks | Out of scope: the author did not take part in the hackathon |

---

## Sources

- [S1] Besiroglu, T. et al. (2024). *The Compute Divide in Machine Learning: A Threat to Academic Contribution and Scrutiny?* arXiv:2401.02452. https://arxiv.org/abs/2401.02452
- [S2] PyTorch documentation, *Reproducibility / Randomness* notes (atomic operations and non-associative floating-point addition as a source of non-determinism). https://docs.pytorch.org/1.5.1/notes/randomness.html
- [S3] Jouppi, N. et al. (2017). *In-Datacenter Performance Analysis of a Tensor Processing Unit.* ISCA 2017. arXiv:1704.04760. https://arxiv.org/abs/1704.04760
- [S4] Jacob, B. et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. arXiv:1712.05877. https://arxiv.org/abs/1712.05877
- [S5] Genc, H. et al. (2021). *Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration.* DAC 2021. arXiv:1911.09925. https://github.com/ucb-bar/gemmini
- [S6] Moreau, T. et al. *VTA: An Open Hardware-Software Stack for Deep Learning.* arXiv:1807.04188; Apache TVM VTA documentation. https://tvm.apache.org/docs/topic/vta/index.html
- [S7] NVDLA: *NVIDIA Open NVDLA License and Agreement v1.0* and NVDLA Primer. https://nvdla.org/license.html
- [S8] Tine, B. et al. (2021). *Vortex: Extending the RISC-V ISA for GPGPU and 3D-Graphics Research.* MICRO 2021. arXiv:2110.10857. https://github.com/vortexgpgpu/vortex
- [S9] RISC-V International, *About* and FAQ (incorporation moved to Switzerland in 2020). https://riscv.org/about/
- [S10] YosysHQ nextpnr README (iCE40 via Project IceStorm, ECP5 via Project Trellis). https://github.com/YosysHQ/nextpnr
- [S11] OpenROAD Project documentation and Ajayi, T. et al., *The OpenROAD Project* (DARPA IDEA, launched 2018). https://openroad.readthedocs.io/
- [S12] Google / SkyWater, *SkyWater Open Source PDK* (SKY130, Apache 2.0); Google Open Source Blog on GF180MCU (2022). https://github.com/google/skywater-pdk
- [S13] IHP, *130nm BiCMOS Open Source PDK* (SG13G2, Apache 2.0). https://github.com/IHP-GmbH/IHP-Open-PDK
- [S14] Open Source Initiative, *CERN Open Hardware Licence Version 2* (-P, -W, -S). https://opensource.org/license/cern-ohl-w
- [S15] PULP Platform, *About PULP* (ETH Zurich and University of Bologna, since 2013). https://pulp-platform.org/projectinfo.html
- [S16] Swissinfo, *Switzerland hosts "CERN of semiconductor research"*; EPFL, *SwissChips: a national project in full swing*. https://www.swissinfo.ch/eng/swiss-ai/switzerland-hosts-cern-of-semiconductor-research/91015332 · https://www.epfl.ch/labs/esl/swisschips-a-national-project-in-full-swing/
- [S17] ITU, *The next chapter for AI in Geneva* (AI for Good Global Summit, 21–24 June 2027, Palexpo). https://www.itu.int/hub/2026/11/the-next-chapter-for-ai-in-geneva/
- [S18] Duarte, J. et al. (2018). *Fast inference of deep neural networks in FPGAs for particle physics.* JINST 13 P07027. arXiv:1804.06913. https://arxiv.org/abs/1804.06913
- [S19] Deiana, A. M., Tran, N. et al. (2022). *Applications and Techniques for Fast Machine Learning in Science.* Frontiers in Big Data 5:787421. https://doi.org/10.3389/fdata.2022.787421
- [S20] Google AI Edge, *Post-training integer quantization* (integer-only models for the Edge TPU and microcontrollers). https://developers.google.com/edge/litert/models/post_training_integer_quant
- [S21] Umuroglu, Y. et al. (2017). *FINN: A Framework for Fast, Scalable Binarized Neural Network Inference.* arXiv:1612.07119; FINN repository. https://github.com/Xilinx/finn
- [S22] Eclipse Foundation, *OpenHW Group to Join the Eclipse Foundation* (October 2024). https://newsroom.eclipse.org/node/40974
- [S23] Linux Foundation, *Linux Foundation to Host CHIPS Alliance Project* (2019). https://www.linuxfoundation.org/press-release/linux-foundation-to-host-chips-alliance-project-to-propel-industry-innovation-through-open-source-cpu-chip-and-soc-design/
- [S24] US Bureau of Industry and Security, *Commerce Implements New Export Controls on Advanced Computing and Semiconductor Manufacturing Items to the PRC* (7 October 2022). https://www.bis.gov/press-release/commerce-implements-new-export-controls-advanced-computing-semiconductor-manufacturing-items-peoples
- [S25] Regulation (EU) 2023/1781 (European Chips Act); Chips JU, *Chips for Europe Initiative*. https://eur-lex.europa.eu/eli/reg/2023/1781 · https://www.chips-ju.europa.eu/Chips-for-Europe
- [S26] Tiny Tapeout, *Efabless shuts down – Tiny Tapeout will continue* (2025). https://tinytapeout.com/news/efabless-shutsdown/
- [S27] EUROPRACTICE, *About us* (academic MPW prototyping and CAD access). https://www.europractice.stfc.ac.uk/about/about_us.html

- [S28] European Commission, Proposal COM(2026) 504 final, *on a framework of measures for strengthening the Union's semiconductor ecosystem, repealing Regulation (EU) 2023/1781 (Chips Act 2.0)*, 3 June 2026, procedure 2026/0139(COD); European Parliament, Legislative Train, *Chips Act 2.0*. https://www.europarl.europa.eu/legislative-train/package-tech-sovereignty-package/file-chips-act-ii

*Sources checked in January 2027. Project status (licences, shuttles, funding) changes quickly: re-check before quoting.*
