# Architecture

*Licence: [CC BY 4.0](LICENSE-docs).*

## 1. One processing element (PE)

Each PE holds one int8 weight. Every cycle it takes the int8 activation from its left neighbour and the int32 partial sum from the PE above, computes `psum + w * a`, and hands the activation to the right and the new sum downwards.

```mermaid
flowchart LR
    A_in["activation a<br/>(int8, from left)"] --> MUL(("×"))
    W["stationary weight w<br/>(int8, loaded once per tile)"] --> MUL
    MUL --> ADD(("+"))
    P_in["partial sum<br/>(int32, from above)"] --> ADD
    ADD --> P_out["partial sum<br/>(int32, to PE below)"]
    A_in -. "one cycle later" .-> A_out["activation a<br/>(to PE on the right)"]
```

## 2. The array and its timing

For one tile, with X of size M×K (inputs) and W of size K×N (weights, K ≤ rows, N ≤ columns):

| Phase | Cycles | What happens |
|---|---|---|
| Weight load | K | one row of weights shifted in per cycle |
| Fill | K + N − 2 (shared with steady state) | the diagonal wavefront reaches the far corner |
| Steady state | ≈ M | every used PE does one useful MAC per cycle |
| Drain | part of K + N − 2 | the last sums leave the bottom row |
| **Compute total** | **M + K + N − 2** | checked cycle by cycle by `tests/test_systolic.py` |

Utilization = useful MACs / (cycles × PEs). It is low when M is small (batch 1): the fill and drain overhead is not amortised. That is the main reason inference accelerators like batching, and the reason the TPU v1 paper reports low utilisation on some workloads.

```mermaid
flowchart TB
    subgraph Array["R x C weight-stationary array"]
      direction LR
      PE00["PE"] --> PE01["PE"] --> PE02["PE"]
      PE10["PE"] --> PE11["PE"] --> PE12["PE"]
      PE20["PE"] --> PE21["PE"] --> PE22["PE"]
      PE00 --> PE10 --> PE20
      PE01 --> PE11 --> PE21
      PE02 --> PE12 --> PE22
    end
    X["input rows X<br/>skewed: row i enters i cycles late"] --> PE00
    X --> PE10
    X --> PE20
    PE20 --> Y["int32 results, one column per output"]
    PE21 --> Y
    PE22 --> Y
```

## 3. Software modules

```mermaid
flowchart LR
    WL["workloads.py<br/>synthetic spectra, trained MLP"] --> Q["quant.py<br/>scales, int8, requantize, SQNR"]
    Q --> T["tiling.py<br/>tiles, double buffering, SRAM/DRAM bytes"]
    T --> S["systolic.py<br/>cycle-level PE array"]
    T --> M["memory.py<br/>roofline"]
    S --> F["figures.py<br/>PNG light/dark + results.json"]
    M --> F
    F --> D["demo/<br/>diagram.html → gif.mjs → gif.py"]
```

## 4. Memory model and its limits

- DRAM holds X, W and the int8 output; every DRAM byte moves once (scratchpad assumed large enough).
- SRAM traffic counts weight-tile reads, re-reads of X per column tile, and int32 partial-sum writes and read-backs per K tile.
- DRAM bandwidth is a parameter (`BYTES_PER_CYCLE = 16` in the figures), not a measured value.
- Not modelled: bank conflicts, DMA latency, refresh, energy per access, clock frequency. Cycle counts are exact for the modelled datapath, not for a real chip.

## 5. From this model to hardware

```mermaid
flowchart LR
    S0["v0.1<br/>cycle-level reference<br/>(this repo)"] --> S1["v0.2<br/>Verilog PE + array<br/>Verilator/cocotb vs v0.1"]
    S1 --> S2["v0.3<br/>open FPGA flow<br/>iCE40/ECP5, Yosys + nextpnr"]
    S2 --> S3["later<br/>larger FPGA, host link,<br/>compiler for a few operators"]
    S3 --> S4["later<br/>shared-wafer tile<br/>on an open PDK"]
```
