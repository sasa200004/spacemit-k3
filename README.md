# K3 Ozaki Scheme

Reference implementation and IME qualification probe for evaluating the Ozaki scheme on SpacemiT K3's X100/A100 configuration.

The current goal is not to produce benchmark numbers first, but to determine bitwise whether the A100's `vmadot` can serve as an error-free INT8 GEMM primitive for Ozaki-II.

## Current Focus: Ozaki-I INT8

Ozaki-I is prioritized over Ozaki-II as its implementation and error analysis are more mature. The recommended candidate is the **H variant**, which combines round-to-nearest slice splitting with groupwise INT32 accumulation.

- 8 slices require 36 INT8 GEMMs. At K=16,384, FP64 reductions can be cut from 36 to 8.
- H is not always more accurate than bitmask splitting; BM/RN/EF/H are all compared on identical inputs.
- A100 workers own output tiles rather than slice pairs, accumulating same-weight products into local INT32 registers.
- Details are in the [Ozaki-I INT8 plan](docs/ozaki1-int8-plan-ja.md) (Japanese).

## IME Conclusions

- The published IME specification's `vmadot` takes signed INT8 inputs with an INT32 accumulator.
- At A100 VLEN=1024, the INT8 tile is 8×8×16; one instruction performs 1024 MACs = 2048 ops.
- The same specification's FP8 `vfmadot` uses FP16 accumulation. Since it does not satisfy the FP32 accumulation assumed by the 2026 FP8 Ozaki-II paper, the INT8 path is prioritized on K3.
- The specification does not define INT32 overflow behavior; the probe measures wrap/saturate/other empirically.
- Published IME examples use fixed tiles only; no optimized GEMM API for arbitrary shapes has been confirmed. The initial implementation uses a custom blocked GEMM built on the 8×8×16 primitive.
- 60 TOPS, when cross-referenced with the published tile table and 2 GHz × 8 cores, is consistent with the INT4 theoretical limit (~65.5 TOPS). The equivalent INT8 limit is ~32.8 TOPS. This is an inference from the published specification; the probe will confirm it empirically.

## Contents

- `reference/ozaki2_ref.py` — Dependency-free Ozaki-II/CRT CPU oracle
- `reference/ozaki1_ref.py` — Ozaki-I INT8 oracle/planner with BM/RN/EF/H comparison
- `experiments/ozaki1_sweep.py` — CSV sweep for accuracy, GEMM count, and reduction count
- `probe/ozaki_ime_probe.c` — A100 8×8×16 `vmadot` exactness/overflow/throughput probe
- `tests/test_reference.py` — Tests for CRT, signed modulo, FP64-class precision, INT32 bounds
- `docs/experiment-plan-ja.md` — Implementation phases, pass criteria, performance model, cluster strategy (Japanese)
- `docs/ozaki1-int8-plan-ja.md` — Ozaki-I INT8 main experiment plan (Japanese)
- `docs/ozaki1-cpu-results-ja.md` — Initial accuracy sweep results from 16×16 CPU oracle (Japanese)
- `scripts/run_on_k3.sh` — Metadata and single/multi-process result collection on K3

## Local Reference Tests

    python -m unittest discover -s tests -v
    python -m reference.ozaki1_ref --size 8 --slices 8 --phi 4 --split nearest
    python -m experiments.ozaki1_sweep --size 8 --slices 7,8,9 --phis 0,4 --seeds 1
    python -m reference.ozaki2_ref --size 8 --moduli 14 --seed 1

## Running the Probe on K3

Build with the SpaceMIT IME-aware assembler and transfer to the A100 before RVV state initialization. X100 and A100 have different VLENs; core migration after initialization is forbidden.

    make k3
    ai ./build/ozaki_ime_probe --repeats 100000000
    sh scripts/run_on_k3.sh

The probe exits with status 77 unless VLENB=128. If the assembler does not recognize `vmadot`, specify the official IME toolchain:

    make k3 CC=/path/to/riscv64-unknown-linux-gnu-gcc

## References

- [Ozaki Scheme II (2025)](https://arxiv.org/abs/2504.08009)
- [DGEMM on Integer Matrix Multiplication Unit](https://arxiv.org/abs/2306.11975)
- [Ozaki-I INT8 performance enhancement](https://arxiv.org/abs/2409.13313)
- [ozIMMU](https://github.com/enp1s0/ozIMMU)
- [accelerator_for_ozIMMU](https://github.com/RIKEN-RCCS/accelerator_for_ozIMMU)
- [Ozaki-II error analysis (2026)](https://arxiv.org/abs/2602.02549)
- [FP8 Ozaki-II (2026)](https://arxiv.org/abs/2603.10634)
- [SpaceMIT RISC-V IME specification](https://github.com/spacemit-com/riscv-ime-extension-spec)
- [K3 A100 process launcher](https://github.com/brucehoult/k3_ai)
