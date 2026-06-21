# SpacemiT K3 x Ozaki-II Implementation / Experiment Plan

Updated: 2026-06-21

## 1. Summary of Judgment

The K3 is promising as a research target for Ozaki-II. However, the reason is not simply that it has 60 TOPS.
The essence lies in the fact that the X100 and A100 on the same SoC can handle shared memory as ordinary Linux processes, with the X100 handling quantization and CRT, and the A100 handling low-precision GEMM.

What should be implemented first is not a full DGEMM, but an 8x8x16 probe that measures A100's vmadot suitability in a way that allows rejection.
If this fails, there is no point in optimizing the entire Ozaki-II.

The priority order is: INT8 Ozaki-II, INT8 Ozaki-I, FP8 investigation. In the published IME specification, the accumulator for FP8 input is FP16, which does not satisfy the requirement for error-free accumulation into FP32 of the E4M3 input from the FP8 Ozaki-II paper. Unless an unpublished FP32 accumulation mode is found, the K3 FP8 version will be judged as a dead end.

## 2. Facts Determined from Public Information

| Item | Published Specification | Ozaki Suitability |
|---|---|---|
| signed INT8 x INT8 | vmadot | Yes |
| accumulator | INT32, output to two consecutive vector registers | Yes |
| A100 VLEN | 1024 bit | 8x8x16 INT8 tile |
| integer rounding | product is integer. No rounding before overflow | Yes |
| overflow | No explicit mention of wrap/saturate in spec | Must probe on real hardware |
| FP8 | Listed as vfmadot input | Yes |
| FP8 accumulator | FP16 | Insufficient for FP8 Ozaki-II |
| arbitrary shape GEMM | Published example only fixed 4x4x8 | Custom blocking needed |
| A100 launch | /proc/set_ai_thread, examples using ai/aix exist | Needs separate process |

The IME document is designated as a proposal, and the latest commit of the published example is 2025-11-18. Whether the K3 silicon, kernel, and assembler implement the same version will be verified on actual hardware.

## 3. Reinterpretation of 60 TOPS

According to the published IME tile table, at VLEN=1024, the computational volume is as follows.

| Input | tile | MAC/instruction | ops/instruction |
|---|---:|---:|---:|
| INT4 | 8x8x32 | 2048 | 4096 |
| INT8 | 8x8x16 | 1024 | 2048 |
| INT16 | 8x8x8 | 512 | 1024 |

Assuming 1 instruction/cycle, 2.0 GHz, and 8 A100 cores, INT4 yields 65.536 TOPS, and INT8 yields 32.768 TOPS. Therefore, it is natural to view the claimed 60 TOPS as an INT4 value.
This is an inference from the specification, so we will measure the single-core issue rate and 8-process aggregate on actual hardware.

## 4. Phase 0: IME Qualification

`probe/ozaki_ime_probe.c` outputs the following in CSV format.

1. Verification that vlenb == 128. Reject erroneous execution on X100.
2. Lane mapping. Compare A/B packing and 8x8 output order against a scalar oracle.
3. Signed random. Bitwise comparison of 7 accumulations including negative numbers.
4. Just before overflow of the maximum positive value. Compare (-128 * -128) * 16 * 8191.
5. Classify 8192/8193 iterations into wrap32, saturate32, or other.
6. Measure vmadot instruction limit by repeated execution on the same register tile.

### Gate Q0

- Builds successfully and does not cause an illegal instruction on the A100.
- vlenb == 128.
- Lane mapping, signed random, and just-before-overflow match bitwise across all 64 lanes.

Wrap after overflow is not a mandatory condition. This is because the Ozaki kernel does not cause overflow.
However, if the behavior is "other", the safety margin is increased, and INT32 is saved after each K blocking.

The worst-case value of INT8 centered residue is 128, so for dot length k, the safety condition is as follows.

    k * 128 * 128 <= INT32_MAX
    k < 2^17

For k >= 2^17, use K blocking along with INT64 or mod-p reduction between blocks.

## 5. Phase 1: Single Residue GEMM

The 8x8x16 microkernel is divided into the following three layers.

    pack A: row-major 8x16
    pack B: conventional KxN -> N-major 8x16
    vmadot: INT8 x INT8 -> INT32, K block accumulation
    unpack/reduce: INT32 -> residue modulo p (UINT8)

It is important not to mix measurements.

- kernel-only: L1 resident, pre-packed, timer covers only vmadot
- packed GEMM: arbitrary M/N/K, pre-packed
- end-to-end residue: centered modulo conversion, pack, GEMM, mod-p reduction
- eight-core: launch 8 A100 processes, divide the output tile

Initial shapes: measure M,N={8,64,256,1024}, K={16,64,256,1024,4096,16384}, and also bitwise compare the fractional shape 13x29x37 with a scalar tail.

### Gate Q1

- Bitwise match with scalar INT64 oracle for all shapes and moduli.
- Confirm that +128 maps to INT8 -128 for p=256.
- Report packing-included and kernel-only separately.
- Record the 8-process aggregate scale relative to single process and the LPDDR bandwidth saturation point.

## 6. Phase 2: Ozaki-II End-to-End

Initially, only fast scaling is implemented. Choose a power-of-two scale for each input row A and output column B, and convert FP64 inputs to integers. For each modulus, create a centered INT8 residue and pass it to the A100.

CRT is not implemented using simple FP64 addition. The products of 14/15/16 moduli are 111/118/126 bits respectively, which can be handled with 2 limbs (128 bits). 17 or more moduli exceed 133 bits, requiring 3 limbs.
The reference implementation uses Python arbitrary integers; the K3 implementation uses signed multi-limb or Garner reconstruction.

    X100 producer                 A100 workers                 X100 consumer
    scale/trunc
    centered residue A/B  ->      packed INT8 GEMM      ->     INT32 mod p
    double buffer                                                incremental CRT
                                                                inverse scaling

The same thread is not migrated between X100 and A100. The X100 producer/consumer and A100 workers are separate processes, connected via shared memory ring, sequence numbers, and release/acquire semantics. VLEN-dependent dispatch decisions must not be made before core migration.

### Accuracy Datasets

- Normal random numbers
- Uniform random numbers
- Matrices with strong cancellation from alternating signs
- Exponent spans phi={0,0.25,0.5,0.75,1.0}
- Sparse density={1,0.1,0.01}
- Identity, diagonal, rank-1
- Shapes where K crosses the 16 boundary and the 2^17 boundary

Metrics include not only elementwise relative error, but also ||C-Cref||inf / ||Cref||inf (robust to zero/cancellation), ULP histogram, and maximum absolute error.
For reference: MPFR for small sizes, FP64 fsum/long accumulator for normal sizes.

### Performance Model

The end-to-end time for N residue channels is decomposed as follows.

    T = Tscale + Tquant(N) + N * 2MNK / P_INT8
        + Treduce(N) + T_CRT(N) + Tinverse
    P_equiv_FP64 = 2MNK / T

Comparison targets: X100 native DGEMM, X100 RVV tuned GEMM, A100 scalar/RVV INT8, and Ozaki-I. Do not directly compare kernel-only TOPS with native FP64.

### Gate Q2

- Bitwise integer reconstruction agreement with the reference implementation for 14--16 moduli.
- Normwise error comparable to native FP64 for the target distributions.
- Show the region where it is faster than native FP64 as a phase diagram of M/N/K.
- If power consumption measurement is possible, include GFLOP-equivalent/J as well.

## 7. Memory Strategy

Storing all residues as in the paper-style approach is heavy for the K3, so two modes are used.

- streaming mode: Hold only 1--2 channels of A/B residue. Suitable for single-shot GEMM.
- resident mode: Pre-quantize N channels and keep them resident when the same A/B is reused.

Outputs are not kept as INT32; instead, mod-p is applied immediately after each channel's GEMM to reduce to UINT8.
By processing sequentially up to CRT, there is no need to simultaneously hold N INT32 outputs.

## 8. Re-evaluation of Cluster Approach

The approach of assigning residue channels to nodes is easy to implement, but requires sending at least N bytes of residue per final result element to the coordinator. For N=16 and a 16384×16384 matrix, this is approximately 4.29 GB, and even at 10GbE line rate alone takes 3.4 seconds or more (excluding protocol/contention).

The recommended priority order is as follows.

1. Assign independent GEMM batches to nodes. Scales best with no communication.
2. Assign output tiles to nodes. Each node completes all residues and CRT, returning only the final FP64 8 bytes/element.
3. Residue channel division. Limited to bring-up, redundancy checks, and cases of insufficient memory within a node.

The output tile approach requires A/B to reside on each node, but reduces communication from N bytes/element (residue method) to 8 bytes/element. Furthermore, if subsequent processing involves trace, norm, reduction, or solver update, processing within the node without returning the matrix itself is the best configuration.

Check residues can be used for computation error detection, but are separate from guarantees of floating-point quantization errors. Since the same IME bug could potentially appear commonly across all channels, periodic X100 scalar spot-checks are used in combination.

## 9. Metadata That Must Be Saved with Experiment Results

- Board/RAM, kernel, firmware, compiler/binutils commit
- IME spec/toolchain version
- X100/A100 frequency governor, temperature, power, throttling
- vlenb, process count, CPU configuration
- M/N/K, complete list of moduli, scaling mode, K block
- pack/quant/GEMM/reduce/CRT/inverse individual times
- Number of warm-ups, number of trials, median/p5/p95
- Checksum, bitwise pass/fail, overflow classification

Since the modulus list differs from the paper version, save not only the count but the values themselves in the results.
