# Detailed Design and Experiment Plan for Ozaki-I INT8 for SpacemiT K3

Updated: 2026-06-21

## 1. Recommended Implementation

The first implementation for K3 will use the H variant of Ozaki-I.

- **Split**: FP64 round-to-nearest-even signed INT8 slice extraction
- **Low-precision product**: A100 vmadot, INT8 x INT8 -> INT32
- **Product selection**: Triangular region where slice index i+j <= S+1
- **Intermediate accumulation**: Groupwise addition within INT32 accumulator for the same i+j
- **Final accumulation**: X100 INT32 -> FP64, power-of-2 scale, FP64 reduction

For inputs where H does not show accuracy benefits, it can be switched to EF (bitmask split + groupwise accumulation).
The published paper does not guarantee that RN/H is always superior; rather, it tends to be able to reduce the number of slices needed for the same accuracy by one. Therefore, BM, RN, EF, and H are all compared on the same inputs.

## 2. Algorithm

Let the inner dimension be K and the effective number of bits of the INT32 accumulator be 31. Then the number of bits per slice is:

    beta = min(7, floor((31 - ceil(log2 K)) / 2))

Let the shared scale per row be mu_i and the shared scale per column be nu_j:

    A ~= diag(mu) * sum_s 2^(-beta*s) A_s
    B ~= sum_t 2^(-beta*t) B_t * diag(nu)

where A_s and B_t are signed INT8. The fast mode with S slices computes:

    C ~= sum_(s+t<S) diag(mu) A_s B_t diag(nu) 2^(-beta*(s+t))

The number of INT8 GEMMs is S(S+1)/2.

### BM

Truncate beta bits starting from the shared exponent position. It is fast and easy to predict, but wastes effective bits at slice boundaries, and may have larger truncation error than RN for the same S.

### RN

Extract each slice with round-to-nearest-even, passing the residual to the next slice. Negative correction digits may also occur. The split processing is heavier than BM. In simple RN, the scale per slice can vary, making it difficult to consolidate FP64 reductions.

### EF

Maintains BM while consolidating A_s B_t with the same g=s+t into the INT32 accumulator. Since all terms share the same scale, they can be converted to FP64 only once per group.

### H

Combines RN splitting with EF using a common geometric series scale. The primary candidate for K3.

## 3. INT32 Groupwise Accumulation Boundaries

The maximum number r of GEMMs with the same weight that can be safely accumulated together is conservatively:

    r = max(1, 2^(31 - 2*beta - ceil(log2 K)))

| K | beta | r |
|---:|---:|---:|
| 1,024 | 7 | 128 |
| 4,096 | 7 | 32 |
| 16,384 | 7 | 8 |
| 65,536 | 7 | 2 |
| 131,072 | 7 | 1 |
| 262,144 | 6 | 2 |

When r=1, EF provides no reduction benefit. Introducing K blocking increases r, but also increases inter-block reduction and changes vmadot utilization, so both the full-K and K-blocked approaches will be measured.

In the public accelerator implementation, there are places where count-trailing-zeros is used to compute ceil(log2 K) for non-power-of-two K. This does not yield the correct ceil(log2 K) for general K, so the K3 version will use integer bit_length, and include K=1000, 4095, 4097, etc. in boundary tests.

## 4. Number of GEMMs and FP64 Reductions

| S | INT8 GEMM | Normal FP64 reduction | EF/H reduction (K=16,384) | EF/H reduction (K=65,536) |
|---:|---:|---:|---:|---:|
| 6 | 21 | 21 | 6 | 12 |
| 7 | 28 | 28 | 7 | 16 |
| 8 | 36 | 36 | 8 | 20 |
| 9 | 45 | 45 | 10 | 25 |
| 10 | 55 | 55 | 12 | 30 |

If H can reduce by 1 slice compared to BM, going from 9 -> 8 slices reduces the number of GEMMs from 45 -> 36 and slice memory from 9/8 to 8/9. Furthermore, for K=16,384, FP64 reduction goes from 45 -> 8.

## 5. Process Configuration within K3

The same thread does not move between X100 and A100.

    X100 splitter processes
      row/column max exponent
      BM or H slice extraction
      A/B slice packing
              |
              | shared-memory queues
              v
    A100 workers (8 processes)
      output tile ownership
      for g = 0..S-1
        clear INT32 tile
        accumulate A_s B_(g-s), chunked by r
        publish completed INT32 group tile
              |
              v
    X100 reducer processes
      exact INT32 -> FP64 conversion
      row scale * column scale * 2^(-beta*g)
      S-group FP64 accumulation
      alpha*C_ozaki + beta*C_input

The A100 worker owns output tiles rather than slice pairs. Assigning pairs within the same group to different cores would require inter-core reduction of INT32 group results, which would negate the benefits of EF.

## 6. Slice Layout

Since Ozaki-I reuses each slice multiple times, unlike Ozaki-II, all slices are resident in memory by default.

- **A_s**: Prioritize output-row tiles, packed into 8x16 vmadot A panels
- **B_s**: Prioritize output-column tiles, pre-transposed from standard KxN to N-major 8x16 panels
- **Slice index**: Placed at the outermost loop; A/B panels within the same g are read sequentially
- **128-byte alignment, zero panel padding**
- **K tail**: Zero-padded up to 16
- **M/N tail**: Scalar/RVV cleanup or maskability measured separately

The byte count for slice storage alone is:

    W_slices = S * (M*K + K*N)

To this are added FP64 input (16 MK), INT32 group tiles, FP64 accumulator, and packing buffers. When performing multiple GEMMs with the same A/B, slices remain resident. Even when memory is tight for a single GEMM, simple streaming is disadvantageous due to slice reuse within the triangular region, so M/N output tiling is prioritized.

## 7. Experimental Stages

### O1: Splitter Oracle

- Reconstruct BM/H slices and measure the difference from FP64 input in bits/ULP.
- Includes exponent span, subnormals, signed zero, max/min normals.
- Verify that row A and column B correctly have different shared exponents.
- Try all S=6..12, beta=1..7.

The current Python oracle stores the slice scale itself as binary64, so it explicitly rejects scales that are 2^(-beta) below the smallest subnormal, as well as next-power-of-two values exceeding the largest finite value. The K3 production version will store the scale as a signed integer base-2 exponent rather than an FP64 value, handling both of these edge cases.

### O2: Slice GEMM Exactness

- Bitwise compare all (s,t) pairs against a scalar INT64 oracle.
- K = {16, 17, 31, 32, 1000, 4095, 4096, 4097, 16384, 65536, 131072}.
- Distinguish immediately before and after INT32 overflow.
- Verify accumulation of 8 different pairs using the probe `ozaki1_groupwise_distinct_pairs`.

### O3: BM/RN/EF/H Accuracy Sweep

Inputs:

- Exponent distributions: phi = {0, 0.5, 1, 2, 4, 8}
- Normal/uniform
- Cancellation, rank-1, identity, Hilbert-like, approximate inverse
- Sparse density = {1, 0.1, 0.01}
- Adversarial vector containing subnormals

For S=6..12, save:

- Normwise error, elementwise error, ULP histogram
- Max/mean bit loss of split residual
- Number of GEMMs, number of FP64 reductions, working memory
- Proportion of cases where H achieves the same accuracy with 1 fewer slice than BM

### O4: Performance

Measure each phase with individual timers.

    Ttotal = Trowmax + TsplitA + TsplitB + Tpack
             + S(S+1)/2 * Tgemm
             + Treduce_INT32 + Treduce_FP64 + Tfinal

Do not conflate kernel-only, packed GEMM, slice-resident, and end-to-end measurements.
M/N/K range from 8 to 16384, measuring both square and rectangular shapes. Minimum 30 warm-up, 100 samples, median/p5/p95, save temperature and clock.

### O5: Native FP64 Comparison

Comparison targets:

- X100 scalar FP64
- X100 RVV FP64 GEMM
- A100 RVV FP64 GEMM
- Ozaki-I BM, RN, EF, H

Assuming INT8 peak of 32.8 TOPS, the FP64-equivalent upper bound for the compute portion alone is approximately 0.91 TFLOP/s for S=8 and 0.73 TFLOP/s for S=9. Since this is an upper bound ignoring split/reduction/memory, phase-by-phase differences will be explained in actual measurements.

## 8. Pass/Fail Criteria

### Gate I1

- All slice digits are within INT8 range.
- All slice GEMMs and group accumulations match the INT32 oracle bitwise.
- The overflow planner is correct for non-power-of-two K.

### Gate I2

- Normwise error at FP64 level for target inputs at S=8 or 9.
- Can detect inputs where H is disadvantageous, with fallback to EF/BM.
- Difference between groupwise and non-groupwise is within theoretical rounding bounds.

### Gate I3

- INT8 GEMM scales across 8 A100 cores.
- EF/H is faster end-to-end than normal reduction.
- Regions of M/N/K that outperform native FP64 are obtained with reproducible metadata.

## 9. Cluster

Even across nodes, slice pair splitting is not used; independent batch or output tile splitting is prioritized. Each node completes BM/H split, all pairs, and FP64 reduction, returning only the final FP64 tile. This is most effective when the same A/B can be resident on all nodes. Assigning slice pairs to nodes would require reduction communication of massive INT32/FP64 submatrices, where 10GbE becomes the bottleneck.

## 10. Execution

CPU oracle:

    python3 -m reference.ozaki1_ref --size 16 --slices 8 --phi 4 --split nearest

Accuracy sweep:

    python3 -m experiments.ozaki1_sweep \
      --size 16 --slices 6,7,8,9,10 --phis 0,1,2,4 --seeds 1,2,3 \
      --output results/ozaki1-sweep.csv

K3:

    make k3
    ai ./build/ozaki_ime_probe --repeats 100000000

## 11. Primary References

- [Ootomo, Ozaki, Yokota, DGEMM on Integer Matrix Multiplication Unit, 2024](https://arxiv.org/abs/2306.11975)
- [Uchino, Ozaki, Imamura, Performance Enhancement of the Ozaki Scheme on Integer Matrix Multiplication Unit, 2025](https://arxiv.org/abs/2409.13313)
- [enp1s0/ozIMMU](https://github.com/enp1s0/ozIMMU)
- [RIKEN-RCCS/accelerator_for_ozIMMU](https://github.com/RIKEN-RCCS/accelerator_for_ozIMMU)
