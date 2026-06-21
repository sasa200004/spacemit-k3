# Ozaki-I INT8 CPU Oracle Preliminary Results

Execution date: 2026-06-21

## Conditions

- shape: 16x16x16
- binary64 input: (U-0.5) * exp(phi*N)
- phi: 0, 1, 2, 4
- seed: 1, 2, 3
- slices: 6–10
- beta: 7
- reference: each binary64 product computed in Python and summed with math.fsum
- metric: ||C_ozaki - C_ref||inf / ||C_ref||inf
- slice GEMM: exact INT8 x INT8 oracle using Python arbitrary-precision integers

## Maximum normwise error across 3 seeds

| phi | slices | BM/EF | RN/H |
|---:|---:|---:|---:|
| 0 | 7 | 1.26e-14 | 5.84e-15 |
| 0 | 8 | 2.21e-16 | 1.23e-16 |
| 0 | 9 | 1.23e-16 | 1.23e-16 |
| 1 | 7 | 1.59e-13 | 5.89e-14 |
| 1 | 8 | 1.39e-15 | 4.62e-16 |
| 1 | 9 | 2.15e-16 | 2.15e-16 |
| 2 | 7 | 7.07e-14 | 8.74e-14 |
| 2 | 8 | 7.51e-16 | 3.75e-16 |
| 2 | 9 | 1.88e-16 | 1.88e-16 |
| 4 | 7 | 4.26e-13 | 9.77e-14 |
| 4 | 8 | 5.45e-15 | 2.71e-15 |
| 4 | 9 | 1.48e-16 | 1.48e-16 |

## Observations

- For the narrow exponent range phi=0, 8 slices reached FP64-grade accuracy.
- In this small-scale test, 9 slices were needed to stably place all seeds for phi=0–4 at FP64 grade.
- RN/H reduced truncation error compared to BM/EF under most conditions, but worsened on the maximum for phi=2, 7 slices.
  Therefore H should not be adopted unconditionally; a BM/EF fallback based on input distribution or split residual is needed.
- BM and EF, as well as RN and H, show identical errors in this oracle because the final terms are summed with math.fsum,
  eliminating differences in reduction order. On real hardware, the difference between standard FP64 accumulation and groupwise accumulation is also measured.
- Changing from 8 to 9 slices increases the number of INT8 GEMMs from 36 to 45, a 25% increase.
  For K=16,384, the number of H reductions increases only from 8 to 10.

These results are an initial confirmation of the algorithm wiring, and do not indicate K3 performance or error at large K.
The full CSV can be regenerated with `experiments/ozaki1_sweep.py`.
