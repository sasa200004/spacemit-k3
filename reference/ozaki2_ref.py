#!/usr/bin/env python3
"""Small, dependency-free Ozaki-II reference implementation.

This implementation is deliberately optimized for auditability, not speed.  Python's
arbitrary-precision integers make the CRT path exact and useful as an oracle for the
K3 INT8 kernel.  The floating-point front/back end implements the conservative
power-of-two scaling described in the Ozaki-II paper's fast outline.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence


# Greedy, descending, pairwise-coprime list used by the 2026 Ozaki-II paper.
# The 2025 paper used 247,239 after 251; 241 is a larger valid choice and is used
# by the newer open implementation/paper.  Persist the actual list with results.
INT8_MODULI: tuple[int, ...] = (
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
    223, 217, 211, 199, 197, 193, 191, 181, 179, 173,
    167, 163, 157, 151, 149, 139, 137, 131, 127,
)


MatrixI = list[list[int]]
MatrixF = list[list[float]]


@dataclass(frozen=True)
class OzakiPlan:
    moduli: tuple[int, ...]
    modulus_product: int
    inner_dimension: int
    bits_a: int
    bits_b: int
    row_shifts: tuple[int, ...]
    column_shifts: tuple[int, ...]

    @property
    def effective_bits(self) -> int:
        return self.bits_a + self.bits_b


def _shape(a: Sequence[Sequence[object]]) -> tuple[int, int]:
    rows = len(a)
    cols = len(a[0]) if rows else 0
    if any(len(row) != cols for row in a):
        raise ValueError("ragged matrix")
    return rows, cols


def _validate_gemm_shapes(a: Sequence[Sequence[object]], b: Sequence[Sequence[object]]) -> tuple[int, int, int]:
    m, k = _shape(a)
    kb, n = _shape(b)
    if k != kb:
        raise ValueError(f"incompatible GEMM shapes: {m}x{k} and {kb}x{n}")
    if not m or not k or not n:
        raise ValueError("empty matrices are not supported by this experiment")
    return m, k, n


def validate_moduli(moduli: Sequence[int]) -> None:
    if not moduli:
        raise ValueError("at least one modulus is required")
    for i, p in enumerate(moduli):
        if not 2 <= p <= 256:
            raise ValueError(f"INT8 modulus out of range: {p}")
        for q in moduli[:i]:
            if math.gcd(p, q) != 1:
                raise ValueError(f"moduli are not pairwise coprime: {p}, {q}")


def centered_mod(value: int, modulus: int) -> int:
    """Return a centered residue representable as INT8 for modulus <= 256.

    For modulus 256, +128 maps to -128, matching two's-complement wrapping.
    """
    residue = value % modulus
    if 2 * residue >= modulus:
        residue -= modulus
    return residue


def gemm_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> MatrixI:
    m, k, n = _validate_gemm_shapes(a, b)
    return [
        [sum(int(a[i][h]) * int(b[h][j]) for h in range(k)) for j in range(n)]
        for i in range(m)
    ]


def residue_gemm(
    a: Sequence[Sequence[int]],
    b: Sequence[Sequence[int]],
    modulus: int,
    *,
    require_int32: bool = True,
) -> MatrixI:
    """Compute one Ozaki-II residue channel with an exact INT8 x INT8 oracle."""
    ar = [[centered_mod(int(x), modulus) for x in row] for row in a]
    br = [[centered_mod(int(x), modulus) for x in row] for row in b]
    raw = gemm_int(ar, br)
    if require_int32:
        for row in raw:
            for value in row:
                if not -(1 << 31) <= value < (1 << 31):
                    raise OverflowError("residue dot product does not fit signed INT32")
    return [[value % modulus for value in row] for row in raw]


def crt_reconstruct(residue_matrices: Sequence[Sequence[Sequence[int]]], moduli: Sequence[int]) -> MatrixI:
    """Reconstruct the unique centered matrix in (-M/2, M/2]."""
    validate_moduli(moduli)
    if len(residue_matrices) != len(moduli):
        raise ValueError("one residue matrix is required per modulus")
    m, n = _shape(residue_matrices[0])
    if any(_shape(matrix) != (m, n) for matrix in residue_matrices):
        raise ValueError("residue matrices have different shapes")

    product = math.prod(moduli)
    coefficients: list[int] = []
    for modulus in moduli:
        partial = product // modulus
        coefficients.append(partial * pow(partial, -1, modulus))

    result: MatrixI = [[0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            value = sum(
                int(residue_matrices[t][i][j]) * coefficients[t]
                for t in range(len(moduli))
            ) % product
            if 2 * value >= product:
                value -= product
            result[i][j] = value
    return result


def ozaki2_integer_gemm(
    a: Sequence[Sequence[int]], b: Sequence[Sequence[int]], moduli: Sequence[int]
) -> MatrixI:
    """Exact integer GEMM through independent INT8 residue channels and CRT."""
    validate_moduli(moduli)
    exact = gemm_int(a, b)
    product = math.prod(moduli)
    bound = max(abs(value) for row in exact for value in row)
    if 2 * bound >= product:
        raise OverflowError(f"CRT uniqueness condition failed: 2*{bound} >= {product}")
    residues = [residue_gemm(a, b, modulus) for modulus in moduli]
    return crt_reconstruct(residues, moduli)


def _safe_shift_for_max(maximum: float, bits: int) -> int:
    if maximum == 0.0:
        return 0
    if not math.isfinite(maximum):
        raise ValueError("NaN and infinity are not supported")
    # maximum < 2**exponent, so scaled values remain strictly below 2**bits.
    _, exponent = math.frexp(maximum)
    return bits - exponent


def make_plan(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], moduli: Sequence[int]) -> OzakiPlan:
    m, k, n = _validate_gemm_shapes(a, b)
    validate_moduli(moduli)
    product = math.prod(moduli)
    integer_budget = (product // 2 - 1) // k
    if integer_budget < 1:
        raise ValueError("modulus product is too small for this inner dimension")
    total_bits = integer_budget.bit_length() - 1
    bits_a = total_bits // 2
    bits_b = total_bits - bits_a
    row_shifts = tuple(
        _safe_shift_for_max(max(abs(float(x)) for x in a[i]), bits_a)
        for i in range(m)
    )
    column_shifts = tuple(
        _safe_shift_for_max(max(abs(float(b[h][j])) for h in range(k)), bits_b)
        for j in range(n)
    )
    return OzakiPlan(tuple(moduli), product, k, bits_a, bits_b, row_shifts, column_shifts)


def ozaki2_float_gemm(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], moduli: Sequence[int]
) -> tuple[MatrixF, OzakiPlan]:
    """Emulate a floating GEMM using conservative power-of-two scaling."""
    m, k, n = _validate_gemm_shapes(a, b)
    plan = make_plan(a, b, moduli)
    ai = [
        [math.trunc(math.ldexp(float(a[i][h]), plan.row_shifts[i])) for h in range(k)]
        for i in range(m)
    ]
    bi = [
        [math.trunc(math.ldexp(float(b[h][j]), plan.column_shifts[j])) for j in range(n)]
        for h in range(k)
    ]

    # This exact check is intentionally stronger than the cheap production bound.
    abs_product = gemm_int(
        [[abs(x) for x in row] for row in ai],
        [[abs(x) for x in row] for row in bi],
    )
    bound = max(value for row in abs_product for value in row)
    if 2 * bound >= plan.modulus_product:
        raise AssertionError("internal scaling error: CRT result would not be unique")

    integer_result = ozaki2_integer_gemm(ai, bi, moduli)
    result = [
        [
            math.ldexp(float(integer_result[i][j]), -(plan.row_shifts[i] + plan.column_shifts[j]))
            for j in range(n)
        ]
        for i in range(m)
    ]
    return result, plan


def fsum_gemm(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> MatrixF:
    m, k, n = _validate_gemm_shapes(a, b)
    return [
        [math.fsum(float(a[i][h]) * float(b[h][j]) for h in range(k)) for j in range(n)]
        for i in range(m)
    ]


def max_relative_error(actual: Sequence[Sequence[float]], reference: Sequence[Sequence[float]]) -> float:
    if _shape(actual) != _shape(reference):
        raise ValueError("matrix shapes differ")
    worst = 0.0
    for actual_row, reference_row in zip(actual, reference):
        for got, want in zip(actual_row, reference_row):
            denominator = max(abs(float(want)), math.ulp(0.0))
            worst = max(worst, abs(float(got) - float(want)) / denominator)
    return worst


def max_normwise_relative_error(
    actual: Sequence[Sequence[float]], reference: Sequence[Sequence[float]]
) -> float:
    """Infinity-norm forward error, stable when an individual output cancels."""
    if _shape(actual) != _shape(reference):
        raise ValueError("matrix shapes differ")
    largest_error = max(
        abs(float(got) - float(want))
        for actual_row, reference_row in zip(actual, reference)
        for got, want in zip(actual_row, reference_row)
    )
    largest_reference = max(abs(float(x)) for row in reference for x in row)
    return largest_error / max(largest_reference, math.ulp(0.0))


def _random_matrix(size: int, rng: random.Random) -> MatrixF:
    return [[rng.uniform(-1.0, 1.0) for _ in range(size)] for _ in range(size)]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--moduli", type=int, default=14)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if not 1 <= args.moduli <= len(INT8_MODULI):
        parser.error(f"--moduli must be in [1, {len(INT8_MODULI)}]")
    rng = random.Random(args.seed)
    a = _random_matrix(args.size, rng)
    b = _random_matrix(args.size, rng)
    result, plan = ozaki2_float_gemm(a, b, INT8_MODULI[: args.moduli])
    reference = fsum_gemm(a, b)
    print(f"shape={args.size}x{args.size}x{args.size}")
    print(f"moduli={args.moduli} product_bits={plan.modulus_product.bit_length()}")
    print(f"fixed_point_bits={plan.bits_a}+{plan.bits_b}")
    print(f"max_relative_error_vs_fsum={max_relative_error(result, reference):.17e}")
    print(f"max_normwise_relative_error_vs_fsum={max_normwise_relative_error(result, reference):.17e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
