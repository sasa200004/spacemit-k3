#!/usr/bin/env python3
"""Dependency-free INT8 Ozaki-I reference implementation.

The implementation models four useful variants:

* BM: bit-mask/truncating split from the original ozIMMU formulation.
* RN: round-to-nearest-even split.
* EF: bit-mask split with group-wise error-free INT32 accumulation.
* H: RN split with group-wise error-free INT32 accumulation.

It is an oracle and experiment planner, not a high-performance GEMM.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from reference.ozaki2_ref import fsum_gemm, gemm_int, max_normwise_relative_error


MatrixF = list[list[float]]
MatrixI = list[list[int]]
SplitMode = Literal["bitmask", "nearest"]


@dataclass(frozen=True)
class Ozaki1Plan:
    inner_dimension: int
    slices: int
    bits_per_slice: int
    gemm_count: int
    fp64_reductions: int
    group_limit: int
    split_storage_bytes: int
    mode: SplitMode
    groupwise: bool

    @property
    def represented_bits(self) -> int:
        return self.slices * self.bits_per_slice


def _shape(matrix: Sequence[Sequence[object]]) -> tuple[int, int]:
    rows = len(matrix)
    columns = len(matrix[0]) if rows else 0
    if any(len(row) != columns for row in matrix):
        raise ValueError("ragged matrix")
    return rows, columns


def _validate_shapes(
    a: Sequence[Sequence[object]], b: Sequence[Sequence[object]]
) -> tuple[int, int, int]:
    m, k = _shape(a)
    kb, n = _shape(b)
    if not m or not k or not n:
        raise ValueError("empty matrices are not supported")
    if k != kb:
        raise ValueError(f"incompatible GEMM shapes: {m}x{k} and {kb}x{n}")
    return m, k, n


def ceil_log2(value: int) -> int:
    if value < 1:
        raise ValueError("ceil_log2 is defined here only for positive integers")
    return (value - 1).bit_length()


def bits_per_int8(inner_dimension: int) -> int:
    """Equation beta=min(7, floor((31-ceil(log2(k)))/2))."""
    if inner_dimension < 1:
        raise ValueError("inner dimension must be positive")
    beta = min(7, (31 - ceil_log2(inner_dimension)) // 2)
    if beta < 1:
        raise ValueError("INT8 Ozaki-I requires inner_dimension <= 2^29")
    return beta


def group_accumulation_limit(inner_dimension: int, beta: int | None = None) -> int:
    """Maximum same-weight GEMM addends that fit the conservative INT32 bound."""
    beta = bits_per_int8(inner_dimension) if beta is None else beta
    exponent = 31 - 2 * beta - ceil_log2(inner_dimension)
    return max(1, 1 << max(0, exponent))


def _ufp(maximum: float) -> float:
    if maximum == 0.0:
        return 0.0
    if not math.isfinite(maximum):
        raise ValueError("NaN and infinity are unsupported")
    _, exponent = math.frexp(maximum)
    if maximum == math.ldexp(0.5, exponent):
        return maximum
    return math.ldexp(1.0, exponent - 1)


def _next_power_of_two(maximum: float) -> float:
    if maximum == 0.0:
        return 0.0
    if not math.isfinite(maximum):
        raise ValueError("NaN and infinity are unsupported")
    mantissa, exponent = math.frexp(maximum)
    try:
        return math.ldexp(1.0, exponent - 1 if mantissa == 0.5 else exponent)
    except OverflowError as error:
        raise OverflowError(
            "nearest splitter scale exceeds binary64; use an integer exponent offset"
        ) from error


def split_rows_int8(
    matrix: Sequence[Sequence[float]],
    slices: int,
    beta: int,
    mode: SplitMode = "nearest",
) -> tuple[list[MatrixI], tuple[float, ...]]:
    """Split rows into signed INT8 digit matrices and first-slice scales."""
    rows, columns = _shape(matrix)
    if rows == 0 or columns == 0:
        raise ValueError("empty matrices are unsupported")
    if slices < 1:
        raise ValueError("at least one slice is required")
    if not 1 <= beta <= 7:
        raise ValueError("beta must be in [1, 7]")
    if mode not in ("bitmask", "nearest"):
        raise ValueError(f"unknown split mode: {mode}")

    output = [[[0] * columns for _ in range(rows)] for _ in range(slices)]
    first_scales: list[float] = []
    for i, row in enumerate(matrix):
        maximum = max(abs(float(x)) for x in row)
        anchor = _ufp(maximum) if mode == "bitmask" else _next_power_of_two(maximum)
        first_scale = math.ldexp(anchor, 1 - beta) if anchor else 1.0
        if anchor and first_scale == 0.0:
            raise OverflowError(
                "splitter scale underflows binary64; use an integer exponent offset"
            )
        first_scales.append(first_scale)
        residual = [float(x) for x in row]
        scale = first_scale
        for s in range(slices):
            for j in range(columns):
                quotient = residual[j] / scale
                digit = math.trunc(quotient) if mode == "bitmask" else round(quotient)
                if not -128 <= digit <= 127:
                    raise AssertionError(
                        f"split digit out of INT8 range at ({i},{j}), slice {s}: {digit}"
                    )
                output[s][i][j] = digit
                residual[j] -= digit * scale
            scale = math.ldexp(scale, -beta)
    return output, tuple(first_scales)


def reconstruct_slices(
    split_matrices: Sequence[Sequence[Sequence[int]]],
    first_scales: Sequence[float],
    beta: int,
) -> MatrixF:
    if not split_matrices:
        raise ValueError("no slices")
    rows, columns = _shape(split_matrices[0])
    result = [[0.0] * columns for _ in range(rows)]
    for s, matrix in enumerate(split_matrices):
        if _shape(matrix) != (rows, columns):
            raise ValueError("slice shapes differ")
        factor = math.ldexp(1.0, -beta * s)
        for i in range(rows):
            for j in range(columns):
                result[i][j] += int(matrix[i][j]) * first_scales[i] * factor
    return result


def make_plan(
    m: int,
    n: int,
    k: int,
    slices: int,
    *,
    mode: SplitMode = "nearest",
    groupwise: bool = True,
) -> Ozaki1Plan:
    if min(m, n, k, slices) < 1:
        raise ValueError("matrix dimensions and slices must be positive")
    beta = bits_per_int8(k)
    gemms = slices * (slices + 1) // 2
    limit = group_accumulation_limit(k, beta)
    reductions = (
        sum((group_size + limit - 1) // limit for group_size in range(1, slices + 1))
        if groupwise
        else gemms
    )
    return Ozaki1Plan(
        inner_dimension=k,
        slices=slices,
        bits_per_slice=beta,
        gemm_count=gemms,
        fp64_reductions=reductions,
        group_limit=limit,
        split_storage_bytes=slices * (m * k + k * n),
        mode=mode,
        groupwise=groupwise,
    )


def _assert_int32(matrix: Sequence[Sequence[int]], context: str) -> None:
    for row in matrix:
        for value in row:
            if not -(1 << 31) <= int(value) < (1 << 31):
                raise OverflowError(f"{context} does not fit INT32: {value}")


def _matrix_add_in_place(target: MatrixI, source: Sequence[Sequence[int]]) -> None:
    for i, row in enumerate(source):
        for j, value in enumerate(row):
            target[i][j] += int(value)


def ozaki1_int8_gemm(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    slices: int,
    *,
    mode: SplitMode = "nearest",
    groupwise: bool = True,
) -> tuple[MatrixF, Ozaki1Plan]:
    """Compute triangular Ozaki-I using exact Python integer slice GEMMs."""
    m, k, n = _validate_shapes(a, b)
    plan = make_plan(m, n, k, slices, mode=mode, groupwise=groupwise)
    a_slices, a_scales = split_rows_int8(a, slices, plan.bits_per_slice, mode)
    bt = [[float(b[h][j]) for h in range(k)] for j in range(n)]
    bt_slices, b_scales = split_rows_int8(bt, slices, plan.bits_per_slice, mode)
    b_slices = [
        [[bt_slices[s][j][h] for j in range(n)] for h in range(k)]
        for s in range(slices)
    ]

    # Keep reduction terms per output element, then use fsum to make the oracle
    # insensitive to Python loop order.
    terms: list[list[list[float]]] = [[[] for _ in range(n)] for _ in range(m)]
    for digit_sum in range(slices):
        pairs = [(left, digit_sum - left) for left in range(digit_sum + 1)]
        chunk_size = plan.group_limit if groupwise else 1
        for start in range(0, len(pairs), chunk_size):
            chunk = pairs[start : start + chunk_size]
            integer_group = [[0] * n for _ in range(m)]
            for left, right in chunk:
                _matrix_add_in_place(
                    integer_group, gemm_int(a_slices[left], b_slices[right])
                )
            _assert_int32(integer_group, f"digit group {digit_sum}")
            digit_factor = math.ldexp(1.0, -plan.bits_per_slice * digit_sum)
            for i in range(m):
                for j in range(n):
                    terms[i][j].append(
                        integer_group[i][j]
                        * a_scales[i]
                        * b_scales[j]
                        * digit_factor
                    )
    result = [[math.fsum(terms[i][j]) for j in range(n)] for i in range(m)]
    return result, plan


def conservative_slice_count(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
) -> int:
    """Slices needed to retain every nonzero binary64 bit in each block-float row."""
    _, k, n = _validate_shapes(a, b)
    beta = bits_per_int8(k)

    def row_span(row: Sequence[float]) -> int:
        nonzero = [abs(float(x)) for x in row if float(x) != 0.0]
        if not nonzero:
            return 0
        high = math.frexp(max(nonzero))[1] - 1
        low = math.frexp(min(nonzero))[1] - 1
        return 53 + high - low

    span_a = max(row_span(row) for row in a)
    span_b = max(row_span([b[h][j] for h in range(k)]) for j in range(n))
    return max(1, (max(span_a, span_b) + beta - 1) // beta)


def _random_matrix(size: int, phi: float, rng: random.Random) -> MatrixF:
    return [
        [
            (rng.random() - 0.5) * math.exp(phi * rng.gauss(0.0, 1.0))
            for _ in range(size)
        ]
        for _ in range(size)
    ]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--slices", type=int, default=8)
    parser.add_argument("--phi", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split", choices=("bitmask", "nearest"), default="nearest")
    parser.add_argument("--no-groupwise", action="store_true")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    a = _random_matrix(args.size, args.phi, rng)
    b = _random_matrix(args.size, args.phi, rng)
    result, plan = ozaki1_int8_gemm(
        a,
        b,
        args.slices,
        mode=args.split,
        groupwise=not args.no_groupwise,
    )
    reference = fsum_gemm(a, b)
    print(f"shape={args.size}x{args.size}x{args.size}")
    print(
        f"mode={plan.mode} groupwise={plan.groupwise} slices={plan.slices} "
        f"beta={plan.bits_per_slice}"
    )
    print(
        f"gemms={plan.gemm_count} fp64_reductions={plan.fp64_reductions} "
        f"group_limit={plan.group_limit}"
    )
    print(
        "max_normwise_relative_error_vs_fsum="
        f"{max_normwise_relative_error(result, reference):.17e}"
    )
    print(f"conservative_slices={conservative_slice_count(a, b)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
