#!/usr/bin/env python3
"""Run a reproducible small-matrix Ozaki-I accuracy/planning sweep."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time

from reference.ozaki1_ref import conservative_slice_count, ozaki1_int8_gemm
from reference.ozaki2_ref import fsum_gemm, max_normwise_relative_error


def csv_numbers(text: str, cast):
    return [cast(item) for item in text.split(",") if item]


def matrix(size: int, phi: float, rng: random.Random):
    return [
        [
            (rng.random() - 0.5) * math.exp(phi * rng.gauss(0.0, 1.0))
            for _ in range(size)
        ]
        for _ in range(size)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--slices", default="6,7,8,9,10")
    parser.add_argument("--phis", default="0,1,2,4")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--output", default="-")
    args = parser.parse_args()

    slices_values = csv_numbers(args.slices, int)
    phis = csv_numbers(args.phis, float)
    seeds = csv_numbers(args.seeds, int)
    stream = sys.stdout if args.output == "-" else open(args.output, "w", newline="", encoding="utf-8")
    fieldnames = [
        "size",
        "phi",
        "seed",
        "variant",
        "split",
        "groupwise",
        "slices",
        "beta",
        "represented_bits",
        "conservative_slices",
        "gemms",
        "fp64_reductions",
        "group_limit",
        "split_storage_bytes",
        "normwise_error_vs_fsum",
        "oracle_seconds",
    ]
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    variants = (
        ("BM", "bitmask", False),
        ("RN", "nearest", False),
        ("EF", "bitmask", True),
        ("H", "nearest", True),
    )
    try:
        for phi in phis:
            for seed in seeds:
                rng = random.Random(seed)
                a = matrix(args.size, phi, rng)
                b = matrix(args.size, phi, rng)
                reference = fsum_gemm(a, b)
                safe_slices = conservative_slice_count(a, b)
                for slices in slices_values:
                    for variant, split, groupwise in variants:
                        start = time.perf_counter()
                        result, plan = ozaki1_int8_gemm(
                            a, b, slices, mode=split, groupwise=groupwise
                        )
                        elapsed = time.perf_counter() - start
                        writer.writerow(
                            {
                                "size": args.size,
                                "phi": phi,
                                "seed": seed,
                                "variant": variant,
                                "split": split,
                                "groupwise": int(groupwise),
                                "slices": slices,
                                "beta": plan.bits_per_slice,
                                "represented_bits": plan.represented_bits,
                                "conservative_slices": safe_slices,
                                "gemms": plan.gemm_count,
                                "fp64_reductions": plan.fp64_reductions,
                                "group_limit": plan.group_limit,
                                "split_storage_bytes": plan.split_storage_bytes,
                                "normwise_error_vs_fsum": format(
                                    max_normwise_relative_error(result, reference), ".17e"
                                ),
                                "oracle_seconds": format(elapsed, ".9f"),
                            }
                        )
    finally:
        if stream is not sys.stdout:
            stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
