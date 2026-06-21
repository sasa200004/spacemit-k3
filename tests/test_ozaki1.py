import random
import unittest

from reference.ozaki1_ref import (
    bits_per_int8,
    conservative_slice_count,
    group_accumulation_limit,
    make_plan,
    ozaki1_int8_gemm,
    reconstruct_slices,
    split_rows_int8,
)
from reference.ozaki2_ref import fsum_gemm, max_normwise_relative_error


class Ozaki1Tests(unittest.TestCase):
    def test_beta_bound(self):
        self.assertEqual(bits_per_int8(1), 7)
        self.assertEqual(bits_per_int8(1 << 17), 7)
        self.assertEqual(bits_per_int8(1 << 18), 6)
        self.assertEqual(bits_per_int8(1 << 29), 1)

    def test_group_limit(self):
        self.assertEqual(group_accumulation_limit(1 << 14), 8)
        self.assertEqual(group_accumulation_limit(1 << 16), 2)
        self.assertEqual(group_accumulation_limit(1 << 17), 1)

    def test_non_power_of_two_k_uses_ceil_log2(self):
        self.assertEqual(group_accumulation_limit(1000), 128)
        self.assertEqual(group_accumulation_limit(4095), 32)
        self.assertEqual(group_accumulation_limit(4097), 16)

    def test_nearest_split_reconstructs_binary64_values(self):
        matrix = [[0.1, -0.3, 1.0, -1.75], [2.0**-30, 2.0**20, -7.0, 0.0]]
        slices, scales = split_rows_int8(matrix, 16, 7, "nearest")
        self.assertEqual(reconstruct_slices(slices, scales, 7), matrix)

    def test_subnormal_scale_limitation_is_explicit(self):
        with self.assertRaises(OverflowError):
            split_rows_int8([[5e-324]], 8, 7, "nearest")

    def test_nearest_split_can_emit_correction_digits(self):
        matrix = [[377.0, -377.0, 0.1, -0.3]]
        rn, _ = split_rows_int8(matrix, 3, 3, "nearest")
        self.assertTrue(any(digit < 0 for digit in (rn[1][0][0], rn[2][0][0])))

    def test_identity_product_is_exact(self):
        rng = random.Random(5)
        a = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(5)]
        identity = [[float(i == j) for j in range(5)] for i in range(5)]
        result, _ = ozaki1_int8_gemm(a, identity, 9, mode="nearest")
        self.assertEqual(result, a)

    def test_groupwise_and_ungrouped_match_at_fp64_class(self):
        rng = random.Random(13)
        a = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
        b = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
        grouped, grouped_plan = ozaki1_int8_gemm(
            a, b, 8, mode="nearest", groupwise=True
        )
        plain, plain_plan = ozaki1_int8_gemm(
            a, b, 8, mode="nearest", groupwise=False
        )
        reference = fsum_gemm(a, b)
        self.assertEqual(grouped_plan.gemm_count, 36)
        self.assertEqual(grouped_plan.fp64_reductions, 8)
        self.assertEqual(plain_plan.fp64_reductions, 36)
        self.assertLessEqual(max_normwise_relative_error(grouped, reference), 5e-16)
        self.assertLessEqual(max_normwise_relative_error(plain, reference), 5e-16)

    def test_conservative_slice_count_sees_exponent_span(self):
        a = [[1.0, 2.0**-40], [1.0, 0.5]]
        b = [[1.0, 0.5], [2.0**-40, 1.0]]
        self.assertGreater(conservative_slice_count(a, b), 8)

    def test_plan_memory_is_int8_slice_storage(self):
        plan = make_plan(10, 12, 14, 8)
        self.assertEqual(plan.split_storage_bytes, 8 * (10 * 14 + 14 * 12))


if __name__ == "__main__":
    unittest.main()
