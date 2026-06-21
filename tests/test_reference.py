import math
import random
import unittest

from reference.ozaki2_ref import (
    INT8_MODULI,
    centered_mod,
    crt_reconstruct,
    fsum_gemm,
    gemm_int,
    max_relative_error,
    max_normwise_relative_error,
    ozaki2_float_gemm,
    ozaki2_integer_gemm,
    residue_gemm,
    validate_moduli,
)


class OzakiReferenceTests(unittest.TestCase):
    def test_centered_modulo_256_maps_128_to_minus_128(self):
        self.assertEqual(centered_mod(128, 256), -128)
        self.assertEqual(centered_mod(255, 256), -1)
        self.assertEqual(centered_mod(-129, 256), 127)

    def test_published_moduli_are_pairwise_coprime(self):
        validate_moduli(INT8_MODULI)

    def test_residue_and_crt_recover_exact_integer_gemm(self):
        a = [[300, -517, 9], [-129, 257, 1024]]
        b = [[11, -7], [19, 23], [-5, 31]]
        moduli = INT8_MODULI[:4]
        residues = [residue_gemm(a, b, p) for p in moduli]
        self.assertEqual(crt_reconstruct(residues, moduli), gemm_int(a, b))
        self.assertEqual(ozaki2_integer_gemm(a, b, moduli), gemm_int(a, b))

    def test_uniqueness_failure_is_detected(self):
        with self.assertRaises(OverflowError):
            ozaki2_integer_gemm([[10_000_000]], [[10_000_000]], [251])

    def test_float_identity_is_recovered(self):
        rng = random.Random(7)
        a = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(4)]
        identity = [[float(i == j) for j in range(4)] for i in range(4)]
        result, _ = ozaki2_float_gemm(a, identity, INT8_MODULI[:14])
        self.assertEqual(result, a)

    def test_float_random_is_fp64_class(self):
        rng = random.Random(11)
        a = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
        b = [[rng.uniform(-1, 1) for _ in range(8)] for _ in range(8)]
        result, plan = ozaki2_float_gemm(a, b, INT8_MODULI[:14])
        reference = fsum_gemm(a, b)
        self.assertGreaterEqual(plan.effective_bits, 53)
        self.assertLessEqual(max_normwise_relative_error(result, reference), 2e-15)

    def test_int32_dot_bound_matches_paper(self):
        safe_k = (1 << 17) - 1
        self.assertLessEqual(safe_k * 128 * 128, (1 << 31) - 1)
        self.assertGreater((1 << 17) * 128 * 128, (1 << 31) - 1)


if __name__ == "__main__":
    unittest.main()
