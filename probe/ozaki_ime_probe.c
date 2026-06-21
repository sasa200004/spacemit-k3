/*
 * K3 A100 IME qualification probe for Ozaki-II.
 *
 * The raw vmadot tile is 8x8x16 when VLEN=1024 and SEW=8. B is packed
 * as eight rows of length 16 (the transpose of a conventional 16x8 tile).
 * Build with SpaceMIT's assembler, whose public IME example exposes the
 * vmadot mnemonic.
 */

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_vector)
#define OZAKI_HAS_RISCV_IME 1
#else
#define OZAKI_HAS_RISCV_IME 0
#endif

#if defined(__riscv) && !OZAKI_HAS_RISCV_IME
#error "K3 builds require RVV enabled; compile with -march=rv64gcv"
#endif

enum {
    TILE_M = 8,
    TILE_N = 8,
    TILE_K = 16,
    TILE_OUTPUTS = TILE_M * TILE_N,
    VMADOT_MACS = TILE_M * TILE_N * TILE_K,
    VMADOT_OPS = 2 * VMADOT_MACS,
};

static int32_t bits_to_i32(uint32_t bits) {
    int32_t value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t i32_to_bits(int32_t value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void scalar_tile_repeat(
    const int8_t *a, const int8_t *packed_b, int32_t *c, uint64_t repeats
) {
    for (size_t i = 0; i < TILE_M; ++i) {
        for (size_t j = 0; j < TILE_N; ++j) {
            uint32_t accumulator = 0;
            for (uint64_t repeat = 0; repeat < repeats; ++repeat) {
                int32_t dot = 0;
                for (size_t k = 0; k < TILE_K; ++k) {
                    dot += (int32_t)a[i * TILE_K + k]
                         * (int32_t)packed_b[j * TILE_K + k];
                }
                accumulator += (uint32_t)dot;
            }
            c[i * TILE_N + j] = bits_to_i32(accumulator);
        }
    }
}

static void scalar_tile_sequence(
    const int8_t *a_sequence,
    const int8_t *b_sequence,
    int32_t *c,
    size_t pairs
) {
    memset(c, 0, TILE_OUTPUTS * sizeof(*c));
    for (size_t pair = 0; pair < pairs; ++pair) {
        const int8_t *a = a_sequence + pair * TILE_M * TILE_K;
        const int8_t *b = b_sequence + pair * TILE_N * TILE_K;
        for (size_t i = 0; i < TILE_M; ++i) {
            for (size_t j = 0; j < TILE_N; ++j) {
                int32_t dot = 0;
                for (size_t k = 0; k < TILE_K; ++k) {
                    dot += (int32_t)a[i * TILE_K + k]
                         * (int32_t)b[j * TILE_K + k];
                }
                c[i * TILE_N + j] =
                    bits_to_i32(i32_to_bits(c[i * TILE_N + j]) + (uint32_t)dot);
            }
        }
    }
}

#if OZAKI_HAS_RISCV_IME
static size_t read_vlenb(void) {
    size_t value;
    __asm__ volatile("csrr %0, vlenb" : "=r"(value));
    return value;
}

__attribute__((noinline))
static void ime_tile_repeat(
    const int8_t *a, const int8_t *packed_b, int32_t *c, uint64_t repeats
) {
    uint64_t count = repeats;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vxor.vv v28, v28, v28\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "beqz %[count], 2f\n\t"
        "1:\n\t"
        "vle8.v v0, (%[a])\n\t"
        "vle8.v v1, (%[b])\n\t"
        "vmadot v28, v0, v1\n\t"
        "addi %[count], %[count], -1\n\t"
        "bnez %[count], 1b\n\t"
        "2:\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vse32.v v28, (%[c])\n\t"
        : [count] "+&r"(count)
        : [a] "r"(a), [b] "r"(packed_b), [c] "r"(c)
        : "t0", "memory");
}

__attribute__((noinline))
static void ime_tile_sequence(
    const int8_t *a_sequence,
    const int8_t *b_sequence,
    int32_t *c,
    size_t pairs
) {
    const int8_t *a = a_sequence;
    const int8_t *b = b_sequence;
    size_t count = pairs;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vxor.vv v28, v28, v28\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "beqz %[count], 2f\n\t"
        "1:\n\t"
        "vle8.v v0, (%[a])\n\t"
        "vle8.v v1, (%[b])\n\t"
        "vmadot v28, v0, v1\n\t"
        "addi %[a], %[a], 128\n\t"
        "addi %[b], %[b], 128\n\t"
        "addi %[count], %[count], -1\n\t"
        "bnez %[count], 1b\n\t"
        "2:\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vse32.v v28, (%[c])\n\t"
        : [a] "+&r"(a), [b] "+&r"(b), [count] "+&r"(count)
        : [c] "r"(c)
        : "t0", "memory");
}
#else
static size_t read_vlenb(void) {
    return 0;
}

static void ime_tile_repeat(
    const int8_t *a, const int8_t *packed_b, int32_t *c, uint64_t repeats
) {
    scalar_tile_repeat(a, packed_b, c, repeats);
}

static void ime_tile_sequence(
    const int8_t *a_sequence,
    const int8_t *b_sequence,
    int32_t *c,
    size_t pairs
) {
    scalar_tile_sequence(a_sequence, b_sequence, c, pairs);
}
#endif

static double monotonic_seconds(void) {
#if defined(CLOCK_MONOTONIC_RAW)
    struct timespec raw_ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &raw_ts) == 0) {
        return (double)raw_ts.tv_sec + (double)raw_ts.tv_nsec * 1e-9;
    }
#endif
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare_tile(const int32_t *actual, const int32_t *expected, size_t *bad_lane) {
    for (size_t lane = 0; lane < TILE_OUTPUTS; ++lane) {
        if (actual[lane] != expected[lane]) {
            *bad_lane = lane;
            return 0;
        }
    }
    return 1;
}

static int run_case(
    const char *name, const int8_t *a, const int8_t *b, uint64_t repeats, size_t vlenb
) {
    int32_t actual[TILE_OUTPUTS];
    int32_t expected[TILE_OUTPUTS];
    scalar_tile_repeat(a, b, expected, repeats);
    memset(actual, 0xA5, sizeof(actual));
    ime_tile_repeat(a, b, actual, repeats);
    size_t bad_lane = 0;
    const int passed = compare_tile(actual, expected, &bad_lane);
    printf("case,%s,%s,%zu,%" PRIu64 ",", name, passed ? "pass" : "fail", vlenb, repeats);
    if (passed) {
        printf("-\n");
    } else {
        printf("lane=%zu expected=%" PRId32 " actual=%" PRId32 "\n",
               bad_lane, expected[bad_lane], actual[bad_lane]);
    }
    return passed;
}

static int run_sequence_case(
    const char *name,
    const int8_t *a,
    const int8_t *b,
    size_t pairs,
    size_t vlenb
) {
    int32_t actual[TILE_OUTPUTS];
    int32_t expected[TILE_OUTPUTS];
    scalar_tile_sequence(a, b, expected, pairs);
    memset(actual, 0xA5, sizeof(actual));
    ime_tile_sequence(a, b, actual, pairs);
    size_t bad_lane = 0;
    const int passed = compare_tile(actual, expected, &bad_lane);
    printf("case,%s,%s,%zu,%zu,", name, passed ? "pass" : "fail", vlenb, pairs);
    if (passed) {
        printf("-\n");
    } else {
        printf("lane=%zu expected=%" PRId32 " actual=%" PRId32 "\n",
               bad_lane, expected[bad_lane], actual[bad_lane]);
    }
    return passed;
}

static void fill_lane_mapping_case(int8_t *a, int8_t *b) {
    memset(a, 0, TILE_M * TILE_K);
    memset(b, 0, TILE_N * TILE_K);
    for (size_t i = 0; i < TILE_M; ++i) {
        for (size_t k = 0; k < TILE_K; ++k) {
            a[i * TILE_K + k] = (int8_t)(i + 1);
        }
    }
    for (size_t j = 0; j < TILE_N; ++j) {
        b[j * TILE_K + j] = (int8_t)(j + 1);
    }
}

static void fill_random_case(int8_t *a, int8_t *b) {
    uint32_t state = UINT32_C(0x6D2B79F5);
    for (size_t i = 0; i < TILE_M * TILE_K; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        a[i] = (int8_t)(state >> 24);
    }
    for (size_t i = 0; i < TILE_N * TILE_K; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        b[i] = (int8_t)(state >> 24);
    }
}

static void fill_random_sequence(int8_t *a, int8_t *b, size_t pairs) {
    uint32_t state = UINT32_C(0xA511E9B3);
    const size_t elements = pairs * TILE_M * TILE_K;
    for (size_t i = 0; i < elements; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        int16_t digit = (int16_t)(state >> 24);
        a[i] = (int8_t)(digit >= 128 ? digit - 256 : digit);
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        digit = (int16_t)(state >> 24);
        b[i] = (int8_t)(digit >= 128 ? digit - 256 : digit);
    }
}

static const char *classify_overflow(const int32_t *at_boundary, const int32_t *after_boundary) {
    int all_wrap = 1;
    int all_saturate = 1;
    const int32_t wrap_boundary = INT32_MIN;
    const int32_t wrap_after = bits_to_i32(UINT32_C(0x80040000));
    for (size_t lane = 0; lane < TILE_OUTPUTS; ++lane) {
        all_wrap &= at_boundary[lane] == wrap_boundary && after_boundary[lane] == wrap_after;
        all_saturate &= at_boundary[lane] == INT32_MAX && after_boundary[lane] == INT32_MAX;
    }
    if (all_wrap) return "wrap32";
    if (all_saturate) return "saturate32";
    return "other";
}

static void usage(const char *program) {
    fprintf(stderr, "usage: %s [--no-benchmark] [--repeats N]\n", program);
}

int main(int argc, char **argv) {
    uint64_t benchmark_repeats = UINT64_C(100000000);
    int run_benchmark = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-benchmark") == 0) {
            run_benchmark = 0;
        } else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            benchmark_repeats = strtoull(argv[++i], &end, 10);
            if (errno || !end || *end || benchmark_repeats == 0) {
                usage(argv[0]);
                return 64;
            }
        } else {
            usage(argv[0]);
            return 64;
        }
    }

    const size_t vlenb = read_vlenb();
#if OZAKI_HAS_RISCV_IME
    if (vlenb != 128) {
        fprintf(stderr,
                "error: VLENB=%zu; this 8x8x16 probe must start on an A100 core (VLENB=128).\n"
                "Run it through ai/aix; do not migrate it after RVV initialization.\n",
                vlenb);
        return 77;
    }
#endif

    printf("meta,backend,%s\n", OZAKI_HAS_RISCV_IME ? "k3-vmadot" : "scalar-oracle");
    printf("meta,vlenb,%zu\n", vlenb);
    printf("meta,tile,%dx%dx%d\n", TILE_M, TILE_N, TILE_K);
    printf("meta,ops_per_vmadot,%d\n", VMADOT_OPS);
    printf("record,name,status,vlenb,repeats,detail\n");

    _Alignas(128) int8_t a[TILE_M * TILE_K];
    _Alignas(128) int8_t b[TILE_N * TILE_K];
    _Alignas(128) int32_t boundary[TILE_OUTPUTS];
    _Alignas(128) int32_t after_boundary[TILE_OUTPUTS];
    _Alignas(128) int8_t group_a[8 * TILE_M * TILE_K];
    _Alignas(128) int8_t group_b[8 * TILE_N * TILE_K];
    int passed = 1;

    fill_lane_mapping_case(a, b);
    passed &= run_case("lane_mapping", a, b, 1, vlenb);

    fill_random_case(a, b);
    passed &= run_case("signed_random", a, b, 7, vlenb);

    fill_random_sequence(group_a, group_b, 8);
    passed &= run_sequence_case(
        "ozaki1_groupwise_distinct_pairs", group_a, group_b, 8, vlenb);

    memset(a, 0x80, sizeof(a));
    memset(b, 0x80, sizeof(b));
    passed &= run_case("max_positive_no_overflow", a, b, 8191, vlenb);

    ime_tile_repeat(a, b, boundary, 8192);
    ime_tile_repeat(a, b, after_boundary, 8193);
    printf("probe,overflow_semantics,%s\n", classify_overflow(boundary, after_boundary));

    if (run_benchmark) {
        if (!OZAKI_HAS_RISCV_IME && benchmark_repeats > UINT64_C(100000)) {
            benchmark_repeats = UINT64_C(100000);
        }
        const double start = monotonic_seconds();
        ime_tile_repeat(a, b, boundary, benchmark_repeats);
        const double elapsed = monotonic_seconds() - start;
        const double tops = (double)benchmark_repeats * (double)VMADOT_OPS / elapsed / 1e12;
        volatile uint32_t checksum = i32_to_bits(boundary[0]);
        printf("benchmark,vmadot_register_accumulate,%" PRIu64 ",%.9f,%.9f,%" PRIu32 "\n",
               benchmark_repeats, elapsed, tops, checksum);
    }

    return passed ? 0 : 1;
}
