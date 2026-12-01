//===----------------------------------------------------------------------===//
//
// (c) 2026 Qualcomm Technologies, Inc. All rights reserved.
//
// See https://spdx.org/licenses/BSD-3-Clause-Clear.html for license information.
// SPDX-License-Identifier: BSD-3-Clause-Clear
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <arm_sme.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ripple.h>
#include <vector>

#include <ripple-test-suite/ripple-test-suite.h>

#include "kai/kai_common.h"
#include "kai/ukernels/matmul/matmul_clamp_qai8_qai8_qsi8cxp/kai_matmul_clamp_qai8_qai8_qsi8cxp2vlx4sb_1x16vl_sme2_dot.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme.h"

#define TILE_SIZE 16
#define BLOCK_DIM (TILE_SIZE * 2)
// Number of int8 K values consumed by one SDOT lane.
#define K_GROUP 4
#define VEC 0

namespace {
// Weights b are K x N non-transposed (k outer, n inner).
static void vecmat_i8_i8_i8_ref(const int8_t *a, const int8_t *b,
                                const int32_t *bias, const float *scales,
                                int8_t *c, unsigned n, unsigned k,
                                int32_t clamp_min, int32_t clamp_max,
                                int32_t zero_point, int32_t lhs_zero_point,
                                float scale_multiplier) {
    for (unsigned n_idx = 0; n_idx < n; ++n_idx) {
        int32_t acc = bias[n_idx];
        for (unsigned k_idx = 0; k_idx < k; ++k_idx)
            acc += ((int32_t)a[k_idx] - lhs_zero_point) *
                   (int32_t)b[k_idx * n + n_idx];
        const float scale = scales[n_idx] * scale_multiplier;
        const int32_t q = (int32_t)nearbyintf((float)acc * scale) + zero_point;
        c[n_idx] = (int8_t)std::max(clamp_min, std::min(clamp_max, q));
    }
}

#ifdef __ARM_FEATURE_SME
__arm_locally_streaming
#endif
void ripple_vecmat_i8_i8_i8p_ssve_sdot(const int8_t *a, const int8_t *b,
                                       int8_t *c, unsigned n, unsigned k,
                                       int32_t clamp_min, int32_t clamp_max,
                                       int32_t zero_point) {
    const size_t block_dim = BLOCK_DIM;
    const size_t diff = sizeof(int32_t) / sizeof(int8_t);
    ripple_block_t B = (ripple_block_t)__builtin_ripple_set_shape(
        VEC, block_dim, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    ripple_block_t B_int8 = (ripple_block_t)__builtin_ripple_set_shape(
        VEC, block_dim * diff, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    ripple_block_t B_int8_mat = (ripple_block_t)__builtin_ripple_set_shape(
        VEC, diff, block_dim, 1, 1, 1, 1, 1, 1, 1, 1);
    ripple_block_t B_exp = (ripple_block_t)__builtin_ripple_set_shape(
        VEC, diff, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    const int8_t *tile = b;
    const size_t k_groups = (k + K_GROUP - 1) / K_GROUP;
    const size_t stride = (k_groups + 2) * (block_dim * diff);
    // We tile across n, chunking it by block_dim.
    size_t n_idx;
    __builtin_prefetch(a, 0, /*locality*/ 2);
    for (n_idx = 0; n_idx + block_dim <= n; n_idx += block_dim) {
        auto *bias_ptr = reinterpret_cast<const int32_t *>(tile);
        auto *weight_ptr =
            reinterpret_cast<const int8_t *>(tile + block_dim * diff);
        auto *scale_ptr = reinterpret_cast<const float32_t *>(
            weight_ptr + (k_groups * block_dim * diff));
        // load bias
        size_t ti = __builtin_ripple_get_index(B, 0);
        size_t ti_int8 = __builtin_ripple_get_index(B_int8, 0);
        size_t group_idx = __builtin_ripple_get_index(B_exp, 0);
        int32_t tmp = bias_ptr[ti];
        for (size_t g = 0; g < k_groups; ++g) {
            int8_t weight = __builtin_ripple_reshape_i8(
                B_int8_mat, weight_ptr[g * block_dim * diff + ti_int8]);
            // reduce along dimension 1, reshape
            int32_t res = __builtin_ripple_reduceadd_i32(
                1, weight * a[g * diff + group_idx]);
            tmp += __builtin_ripple_reshape_i32(B, res);
        }
        float32_t scale = scale_ptr[ti];
        // clamp and store
        tmp = (int32_t)nearbyintf((float32_t)tmp * scale) + zero_point;
        tmp = std::max(clamp_min, std::min(clamp_max, tmp));
        c[n_idx + ti] = tmp;
        tile += stride;
        __builtin_prefetch(a, 0, /*locality*/ 2);
    }
    // Note: We peel the last iteration here for performance. This really
    // only shows a high impact at smaller sizes; at larger sizes the performance
    // is dominated by the hot inner loop and not the store masking.
    if (n_idx < n) {
        auto *bias_ptr = reinterpret_cast<const int32_t *>(tile);
        auto *weight_ptr =
            reinterpret_cast<const int8_t *>(tile + block_dim * diff);
        auto *scale_ptr = reinterpret_cast<const float32_t *>(
            weight_ptr + (k_groups * block_dim * diff));
        // load bias
        size_t ti = __builtin_ripple_get_index(B, 0);
        size_t ti_int8 = __builtin_ripple_get_index(B_int8, 0);
        size_t group_idx = __builtin_ripple_get_index(B_exp, 0);
        int32_t tmp = bias_ptr[ti];
        for (size_t g = 0; g < k_groups; ++g) {
            int8_t weight = __builtin_ripple_reshape_i8(
                B_int8_mat, weight_ptr[g * block_dim * diff + ti_int8]);
            // reduce along dimension 1, reshape
            int32_t res = __builtin_ripple_reduceadd_i32(
                1, weight * a[g * diff + group_idx]);
            tmp += __builtin_ripple_reshape_i32(B, res);
        }
        float32_t scale = scale_ptr[ti];
        // clamp and store
        tmp = (int32_t)nearbyintf((float32_t)tmp * scale) + zero_point;
        tmp = std::max(clamp_min, std::min(clamp_max, tmp));
        if (n_idx + ti < n)
            c[n_idx + ti] = tmp;
    }
}

} // namespace

namespace ripple_test_suite {

enum KernelT {
  Reference,
  RippleOpt,
};

template <KernelT KT, unsigned N, unsigned K> class VecmatI8Test : public Test {
    static constexpr unsigned K_groups = (K + K_GROUP - 1) / K_GROUP;
    int32_t clamp_min, clamp_max, zero_point;
    struct kai_rhs_pack_qsi8cx_params rhs_pack_params;
    // A is zero-padded to a multiple of K_GROUP.
    std::vector<int8_t> A, B, C, Ref;
    std::vector<int32_t> Bias;
    std::vector<float> Scales;
    std::vector<int8_t> B_packed;

public:
    VecmatI8Test(TestFramework &TestFramework) : Test(TestFramework) { }

    std::pair<bool, std::string> xfail() const override {
        return {svcntsb() != 64,
                "Runtime streaming VL is not the 512 bits the vector library "
                "assumes."};
    }

    void prepare(unsigned) override {
        auto randInt8 = [&]() -> int8_t {
            return static_cast<int8_t>(static_cast<uint8_t>(
                F().random() * std::numeric_limits<uint8_t>::max()));
        };
        A.assign(K_groups * K_GROUP, 0);
        B.resize(K * N);
        C.assign(N, 0);
        Ref.assign(N, 0);
        Bias.resize(N);
        Scales.resize(N);
        B_packed.assign(
            kai_get_rhs_packed_size_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
                N, K),
            0);

        for (unsigned i = 0; i < K; ++i)
            A[i] = randInt8();

        for (unsigned i = 0; i < N * K; ++i)
            B[i] = randInt8();

        // The dot product of random int8 values grows like sqrt(K) times the
        // typical size of one product (~128 * 64). Size the bias and scales by
        // it so most outputs land inside the int8 range instead of saturating
        // at the clamp.
        const double acc_range = sqrt(static_cast<double>(K)) * 128 * 64;
        for (unsigned i = 0; i < N; ++i) {
            Bias[i] = static_cast<int32_t>((randn() * 2 - 1) * acc_range);
            Scales[i] = static_cast<float>((0.5 + randn()) * 32 / acc_range);
        }

        clamp_min = std::numeric_limits<int8_t>::min();
        clamp_max = std::numeric_limits<int8_t>::max();
        zero_point = randInt8();
        rhs_pack_params = {
            /*lhs_zero_point=*/randInt8(),
            /*scale_multiplier=*/static_cast<float>(0.5 + randn()),
        };

        const size_t nr =
            kai_get_nr_matmul_clamp_qai8_qai8_qsi8cxp2vlx4sb_1x16vl_sme2_dot();
        const size_t kr =
            kai_get_kr_matmul_clamp_qai8_qai8_qsi8cxp2vlx4sb_1x16vl_sme2_dot();
        const size_t sr =
            kai_get_sr_matmul_clamp_qai8_qai8_qsi8cxp2vlx4sb_1x16vl_sme2_dot();
        kai_run_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
            /*num_groups=*/1, N, K, nr, kr, sr,
            /*rhs_stride_row=*/N * sizeof(int8_t), B.data(), Bias.data(),
            Scales.data(), B_packed.data(), /*extra_bytes=*/0,
            &rhs_pack_params);

        vecmat_i8_i8_i8_ref(A.data(), B.data(), Bias.data(), Scales.data(),
                            Ref.data(), N, K, clamp_min, clamp_max,
                            zero_point, rhs_pack_params.lhs_zero_point,
                            rhs_pack_params.scale_multiplier);
    }

    void run(unsigned) override {
        if (KT == KernelT::Reference) {
            const struct kai_matmul_requantize32_params params = {
                /*min_value=*/clamp_min,
                /*max_value=*/clamp_max,
                /*output_zero_point=*/zero_point,
            };
            kai_run_matmul_clamp_qai8_qai8_qsi8cxp2vlx4sb_1x16vl_sme2_dot(
                /*m=*/1, N, K, A.data(), B_packed.data(), C.data(),
                /*dst_stride_row=*/N * sizeof(int8_t),
                /*dst_stride_col=*/sizeof(int8_t), &params);
        }
        if (KT == KernelT::RippleOpt)
            ripple_vecmat_i8_i8_i8p_ssve_sdot(A.data(), B_packed.data(),
                                              C.data(), N, K, clamp_min,
                                              clamp_max, zero_point);
    }

    bool verify() const override {
        return isclose(N, Ref.data(), C.data());
    }

};

DefineTest<VecmatI8Test<RippleOpt, 1000, 1000>> VecmatI8TestInstance_1("i8_vecmat_1000x1000.ripple");
DefineTest<VecmatI8Test<Reference, 1000, 1000>> RefVecmatI8TestInstance_1("i8_vecmat_1000x1000.reference");
DefineTest<VecmatI8Test<RippleOpt, 900, 1100>> VecmatI8TestInstance_2("i8_vecmat_900x1100.ripple");
DefineTest<VecmatI8Test<Reference, 900, 1100>> RefVecmatI8TestInstance_2("i8_vecmat_900x1100.reference");
DefineTest<VecmatI8Test<RippleOpt, 1100, 900>> VecmatI8TestInstance_3("i8_vecmat_1100x900.ripple");
DefineTest<VecmatI8Test<Reference, 1100, 900>> RefVecmatI8TestInstance_3("i8_vecmat_1100x900.reference");
DefineTest<VecmatI8Test<RippleOpt, 20, 20>> VecmatI8TestInstance_4("i8_vecmat_20x20.ripple");
DefineTest<VecmatI8Test<Reference, 20, 20>> RefVecmatI8TestInstance_4("i8_vecmat_20x20.reference");
DefineTest<VecmatI8Test<RippleOpt, 10, 30>> VecmatI8TestInstance_5("i8_vecmat_10x30.ripple");
DefineTest<VecmatI8Test<Reference, 10, 30>> RefVecmatI8TestInstance_5("i8_vecmat_10x30.reference");
DefineTest<VecmatI8Test<RippleOpt, 30, 10>> VecmatI8TestInstance_6("i8_vecmat_30x10.ripple");
DefineTest<VecmatI8Test<Reference, 30, 10>> RefVecmatI8TestInstance_6("i8_vecmat_30x10.reference");
DefineTest<VecmatI8Test<RippleOpt, 512, 1>> VecmatI8TestInstance_7("i8_vecmat_512x1.ripple");
DefineTest<VecmatI8Test<Reference, 512, 1>> RefVecmatI8TestInstance_7("i8_vecmat_512x1.reference");
DefineTest<VecmatI8Test<RippleOpt, 1, 512>> VecmatI8TestInstance_8("i8_vecmat_1x512.ripple");
DefineTest<VecmatI8Test<Reference, 1, 512>> RefVecmatI8TestInstance_8("i8_vecmat_1x512.reference");
// K not a multiple of 4 exercises the zero-padded last group.
DefineTest<VecmatI8Test<RippleOpt, 33, 7>> VecmatI8TestInstance_9("i8_vecmat_33x7.ripple");
DefineTest<VecmatI8Test<Reference, 33, 7>> RefVecmatI8TestInstance_9("i8_vecmat_33x7.reference");

} // namespace ripple_test_suite
