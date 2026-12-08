//===----------------------------------------------------------------------===//
//
// (c) 2026 Qualcomm Technologies, Inc. All rights reserved.
//
// See https://spdx.org/licenses/BSD-3-Clause-Clear.html for license information.
// SPDX-License-Identifier: BSD-3-Clause-Clear
//
//===----------------------------------------------------------------------===//

// Small Ripple vector library for the int8 vecmat (GEMV) kernel.
//
// Ripple replaces calls to the scalar function `sdot_i8` that have tensor
// arguments of shape [32 x i32] (arg 0) and [128 x i8] (arg 2) with
// `ripple_pure_arg0_t32i32_arg2_t128i8_sdot_i8`, which is implemented with
// streaming SVE SDOT. Assumes 512-bit streaming vectors
// (-msve-streaming-vector-bits=512).

#pragma once

#include <arm_sve.h>
#include <stdint.h>

#define RIPPLE_VECMAT_I8_CANDIDATE                                             \
  static inline __attribute__((ripple_vector_candidate, unused))

typedef int8_t __attribute__((vector_size(64))) t64i8;
typedef int8_t __attribute__((vector_size(128))) t128i8;
typedef int32_t __attribute__((vector_size(64))) t16i32;
typedef int32_t __attribute__((vector_size(128))) t32i32;

// Right now, inlining ripple functions is broken due to streaming
// incompatibilities. Once these are fixed, we can use manipulations like
// ripple_to_vec and vec_to_ripple. For now, this is our workaround.
union VecmatI8DoubleVector {
  t128i8 I8Vector;
  t32i32 I32Vector;
  t64i8 I8Vectors[2];
  t16i32 I32Vectors[2];
};
typedef union VecmatI8DoubleVector VecmatI8DoubleVector;

#ifdef __cplusplus
extern "C" {
#endif

/// Scalar placeholder. Called with acc as a [32 x i32] tensor, a as 4
/// packed int8 LHS values and b as a [128 x i8] tensor holding 4 int8 RHS
/// values per output column; Ripple swaps it for the vector version below.
static __attribute__((noinline)) int32_t sdot_i8(int32_t acc, int32_t a,
                                                 int8_t b) {
  return acc + a * b;
}

RIPPLE_VECMAT_I8_CANDIDATE t32i32 ripple_pure_arg0_t32i32_arg2_t128i8_sdot_i8(
    t32i32 accumulator, int32_t a, t128i8 matrix) __arm_streaming {
  VecmatI8DoubleVector Acc = {.I32Vector = accumulator};
  VecmatI8DoubleVector Mat = {.I8Vector = matrix};
  svint8_t A = svreinterpret_s8_s32(svdup_s32(a));
  Acc.I32Vectors[0] = svdot(Acc.I32Vectors[0], A, Mat.I8Vectors[0]);
  Acc.I32Vectors[1] = svdot(Acc.I32Vectors[1], A, Mat.I8Vectors[1]);
  return Acc.I32Vector;
}

#ifdef __cplusplus
}
#endif
