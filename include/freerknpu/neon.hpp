#pragma once

#include <algorithm>
#include <arm_neon.h>
#include <stdint.h>
#include <cstring>

namespace freerknpu {
namespace neon {

// Rotate n_dims (even) starting at n_offs within head_dim. Tables contain n_dims/2
// entries. is_normal pairs adjacent values; otherwise pair the two halves.
// Input and output may be identical or disjoint.
inline void rope_head_f32(const float *sp, float *dp, int head_dim, int n_dims, int n_offs, bool is_normal,
                          const float *cos_t, const float *sin_t) {
    if (dp != sp && n_offs > 0) {
        std::memcpy(dp, sp, static_cast<size_t>(n_offs) * sizeof(float));
    }
    const float *sp_r = sp + n_offs;
    float *dp_r = dp + n_offs;
    const int half = n_dims / 2;
    if (!is_normal) {
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
            float32x4_t x0 = vld1q_f32(sp_r + i), x1 = vld1q_f32(sp_r + half + i);
            vst1q_f32(dp_r + i, vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(dp_r + half + i, vfmaq_f32(vmulq_f32(x1, c), x0, s));
        }
        for (; i < half; ++i) {
            const float x0 = sp_r[i], x1 = sp_r[half + i], c = cos_t[i], s = sin_t[i];
            dp_r[i] = x0 * c - x1 * s;
            dp_r[half + i] = x0 * s + x1 * c;
        }
    } else {
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
            float32x4x2_t x = vld2q_f32(sp_r + 2 * i);
            float32x4x2_t y;
            y.val[0] = vfmsq_f32(vmulq_f32(x.val[0], c), x.val[1], s);
            y.val[1] = vfmaq_f32(vmulq_f32(x.val[1], c), x.val[0], s);
            vst2q_f32(dp_r + 2 * i, y);
        }
        for (; i < half; ++i) {
            const float x0 = sp_r[2 * i], x1 = sp_r[2 * i + 1], c = cos_t[i], s = sin_t[i];
            dp_r[2 * i] = x0 * c - x1 * s;
            dp_r[2 * i + 1] = x0 * s + x1 * c;
        }
    }
    const int tail_off = n_offs + n_dims;
    if (dp != sp && tail_off < head_dim) {
        std::memcpy(dp + tail_off, sp + tail_off, static_cast<size_t>(head_dim - tail_off) * sizeof(float));
    }
}

// Matrices are row-major with strides in floats. Output must not overlap inputs.
// 16x16 L1-staged 4x4 NEON transpose; requires rows and cols to be multiples of 4.
inline void transpose_f32_4x4(const float *src, int64_t src_ld, float *dst, int64_t dst_ld, int64_t rows,
                              int64_t cols) {
    alignas(64) float tile[16][20];
    for (int64_t ib = 0; ib < rows; ib += 16) {
        const int64_t rb = std::min<int64_t>(16, rows - ib);
        for (int64_t jb = 0; jb < cols; jb += 16) {
            const int64_t cb = std::min<int64_t>(16, cols - jb);
            for (int64_t ii = 0; ii < rb; ii += 4) {
                const float *s0 = src + (ib + ii + 0) * src_ld + jb;
                const float *s1 = src + (ib + ii + 1) * src_ld + jb;
                const float *s2 = src + (ib + ii + 2) * src_ld + jb;
                const float *s3 = src + (ib + ii + 3) * src_ld + jb;
                for (int64_t jj = 0; jj < cb; jj += 4) {
                    float32x4_t r0 = vld1q_f32(s0 + jj);
                    float32x4_t r1 = vld1q_f32(s1 + jj);
                    float32x4_t r2 = vld1q_f32(s2 + jj);
                    float32x4_t r3 = vld1q_f32(s3 + jj);
                    float32x4_t t0 = vtrn1q_f32(r0, r1);
                    float32x4_t t1 = vtrn2q_f32(r0, r1);
                    float32x4_t t2 = vtrn1q_f32(r2, r3);
                    float32x4_t t3 = vtrn2q_f32(r2, r3);
                    vst1q_f32(tile[jj + 0] + ii, vreinterpretq_f32_f64(vtrn1q_f64(
                                                     vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                    vst1q_f32(tile[jj + 1] + ii, vreinterpretq_f32_f64(vtrn1q_f64(
                                                     vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                    vst1q_f32(tile[jj + 2] + ii, vreinterpretq_f32_f64(vtrn2q_f64(
                                                     vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                    vst1q_f32(tile[jj + 3] + ii, vreinterpretq_f32_f64(vtrn2q_f64(
                                                     vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                }
            }
            for (int64_t jj = 0; jj < cb; ++jj) {
                float *d = dst + (jb + jj) * dst_ld + ib;
                for (int64_t ii = 0; ii < rb; ii += 4) {
                    vst1q_f32(d + ii, vld1q_f32(tile[jj] + ii));
                }
            }
        }
    }
}

// lower_tri_out leaves upper tiles unspecified. lower_tri_a requires zeroes above the diagonal.
// 8x8 / 4x8 FP32 NEON GEMM: C[M, N] = beta_c * C[M, N] + alpha * A[M, K] @ B[K, N].
// Requires M, N, K multiples of 4.
inline void gemm_f32_4x4(int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B,
                         int64_t ldb, float *C, int64_t ldc, float alpha, float beta_c, bool lower_tri_out,
                         bool lower_tri_a) {
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vbeta = vdupq_n_f32(beta_c);
    auto store_row2 = [&](float *d, float32x4_t c0, float32x4_t c1) {
        if (beta_c == 0.0f && alpha == 1.0f) {
            vst1q_f32(d, c0);
            vst1q_f32(d + 4, c1);
        } else if (beta_c == 1.0f && alpha == -1.0f) {
            vst1q_f32(d, vsubq_f32(vld1q_f32(d), c0));
            vst1q_f32(d + 4, vsubq_f32(vld1q_f32(d + 4), c1));
        } else if (beta_c == 0.0f) {
            vst1q_f32(d, vmulq_f32(c0, valpha));
            vst1q_f32(d + 4, vmulq_f32(c1, valpha));
        } else if (alpha == 1.0f) {
            vst1q_f32(d, vfmaq_f32(c0, vld1q_f32(d), vbeta));
            vst1q_f32(d + 4, vfmaq_f32(c1, vld1q_f32(d + 4), vbeta));
        } else {
            vst1q_f32(d, vfmaq_f32(vmulq_f32(vld1q_f32(d), vbeta), c0, valpha));
            vst1q_f32(d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(d + 4), vbeta), c1, valpha));
        }
    };
    alignas(64) float bp[256 * 8];
    const bool pack_b = (K <= 256 && M >= 32);
    int64_t j = 0;
    for (; j + 8 <= N; j += 8) {
        if (pack_b) {
            for (int64_t k = 0; k < K; ++k) {
                const float *bk = B + k * ldb + j;
                vst1q_f32(bp + k * 8 + 0, vld1q_f32(bk));
                vst1q_f32(bp + k * 8 + 4, vld1q_f32(bk + 4));
            }
        }
        const int64_t i_start = lower_tri_out ? j : 0;
        int64_t i = i_start;
        if (pack_b) {
            for (; i + 8 <= M; i += 8) {
                const float *a0 = A + (i + 0) * lda, *a1 = A + (i + 1) * lda;
                const float *a2 = A + (i + 2) * lda, *a3 = A + (i + 3) * lda;
                const float *a4 = A + (i + 4) * lda, *a5 = A + (i + 5) * lda;
                const float *a6 = A + (i + 6) * lda, *a7 = A + (i + 7) * lda;
                const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 8) : K;
                float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0);
                float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
                float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0);
                float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
                float32x4_t c40 = vdupq_n_f32(0), c41 = vdupq_n_f32(0);
                float32x4_t c50 = vdupq_n_f32(0), c51 = vdupq_n_f32(0);
                float32x4_t c60 = vdupq_n_f32(0), c61 = vdupq_n_f32(0);
                float32x4_t c70 = vdupq_n_f32(0), c71 = vdupq_n_f32(0);
                for (int64_t k = 0; k < k_end; k += 4) {
                    const float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k);
                    const float32x4_t va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                    const float32x4_t va4 = vld1q_f32(a4 + k), va5 = vld1q_f32(a5 + k);
                    const float32x4_t va6 = vld1q_f32(a6 + k), va7 = vld1q_f32(a7 + k);
                    const float *bp_k = bp + k * 8;
                    float32x4_t b0, b1;
                    b0 = vld1q_f32(bp_k + 0);
                    b1 = vld1q_f32(bp_k + 4);
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 0);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 0);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 0);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 0);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 0);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 0);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 0);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 0);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 0);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 0);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 0);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 0);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 0);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 0);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 0);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 0);
                    b0 = vld1q_f32(bp_k + 8);
                    b1 = vld1q_f32(bp_k + 12);
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 1);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 1);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 1);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 1);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 1);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 1);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 1);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 1);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 1);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 1);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 1);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 1);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 1);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 1);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 1);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 1);
                    b0 = vld1q_f32(bp_k + 16);
                    b1 = vld1q_f32(bp_k + 20);
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 2);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 2);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 2);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 2);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 2);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 2);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 2);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 2);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 2);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 2);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 2);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 2);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 2);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 2);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 2);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 2);
                    b0 = vld1q_f32(bp_k + 24);
                    b1 = vld1q_f32(bp_k + 28);
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 3);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 3);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 3);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 3);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 3);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 3);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 3);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 3);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 3);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 3);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 3);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 3);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 3);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 3);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 3);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 3);
                }
                store_row2(C + (i + 0) * ldc + j, c00, c01);
                store_row2(C + (i + 1) * ldc + j, c10, c11);
                store_row2(C + (i + 2) * ldc + j, c20, c21);
                store_row2(C + (i + 3) * ldc + j, c30, c31);
                store_row2(C + (i + 4) * ldc + j, c40, c41);
                store_row2(C + (i + 5) * ldc + j, c50, c51);
                store_row2(C + (i + 6) * ldc + j, c60, c61);
                store_row2(C + (i + 7) * ldc + j, c70, c71);
            }
        } else {
            for (; i + 8 <= M; i += 8) {
                const float *a0 = A + (i + 0) * lda, *a1 = A + (i + 1) * lda;
                const float *a2 = A + (i + 2) * lda, *a3 = A + (i + 3) * lda;
                const float *a4 = A + (i + 4) * lda, *a5 = A + (i + 5) * lda;
                const float *a6 = A + (i + 6) * lda, *a7 = A + (i + 7) * lda;
                const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 8) : K;
                float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0);
                float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
                float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0);
                float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
                float32x4_t c40 = vdupq_n_f32(0), c41 = vdupq_n_f32(0);
                float32x4_t c50 = vdupq_n_f32(0), c51 = vdupq_n_f32(0);
                float32x4_t c60 = vdupq_n_f32(0), c61 = vdupq_n_f32(0);
                float32x4_t c70 = vdupq_n_f32(0), c71 = vdupq_n_f32(0);
                const float *b_ptr = B + j;
                for (int64_t k = 0; k < k_end; k += 4) {
                    const float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k);
                    const float32x4_t va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                    const float32x4_t va4 = vld1q_f32(a4 + k), va5 = vld1q_f32(a5 + k);
                    const float32x4_t va6 = vld1q_f32(a6 + k), va7 = vld1q_f32(a7 + k);
                    float32x4_t b0, b1;
                    b0 = vld1q_f32(b_ptr);
                    b1 = vld1q_f32(b_ptr + 4);
                    b_ptr += ldb;
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 0);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 0);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 0);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 0);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 0);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 0);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 0);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 0);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 0);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 0);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 0);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 0);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 0);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 0);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 0);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 0);
                    b0 = vld1q_f32(b_ptr);
                    b1 = vld1q_f32(b_ptr + 4);
                    b_ptr += ldb;
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 1);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 1);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 1);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 1);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 1);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 1);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 1);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 1);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 1);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 1);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 1);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 1);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 1);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 1);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 1);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 1);
                    b0 = vld1q_f32(b_ptr);
                    b1 = vld1q_f32(b_ptr + 4);
                    b_ptr += ldb;
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 2);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 2);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 2);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 2);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 2);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 2);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 2);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 2);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 2);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 2);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 2);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 2);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 2);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 2);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 2);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 2);
                    b0 = vld1q_f32(b_ptr);
                    b1 = vld1q_f32(b_ptr + 4);
                    b_ptr += ldb;
                    c00 = vfmaq_laneq_f32(c00, b0, va0, 3);
                    c01 = vfmaq_laneq_f32(c01, b1, va0, 3);
                    c10 = vfmaq_laneq_f32(c10, b0, va1, 3);
                    c11 = vfmaq_laneq_f32(c11, b1, va1, 3);
                    c20 = vfmaq_laneq_f32(c20, b0, va2, 3);
                    c21 = vfmaq_laneq_f32(c21, b1, va2, 3);
                    c30 = vfmaq_laneq_f32(c30, b0, va3, 3);
                    c31 = vfmaq_laneq_f32(c31, b1, va3, 3);
                    c40 = vfmaq_laneq_f32(c40, b0, va4, 3);
                    c41 = vfmaq_laneq_f32(c41, b1, va4, 3);
                    c50 = vfmaq_laneq_f32(c50, b0, va5, 3);
                    c51 = vfmaq_laneq_f32(c51, b1, va5, 3);
                    c60 = vfmaq_laneq_f32(c60, b0, va6, 3);
                    c61 = vfmaq_laneq_f32(c61, b1, va6, 3);
                    c70 = vfmaq_laneq_f32(c70, b0, va7, 3);
                    c71 = vfmaq_laneq_f32(c71, b1, va7, 3);
                }
                store_row2(C + (i + 0) * ldc + j, c00, c01);
                store_row2(C + (i + 1) * ldc + j, c10, c11);
                store_row2(C + (i + 2) * ldc + j, c20, c21);
                store_row2(C + (i + 3) * ldc + j, c30, c31);
                store_row2(C + (i + 4) * ldc + j, c40, c41);
                store_row2(C + (i + 5) * ldc + j, c50, c51);
                store_row2(C + (i + 6) * ldc + j, c60, c61);
                store_row2(C + (i + 7) * ldc + j, c70, c71);
            }
        }
        for (; i < M; i += 4) {
            const float *a0 = A + (i + 0) * lda;
            const float *a1 = A + (i + 1) * lda;
            const float *a2 = A + (i + 2) * lda;
            const float *a3 = A + (i + 3) * lda;
            const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 4) : K;
            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
            for (int64_t k = 0; k < k_end; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                const float *bk0 = pack_b ? (bp + (k + 0) * 8) : (B + (k + 0) * ldb + j);
                const float *bk1 = pack_b ? (bp + (k + 1) * 8) : (B + (k + 1) * ldb + j);
                const float *bk2 = pack_b ? (bp + (k + 2) * 8) : (B + (k + 2) * ldb + j);
                const float *bk3 = pack_b ? (bp + (k + 3) * 8) : (B + (k + 3) * ldb + j);
                float32x4_t b0, b1;
                b0 = vld1q_f32(bk0);
                b1 = vld1q_f32(bk0 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 0);
                c01 = vfmaq_laneq_f32(c01, b1, va0, 0);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 0);
                c11 = vfmaq_laneq_f32(c11, b1, va1, 0);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 0);
                c21 = vfmaq_laneq_f32(c21, b1, va2, 0);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 0);
                c31 = vfmaq_laneq_f32(c31, b1, va3, 0);
                b0 = vld1q_f32(bk1);
                b1 = vld1q_f32(bk1 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 1);
                c01 = vfmaq_laneq_f32(c01, b1, va0, 1);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 1);
                c11 = vfmaq_laneq_f32(c11, b1, va1, 1);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 1);
                c21 = vfmaq_laneq_f32(c21, b1, va2, 1);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 1);
                c31 = vfmaq_laneq_f32(c31, b1, va3, 1);
                b0 = vld1q_f32(bk2);
                b1 = vld1q_f32(bk2 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 2);
                c01 = vfmaq_laneq_f32(c01, b1, va0, 2);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 2);
                c11 = vfmaq_laneq_f32(c11, b1, va1, 2);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 2);
                c21 = vfmaq_laneq_f32(c21, b1, va2, 2);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 2);
                c31 = vfmaq_laneq_f32(c31, b1, va3, 2);
                b0 = vld1q_f32(bk3);
                b1 = vld1q_f32(bk3 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 3);
                c01 = vfmaq_laneq_f32(c01, b1, va0, 3);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 3);
                c11 = vfmaq_laneq_f32(c11, b1, va1, 3);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 3);
                c21 = vfmaq_laneq_f32(c21, b1, va2, 3);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 3);
                c31 = vfmaq_laneq_f32(c31, b1, va3, 3);
            }
            store_row2(C + (i + 0) * ldc + j, c00, c01);
            store_row2(C + (i + 1) * ldc + j, c10, c11);
            store_row2(C + (i + 2) * ldc + j, c20, c21);
            store_row2(C + (i + 3) * ldc + j, c30, c31);
        }
    }
    if (j < N) {
        const int64_t i_start = lower_tri_out ? j : 0;
        for (int64_t i = i_start; i < M; i += 4) {
            const float *a0 = A + (i + 0) * lda;
            const float *a1 = A + (i + 1) * lda;
            const float *a2 = A + (i + 2) * lda;
            const float *a3 = A + (i + 3) * lda;
            const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 4) : K;
            float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0), c3 = vdupq_n_f32(0);
            for (int64_t k = 0; k < k_end; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                float32x4_t b0;
                b0 = vld1q_f32(B + (k + 0) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 0);
                c1 = vfmaq_laneq_f32(c1, b0, va1, 0);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 0);
                c3 = vfmaq_laneq_f32(c3, b0, va3, 0);
                b0 = vld1q_f32(B + (k + 1) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 1);
                c1 = vfmaq_laneq_f32(c1, b0, va1, 1);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 1);
                c3 = vfmaq_laneq_f32(c3, b0, va3, 1);
                b0 = vld1q_f32(B + (k + 2) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 2);
                c1 = vfmaq_laneq_f32(c1, b0, va1, 2);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 2);
                c3 = vfmaq_laneq_f32(c3, b0, va3, 2);
                b0 = vld1q_f32(B + (k + 3) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 3);
                c1 = vfmaq_laneq_f32(c1, b0, va1, 3);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 3);
                c3 = vfmaq_laneq_f32(c3, b0, va3, 3);
            }
            float *d0 = C + (i + 0) * ldc + j;
            float *d1 = C + (i + 1) * ldc + j;
            float *d2 = C + (i + 2) * ldc + j;
            float *d3 = C + (i + 3) * ldc + j;
            if (beta_c == 0.0f && alpha == 1.0f) {
                vst1q_f32(d0, c0);
                vst1q_f32(d1, c1);
                vst1q_f32(d2, c2);
                vst1q_f32(d3, c3);
            } else if (beta_c == 1.0f && alpha == -1.0f) {
                vst1q_f32(d0, vsubq_f32(vld1q_f32(d0), c0));
                vst1q_f32(d1, vsubq_f32(vld1q_f32(d1), c1));
                vst1q_f32(d2, vsubq_f32(vld1q_f32(d2), c2));
                vst1q_f32(d3, vsubq_f32(vld1q_f32(d3), c3));
            } else if (beta_c == 0.0f) {
                vst1q_f32(d0, vmulq_f32(c0, valpha));
                vst1q_f32(d1, vmulq_f32(c1, valpha));
                vst1q_f32(d2, vmulq_f32(c2, valpha));
                vst1q_f32(d3, vmulq_f32(c3, valpha));
            } else {
                vst1q_f32(d0, vfmaq_f32(vmulq_f32(vld1q_f32(d0), vbeta), c0, valpha));
                vst1q_f32(d1, vfmaq_f32(vmulq_f32(vld1q_f32(d1), vbeta), c1, valpha));
                vst1q_f32(d2, vfmaq_f32(vmulq_f32(vld1q_f32(d2), vbeta), c2, valpha));
                vst1q_f32(d3, vfmaq_f32(vmulq_f32(vld1q_f32(d3), vbeta), c3, valpha));
            }
        }
    }
}

} // namespace neon
} // namespace freerknpu
