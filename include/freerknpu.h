#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct freerknpu_device;
struct freerknpu_weight;

// Check driver access without allocating a device or taking an exclusive lock.
// Returns 0 or negative errno. Opening the device can still fail.
int freerknpu_probe(void);

// Offline shape check for both drivers. Does not check available memory.
bool freerknpu_supports_matmul(uint32_t m, uint32_t n, uint32_t k);

// Scheduling hint for FREERKNPU_DRIVER. For supported single rows,
// FREERKNPU_FORCE_MATMUL=cpu or 1 overrides the driver default (CPU or NPU).
bool freerknpu_prefers_matmul(uint32_t m, uint32_t n, uint32_t k);

// Functions returning int report 0 on success or a negative errno on failure.
// Discard the entire output of either matmul on failure. Invalid arguments
// (-EINVAL) and nonfinite inputs (-ERANGE) do not retire the device. Buffer,
// submission and synchronization failures retire it: subsequent valid calls
// to prepare or multiply return -EIO. After a driver error, finish outstanding
// calls, close, reopen and prepare weights again. Close frees all live weights.
// While one device in the process holds an exclusive session, either matmul on
// a shared vendor device returns -EBUSY without retiring it.
// driver: "auto", "rknpu", "rknpu-exclusive" or "rocket". NULL uses FREERKNPU_DRIVER,
// then "auto". "auto" tries rknpu first and falls back to rocket. "rknpu-exclusive"
// holds the card lock until close.
int freerknpu_open(struct freerknpu_device **out, const char *driver);
// Finish all calls before closing the device.
void freerknpu_close(struct freerknpu_device *device);

// Synchronous C[M,N] = A[M,K] W[N,K]^T on finite binary16 inputs
// M=1..4096, N>=1, K=1..16384. Query the linked library for shape support.
// Arrays must be contiguous and must not overlap.
int freerknpu_matmul(struct freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                     const uint16_t *w, float *c);

// Preparation copies W and fixes N and K. Use the weight only on its original device
// until free or device close. Finish all calls using the weight before freeing it.
int freerknpu_weight_prepare(struct freerknpu_device *device, uint32_t n, uint32_t k, const uint16_t *w,
                             struct freerknpu_weight **out);
void freerknpu_weight_free(struct freerknpu_device *device, struct freerknpu_weight *weight);
// Same input, output and shape requirements as freerknpu_matmul. N and K come from
// weight; each call supplies M.
int freerknpu_matmul_prepared(struct freerknpu_device *device, uint32_t m, const uint16_t *a,
                              const struct freerknpu_weight *weight, float *c);

// Synchronous C[M,N] = A[M,K] W[N,K]^T using dynamic per-row INT8 quantization
// of finite float32 A and per-row scaled INT8 weights (W_real[j,p] = w[j,p] * w_scale[j]).
// w_scale may be NULL to treat all weight scales as 1.0f.
// M=1..4096, N>=1, K=1..16384. Arrays must be contiguous and must not overlap.
int freerknpu_matmul_i8(struct freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const float *a,
                        const int8_t *w, const float *w_scale, float *c);
int freerknpu_weight_prepare_i8(struct freerknpu_device *device, uint32_t n, uint32_t k, const int8_t *w,
                                const float *w_scale, struct freerknpu_weight **out);
int freerknpu_matmul_prepared_i8(struct freerknpu_device *device, uint32_t m, const float *a,
                                 const struct freerknpu_weight *weight, float *c);
int freerknpu_matmul_prepared_i8_multi(struct freerknpu_device *device, uint32_t m, const float *a,
                                       uint32_t count, const struct freerknpu_weight *const *weights,
                                       float *const *outputs);

// Fused GLU FFN activation selector for freerknpu_ffn_glu_i8.
enum freerknpu_glu_op {
    FREERKNPU_GLU_SWIGLU = 0,
    FREERKNPU_GLU_GEGLU = 1,
    FREERKNPU_GLU_GEGLU_ERF = 2,
};

// Fused SwiGLU FFN: C[M,N_out] = (silu(A W_gate^T) * (A W_up^T)) W_down^T
int freerknpu_ffn_swiglu_i8(struct freerknpu_device *device, uint32_t m, const float *a,
                            const struct freerknpu_weight *w_gate, const struct freerknpu_weight *w_up,
                            const struct freerknpu_weight *w_down, float *c);
// Fused GLU FFN supporting SWIGLU, GEGLU (tanh approx), and GEGLU_ERF.
int freerknpu_ffn_glu_i8(struct freerknpu_device *device, uint32_t m, const float *a,
                         const struct freerknpu_weight *w_gate, const struct freerknpu_weight *w_up,
                         const struct freerknpu_weight *w_down, int glu_op, float *c);
// Batched m=1 fused GLU FFN across n_experts active experts sharing input a[1, K_in].
int freerknpu_moe_ffn_glu_i8(struct freerknpu_device *device, uint32_t n_experts, const float *a,
                             const struct freerknpu_weight *const *w_gate,
                             const struct freerknpu_weight *const *w_up,
                             const struct freerknpu_weight *const *w_down, int glu_op, float *const *outputs);
// Batched multi-token fused GLU FFN across n_experts active experts.
// Expert e processes m_per_expert[e] rows from inputs[e][m_per_expert[e], K_in]
// and writes outputs[e][m_per_expert[e], N_out].
int freerknpu_moe_ffn_glu_batched_i8(struct freerknpu_device *device, uint32_t n_experts,
                                     const uint32_t *m_per_expert, const float *const *inputs,
                                     const struct freerknpu_weight *const *w_gate,
                                     const struct freerknpu_weight *const *w_up,
                                     const struct freerknpu_weight *const *w_down, int glu_op,
                                     float *const *outputs);

// Fused FP16 prefill attention for n_kv KV-head groups (each with gh query heads):
//   Q [n_kv, gh, n_q, dk], K [n_kv, j_len, dk], Vt [n_kv, dv, j_len] (FP16),
//   optional mask [n_q, mask_stride] (FP16 additive, NULL if none),
//   causal_base: >= 0 selects pure causal prefix j <= causal_base + qi (ignoring mask), < 0 uses mask,
//   O written to out[(h * gh + u) * out_h_stride + qi * out_q_stride + d] (FP32; 0 defaults to [n_kv*gh, n_q,
//   dv]).
// Returns -ENOTSUP when the active driver or shape cannot use the fused path.
int freerknpu_flash_attn_f16(struct freerknpu_device *device, uint32_t n_kv, uint32_t gh, uint32_t n_q,
                             uint32_t dk, uint32_t dv, uint32_t j_len, const uint16_t *q, const uint16_t *k,
                             const uint16_t *vt, const uint16_t *mask, uint32_t mask_stride,
                             int32_t causal_base, float logit_softcap, float *out, uint32_t out_h_stride,
                             uint32_t out_q_stride);

// Fused FP16 prefill attention reading strided FP32 Q (scaled by q_scale) and strided FP16 K/V
// directly from the caller's layout (strides in elements) without intermediate copies.
int freerknpu_flash_attn_strided(struct freerknpu_device *device, uint32_t n_kv, uint32_t gh, uint32_t n_q,
                                 uint32_t dk, uint32_t dv, uint32_t j_len, const float *q_f32,
                                 uint32_t q_h_stride, uint32_t q_q_stride, float q_scale, const uint16_t *k,
                                 uint32_t k_h_stride, uint32_t k_tok_stride, const uint16_t *v,
                                 uint32_t v_h_stride, uint32_t v_tok_stride, const uint16_t *mask,
                                 uint32_t mask_stride, int32_t causal_base, float logit_softcap, float *out,
                                 uint32_t out_h_stride, uint32_t out_q_stride);

// Thread safety: calls on one device are serialized by an internal lock, so one device
// may be shared between threads but gains no parallelism. Different devices are
// independent. close and weight_free must not run concurrently with calls that use
// the device or weight.

#ifdef __cplusplus
}
#endif
