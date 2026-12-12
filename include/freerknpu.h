#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct freerknpu_device;
struct freerknpu_weight;

// Return zero or negative errno. NULL selects FREERKNPU_DRIVER or "auto".
// "rknpu-exclusive" holds the vendor card lock until close. Returns -EWOULDBLOCK if busy.
int freerknpu_open(struct freerknpu_device ** out, const char * driver);
// Wait for all callers to finish before closing.
void freerknpu_close(struct freerknpu_device * device);

// Synchronous C[M,N] = A[M,K] W[N,K]^T. Disjoint contiguous row-major arrays.
// A and W contain finite IEEE binary16 bits. M=1..512, N,K=32..4096 in steps of 32.
// On error discard the output. Reopen after a driver error.
int freerknpu_matmul(struct freerknpu_device * device, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t * a, const uint16_t * w, float * c);

// Pack W once, then reuse it across calls. Free before closing the device, or let
// freerknpu_close release it. The weight is immutable after prepare.
int freerknpu_weight_prepare(struct freerknpu_device * device, uint32_t n, uint32_t k,
                             const uint16_t * w, struct freerknpu_weight ** out);
void freerknpu_weight_free(struct freerknpu_device * device, struct freerknpu_weight * weight);
int freerknpu_matmul_prepared(struct freerknpu_device * device, uint32_t m,
                              const uint16_t * a, const struct freerknpu_weight * weight,
                              float * c);

#ifdef __cplusplus
}
#endif
