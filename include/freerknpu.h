#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct freerknpu_device;
struct freerknpu_weight;

// Functions returning int report 0 on success or a negative errno on failure.
// A null driver uses FREERKNPU_DRIVER or "auto". "rknpu-exclusive" holds the card lock until close.
int freerknpu_open(struct freerknpu_device **out, const char *driver);
void freerknpu_close(struct freerknpu_device *device);

// Synchronous C[M,N] = A[M,K] W[N,K]^T on finite binary16 inputs (M=1..512, N,K=32..4096 step 32).
int freerknpu_matmul(struct freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                     const uint16_t *w, float *c);

// Preparation copies W. Use the weight only on its original device until free or device close.
// Finish all calls using the weight before freeing it.
int freerknpu_weight_prepare(struct freerknpu_device *device, uint32_t n, uint32_t k, const uint16_t *w,
                             struct freerknpu_weight **out);
void freerknpu_weight_free(struct freerknpu_device *device, struct freerknpu_weight *weight);
int freerknpu_matmul_prepared(struct freerknpu_device *device, uint32_t m, const uint16_t *a,
                              const struct freerknpu_weight *weight, float *c);

#ifdef __cplusplus
}
#endif
