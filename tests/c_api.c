#include "freerknpu.h"

#include <errno.h>

int main(void) {
    if (!freerknpu_supports_matmul(512, 4097, 4096) || freerknpu_supports_matmul(0, 32, 32))
        return 1;
    if (!freerknpu_supports_matmul(4096, 8193, 16384) || freerknpu_supports_matmul(4097, 32, 32) ||
        freerknpu_supports_matmul(1, 32, 16385))
        return 1;
    struct freerknpu_device *device = 0;
    if (freerknpu_open(&device, "invalid") != -EINVAL || device)
        return 1;
    if (freerknpu_matmul(0, 32, 32, 32, 0, 0, 0) != -EINVAL)
        return 1;
    if (freerknpu_matmul_i8(0, 32, 32, 32, 0, 0, 0, 0) != -EINVAL)
        return 1;
    if (freerknpu_ffn_swiglu_i8(0, 1, 0, 0, 0, 0, 0) != -EINVAL)
        return 1;
    if (freerknpu_ffn_glu_i8(0, 1, 0, 0, 0, 0, FREERKNPU_GLU_GEGLU, 0) != -EINVAL)
        return 1;
    if (freerknpu_moe_ffn_glu_i8(0, 1, 0, 0, 0, 0, FREERKNPU_GLU_SWIGLU, 0) != -EINVAL)
        return 1;
    if (freerknpu_moe_ffn_glu_batched_i8(0, 1, 0, 0, 0, 0, 0, FREERKNPU_GLU_SWIGLU, 0) != -EINVAL)
        return 1;
    if (freerknpu_flash_attn_strided(0, 1, 1, 1, 32, 32, 32, 0, 32, 32, 1.0f, 0, 32, 32, 0, 32, 32, 0, 0, -1,
                                     0.0f, 0, 0, 0) != -EINVAL)
        return 1;
    return 0;
}
