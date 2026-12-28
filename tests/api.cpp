#include "freerknpu.h"

#include <cerrno>
#include <cstdlib>

int main() {
    if (freerknpu_open(nullptr, nullptr) != -EINVAL) {
        return 1;
    }

    freerknpu_device *device = nullptr;
    if (freerknpu_open(&device, "invalid") != -EINVAL || device != nullptr) {
        return 1;
    }

    if (freerknpu_matmul(nullptr, 32, 32, 32, nullptr, nullptr, nullptr) != -EINVAL) {
        return 1;
    }

    uint16_t a[32] = {};
    uint16_t w[32 * 32] = {};
    float c[32] = {};
    if (freerknpu_matmul(nullptr, 1, 32, 32, a, w, c) != -EINVAL) {
        return 1;
    }

    freerknpu_weight *weight = nullptr;
    if (freerknpu_weight_prepare(nullptr, 32, 32, w, &weight) != -EINVAL || weight ||
        freerknpu_matmul_prepared(nullptr, 1, a, nullptr, c) != -EINVAL) {
        return 1;
    }
    float af[32] = {};
    int8_t wi[32 * 32] = {};
    if (freerknpu_matmul_i8(nullptr, 1, 32, 32, af, wi, nullptr, c) != -EINVAL ||
        freerknpu_weight_prepare_i8(nullptr, 32, 32, wi, nullptr, &weight) != -EINVAL || weight ||
        freerknpu_matmul_prepared_i8(nullptr, 1, af, nullptr, c) != -EINVAL ||
        freerknpu_matmul_prepared_i8_multi(nullptr, 1, af, 1, nullptr, nullptr) != -EINVAL ||
        freerknpu_ffn_swiglu_i8(nullptr, 1, af, nullptr, nullptr, nullptr, c) != -EINVAL ||
        freerknpu_ffn_glu_i8(nullptr, 1, af, nullptr, nullptr, nullptr, FREERKNPU_GLU_GEGLU, c) != -EINVAL ||
        freerknpu_moe_ffn_glu_i8(nullptr, 1, af, nullptr, nullptr, nullptr, FREERKNPU_GLU_SWIGLU, nullptr) !=
            -EINVAL ||
        freerknpu_moe_ffn_glu_batched_i8(nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         FREERKNPU_GLU_SWIGLU, nullptr) != -EINVAL ||
        freerknpu_flash_attn_f16(nullptr, 1, 1, 1, 32, 32, 32, a, w, w, nullptr, 0, -1, 0.0f, c, 0, 0) !=
            -EINVAL ||
        freerknpu_flash_attn_strided(nullptr, 1, 1, 1, 32, 32, 32, af, 32, 32, 1.0f, w, 32, 32, w, 32, 32,
                                     nullptr, 0, -1, 0.0f, c, 0, 0) != -EINVAL) {
        return 1;
    }
    freerknpu_weight_free(nullptr, nullptr);
    freerknpu_close(nullptr);

    if (setenv("FREERKNPU_DRIVER", "invalid", 1) != 0 || freerknpu_open(&device, nullptr) != -EINVAL ||
        device != nullptr) {
        return 1;
    }
    if (unsetenv("FREERKNPU_DRIVER") != 0) {
        return 1;
    }
    int rc = freerknpu_open(&device, nullptr);
    if (!rc)
        freerknpu_close(device);
    return !rc || rc == -ENODEV || rc == -EACCES || rc == -EPERM ? 0 : 1;
}
