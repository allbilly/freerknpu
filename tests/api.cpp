#include "freerknpu.h"

#include <cerrno>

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
    freerknpu_weight_free(nullptr, nullptr);
    freerknpu_close(nullptr);
    int rc = freerknpu_open(&device, nullptr);
    if (!rc)
        freerknpu_close(device);
    return !rc || rc == -ENODEV ? 0 : 1;
}
