#include "freerknpu.h"

#include <cerrno>

// Device-independent checks. The hardware test covers the rest.
int main() {
    if (freerknpu_open(nullptr, nullptr) != -EINVAL) {
        return 1;
    }

    freerknpu_device * device = nullptr;
    if (freerknpu_open(&device, "invalid") != -EINVAL || device != nullptr) {
        return 1;
    }

    if (freerknpu_matmul(nullptr, 32, 32, 32, nullptr, nullptr, nullptr) != -EINVAL) {
        return 1;
    }

    uint16_t a[32] = {};
    uint16_t w[32 * 32] = {};
    float c[32] = {};
    if (freerknpu_matmul(nullptr, 32, 32, 32, a, w, c) != -EINVAL) {
        return 1;
    }

    // On a non-RK3588 host there is no device. On hardware, the standalone
    // test takes over, so this test passes either way.
    int rc = freerknpu_open(&device, nullptr);
    if (rc == 0) {
        freerknpu_close(device);
        return 0;
    }
    return rc == -ENODEV ? 0 : 1;
}
