#include "freerknpu.h"

#include <errno.h>

int main(void) {
    if (!freerknpu_supports_matmul(512, 4097, 4096) || freerknpu_supports_matmul(0, 32, 32))
        return 1;
    struct freerknpu_device *device = 0;
    if (freerknpu_open(&device, "invalid") != -EINVAL || device)
        return 1;
    if (freerknpu_matmul(0, 32, 32, 32, 0, 0, 0) != -EINVAL)
        return 1;
    return 0;
}
