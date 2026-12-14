#include "freerknpu.h"

#include <errno.h>

int main(void) {
    struct freerknpu_device *device = 0;
    if (freerknpu_open(&device, "invalid") != -EINVAL || device)
        return 1;
    if (freerknpu_matmul(device, 32, 32, 32, 0, 0, 0) != -EINVAL)
        return 1;
    return 0;
}
