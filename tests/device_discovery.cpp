#include "../src/device_discovery.h"

int main() {
    using namespace freerknpu_detail;
    if (candidate_error(ENOENT, false) != 0 || candidate_error(ENODEV, false) != 0)
        return 1;
    if (candidate_error(EACCES, false) != 0 || candidate_error(EPERM, false) != 0)
        return 1;
    if (candidate_error(EACCES, true) != -EACCES || candidate_error(EPERM, true) != -EPERM)
        return 1;
    if (candidate_error(EIO, false) != 0 || candidate_error(EIO, true) != -EIO)
        return 1;
    if (candidate_error(EBUSY, false) != 0 || candidate_error(EBUSY, true) != -EBUSY)
        return 1;
    if (candidate_error(EMFILE, false) != -EMFILE || candidate_error(ENFILE, false) != -ENFILE ||
        candidate_error(ENOMEM, false) != -ENOMEM)
        return 1;
    if (!driver_name_matches("/sys/bus/platform/drivers/rknpu", "rknpu"))
        return 1;
    if (!driver_name_matches("../../../bus/platform/drivers/RKNPU", "rknpu"))
        return 1;
    if (driver_name_matches("/sys/bus/platform/drivers/rockchip-drm", "rknpu"))
        return 1;
    if (!driver_name_matches("/sys/bus/platform/drivers/rocket", "rocket"))
        return 1;
    if (driver_name_matches("/sys/bus/platform/drivers/rocket", "rknpu"))
        return 1;
    return 0;
}
