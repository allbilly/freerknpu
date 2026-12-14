#pragma once

#include <cerrno>
#include <cstring>
#include <strings.h>

namespace freerknpu_detail {

inline bool driver_name_matches(const char *sysfs_target, const char *wanted) {
    if (!sysfs_target || !wanted)
        return false;
    const char *base = std::strrchr(sysfs_target, '/');
    base = base ? base + 1 : sysfs_target;
    return ::strcasecmp(base, wanted) == 0;
}

inline int candidate_error(int error, bool driver_matches) {
    if (error == ENOENT || error == ENODEV)
        return 0;
    if (error == EMFILE || error == ENFILE || error == ENOMEM)
        return -error;
    return driver_matches ? -error : 0;
}

} // namespace freerknpu_detail
