#include "device.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <libdrm/drm.h>
#include <new>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
// Vendor DRM ABI (domain zero, one blocking task on core zero).
struct mem_create {
    uint32_t handle, flags;
    uint64_t size, object, dma, sram;
    int32_t domain;
    uint32_t mask;
};
struct mem_map { uint32_t handle, pad; uint64_t offset; };
struct mem_destroy { uint32_t handle, pad; uint64_t object; };
struct mem_sync { uint32_t flags, pad; uint64_t object, offset, size; };
struct vendor_task {
    uint32_t flags, index, enable, interrupt, clear, status, count, offset;
    uint64_t commands;
};
struct vendor_submit {
    uint32_t flags, timeout_ms, start, count, counter, priority;
    uint64_t task_object;
    uint32_t domain, pad;
    uint64_t base, elapsed;
    uint32_t mask;
    int32_t fence;
    struct { uint32_t start, count; } cores[5];
};
static_assert(sizeof(vendor_submit) == 104 && sizeof(vendor_task) == 40);

// Linux include/uapi/drm/rocket_accel.h (MIT, Tomeu Vizoso).
struct rocket_create { uint32_t size, handle; uint64_t dma, offset; };
struct rocket_prep { uint32_t handle, pad; int64_t deadline; };
struct rocket_fini { uint32_t handle, pad; };
struct rocket_task { uint32_t commands, count; };
struct rocket_job {
    uint64_t tasks, inputs, outputs;
    uint32_t count, stride, n_inputs, n_outputs;
};
struct rocket_submit { uint64_t jobs; uint32_t count, stride; uint64_t reserved; };
static_assert(sizeof(rocket_job) == 40 && sizeof(rocket_submit) == 24);

int call(int fd, unsigned long request, void * data) {
    return ioctl(fd, request, data) < 0 ? -errno : 0;
}

int discover(bool rocket) {
    const char * pattern = rocket ? "/dev/accel/accel%d" : "/dev/dri/card%d";
    int error = -ENODEV;
    for (int i = 0; i < 64; ++i) {
        char path[64], name[32] = {};
        snprintf(path, sizeof(path), pattern, i);
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            if (errno != ENOENT && errno != ENODEV) {
                error = -errno;
            }
            continue;
        }
        drm_version version = {};
        version.name = name;
        version.name_len = sizeof(name) - 1;
        if (call(fd, DRM_IOCTL_VERSION, &version) == 0 && !strcasecmp(name, rocket ? "rocket" : "rknpu")) {
            return fd;
        }
        close(fd);
    }
    return error;
}
}

int freerknpu_open(freerknpu_device ** out, const char * driver) {
    if (!out) {
        return -EINVAL;
    }
    *out = nullptr;
    if (!driver) {
        driver = getenv("FREERKNPU_DRIVER");
    }
    const bool automatic = !driver || !strcmp(driver, "auto");
    bool rocket = !automatic && !strcmp(driver, "rocket");
    if (!automatic && !rocket && strcmp(driver, "rknpu")) {
        return -EINVAL;
    }
    FILE * file = fopen("/proc/device-tree/compatible", "rb");
    if (!file) {
        return -ENODEV;
    }
    char compatible[256] = {};
    size_t len = fread(compatible, 1, sizeof(compatible) - 1, file);
    fclose(file);
    bool rk3588 = false;
    for (size_t i = 0; i < len; i += strlen(compatible + i) + 1) {
        rk3588 |= !strcmp(compatible + i, "rockchip,rk3588") || !strcmp(compatible + i, "rockchip,rk3588s");
    }
    if (!rk3588) {
        return -ENODEV;
    }
    int fd = discover(rocket);
    if (fd < 0 && automatic) {
        rocket = true;
        int other = discover(true);
        if (other != -ENODEV || fd == -ENODEV) {
            fd = other;
        }
    }
    if (fd < 0) {
        return fd;
    }
    auto * device = new (std::nothrow) freerknpu_device();
    if (!device) {
        close(fd);
        return -ENOMEM;
    }
    device->fd = fd;
    device->rocket = rocket;
    *out = device;
    return 0;
}

int freerknpu_device::release(buffer & b) {
    if (!b.handle) {
        return 0;
    }
    if (b.ptr) {
        munmap(b.ptr, b.size);
    }
    if (submit_failed) {
        // The kernel may still own a timed-out task. Leave GEM teardown to close().
        return 0;
    }
    drm_gem_close gem = { b.handle, 0 };
    mem_destroy destroy = { b.handle, 0, b.object };
    int rc = rocket ? call(fd, DRM_IOCTL_GEM_CLOSE, &gem) : call(fd, _IOWR('d', 0x44, mem_destroy), &destroy);
    b = {};
    return rc;
}

void freerknpu_close(freerknpu_device * d) {
    if (d) {
        while (d->weights) {
            freerknpu_weight * w = d->weights;
            d->weights = w->next;
            d->release(w->packed);
            delete w;
        }
        d->release(d->task);
        d->release(d->commands);
        d->release(d->c);
        d->release(d->w);
        d->release(d->a);
        close(d->fd);
        delete d;
    }
}

int freerknpu_device::reserve(buffer & b, uint32_t bytes) {
    if (bytes <= b.size) {
        return 0;
    }
    int rc = release(b);
    if (rc) {
        return rc;
    }
    const uint32_t size = (bytes + 4095) & ~4095u;
    uint64_t dma, offset;
    if (rocket) {
        rocket_create req = { size, 0, 0, 0 };
        if ((rc = call(fd, _IOWR('d', 0x40, rocket_create), &req))) {
            return rc;
        }
        b.handle = req.handle;
        dma = req.dma;
        offset = req.offset;
    } else {
        mem_create req = {};
        req.size = size;
        req.flags = 1 | 2 | 1024; // Non-contiguous, cacheable, limit IOVA alignment.
        if (&b == &task) {
            req.flags |= 8; // Kernel mapping for task descriptors.
        }
        if ((rc = call(fd, _IOWR('d', 0x42, mem_create), &req))) {
            return rc;
        }
        b.handle = req.handle;
        b.object = req.object;
        dma = req.dma;
        mem_map map = { b.handle, 0, 0 };
        if ((rc = call(fd, _IOWR('d', 0x43, mem_map), &map))) {
            return rc;
        }
        offset = map.offset;
    }
    if (dma > UINT32_MAX - (size - 1)) {
        return -EOVERFLOW;
    }
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
    if (ptr == MAP_FAILED) {
        return -errno;
    }
    b.ptr = ptr;
    b.size = size;
    b.dma = uint32_t(dma);
    return rocket ? sync(b, false) : 0;
}

int freerknpu_device::sync(const buffer & b, bool to_device) {
    if (!rocket) {
        mem_sync req = { to_device ? 1u : 2u, 0, b.object, 0, b.size };
        return call(fd, _IOWR('d', 0x45, mem_sync), &req);
    }
    if (to_device) {
        rocket_fini req = { b.handle, 0 };
        return call(fd, _IOW('d', 0x43, rocket_fini), &req);
    }
    timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) {
        return -errno;
    }
    rocket_prep req = { b.handle, 0, (now.tv_sec + 6) * 1000000000LL + now.tv_nsec };
    return call(fd, _IOW('d', 0x42, rocket_prep), &req);
}

int freerknpu_device::run(const buffer & wbuf, uint32_t body_words, bool sync_weight) {
    int rc;
    if (sync_weight && (rc = sync(wbuf, true))) {
        return rc;
    }
    for (auto * b : { &a, &commands, &c }) {
        if ((rc = sync(*b, true))) {
            return rc;
        }
    }
    if (rocket) {
        rocket_task desc = { commands.dma, body_words + 4 };
        uint32_t inputs[] = { commands.handle, a.handle, wbuf.handle };
        rocket_job job = { uintptr_t(&desc), uintptr_t(inputs), uintptr_t(&c.handle), 1, sizeof(desc), 3, 1 };
        rocket_submit req = { uintptr_t(&job), 1, sizeof(job), 0 };
        if ((rc = call(fd, _IOW('d', 0x41, rocket_submit), &req))) {
            return rc;
        }
        // Wait on the output fence before reusing any input.
        if ((rc = sync(c, false)) || (rc = sync(commands, false)) || (rc = sync(a, false)) ||
            (rc = sync(wbuf, false))) {
            return rc;
        }
        return 0;
    }
    vendor_task desc = { 0, 0, 0xd, 0x300, 0x1ffff, 0, body_words, 0, commands.dma };
    memcpy(task.ptr, &desc, sizeof(desc));
    if ((rc = sync(task, true))) {
        return rc;
    }
    vendor_submit req = {};
    req.flags = 1 | 4;
    req.timeout_ms = 6000;
    req.count = req.mask = req.cores[0].count = 1;
    req.task_object = task.object;
    req.fence = -1;
    rc = call(fd, _IOWR('d', 0x41, vendor_submit), &req);
    submit_failed = rc != 0;
    return rc ? rc : sync(c, false);
}
