#include "device.h"
#include <ctime>
#include <fcntl.h>
#include <libdrm/drm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
namespace {
struct mem_create { uint32_t handle, flags; uint64_t size, object, dma, sram; int32_t domain; uint32_t mask; };
struct mem_map { uint32_t handle, pad; uint64_t offset; };
struct mem_destroy { uint32_t handle, pad; uint64_t object; };
struct mem_sync { uint32_t flags, pad; uint64_t object, offset, size; };
struct vendor_task { uint32_t flags, index, enable, interrupt, clear, status, count, offset; uint64_t commands; };
struct vendor_submit {
    uint32_t flags = 1 | 4, timeout_ms = 6000, start, count, counter, priority;
    uint64_t task_object; uint32_t domain, pad; uint64_t base, elapsed;
    uint32_t mask = 1; int32_t fence = -1; struct { uint32_t start, count; } cores[5];
};
static_assert(sizeof(vendor_submit) == 104 && sizeof(vendor_task) == 40);
// Linux include/uapi/drm/rocket_accel.h (MIT, Tomeu Vizoso).
struct rocket_create { uint32_t size, handle; uint64_t dma, offset; };
struct rocket_prep { uint32_t handle, pad; int64_t deadline; };
struct rocket_fini { uint32_t handle, pad; };
struct rocket_task { uint32_t commands, count; };
struct rocket_job { uint64_t tasks, inputs, outputs; uint32_t count, stride, n_inputs, n_outputs; };
struct rocket_submit { uint64_t jobs; uint32_t count, stride; uint64_t reserved; };
static_assert(sizeof(rocket_job) == 40 && sizeof(rocket_submit) == 24);
int call(int fd, unsigned long op, void * data) { return ioctl(fd, op, data) < 0 ? -errno : 0; }
int discover(bool rocket) {
    int error = -ENODEV;
    for (int i = 0; i < 64; ++i) {
        char path[64], name[32] = {};
        snprintf(path, sizeof(path), rocket ? "/dev/accel/accel%d" : "/dev/dri/card%d", i);
        int fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0 && (errno == ENOENT || errno == ENODEV)) continue;
        if (fd < 0) { error = -errno; continue; }
        drm_version version = {0, 0, 0, sizeof(name) - 1, name, 0, nullptr, 0, nullptr};
        if (!call(fd, DRM_IOCTL_VERSION, &version) && !strcasecmp(name, rocket ? "rocket" : "rknpu")) return fd;
        close(fd);
    }
    return error;
}
}
int freerknpu_open(freerknpu_device ** out, const char * driver) {
    if (!out) return -EINVAL;
    *out = nullptr;
    if (!driver) driver = getenv("FREERKNPU_DRIVER");
    bool automatic = !driver || !strcmp(driver, "auto"), rocket = driver && !strcmp(driver, "rocket");
    const bool exclusive = driver && !strcmp(driver, "rknpu-exclusive");
    if (!automatic && !rocket && !exclusive && strcmp(driver, "rknpu")) return -EINVAL;
    FILE * file = fopen("/proc/device-tree/compatible", "rb");
    if (!file) return -ENODEV;
    char compatible[256] = {}; bool rk3588 = false;
    size_t len = fread(compatible, 1, sizeof(compatible) - 1, file);
    fclose(file);
    for (char * p = compatible; p < compatible + len; p += strlen(p) + 1)
        rk3588 |= !strcmp(p, "rockchip,rk3588") || !strcmp(p, "rockchip,rk3588s");
    if (!rk3588) return -ENODEV;
    int fd = discover(rocket);
    if (fd < 0 && automatic) {
        rocket = true;
        if (int other = discover(true); other != -ENODEV) fd = other;
    }
    if (fd < 0) return fd;
    if (exclusive && flock(fd, LOCK_EX | LOCK_NB)) { int rc = -errno; close(fd); return rc; }
    *out = new (std::nothrow) freerknpu_device{fd, rocket, !rocket && !exclusive};
    if (!*out) { close(fd); return -ENOMEM; }
    return 0;
}
void freerknpu_close(freerknpu_device * d) {
    if (!d) return;
    while (d->weights) freerknpu_weight_free(d, d->weights);
    for (buffer * b : {&d->task, &d->commands, &d->c, &d->w, &d->a}) d->release(*b);
    close(d->fd); delete d;
}
int freerknpu_device::release(buffer & b) {
    if (!b.handle) return 0;
    if (b.ptr) munmap(b.ptr, b.size);
    if (submit_failed) return 0; // A timed-out task may still own GEM objects until close().
    drm_gem_close gem = {b.handle, 0};
    mem_destroy destroy = {b.handle, 0, b.object};
    int rc = rocket ? call(fd, DRM_IOCTL_GEM_CLOSE, &gem) : call(fd, _IOWR('d', 0x44, mem_destroy), &destroy);
    b = {}; return rc;
}
int freerknpu_device::reserve(buffer & b, uint32_t bytes) {
    if (bytes <= b.size) return 0;
    if (int rc = release(b)) return rc;
    const uint32_t size = (bytes + 4095) & ~4095u;
    rocket_create r = {size, 0, 0, 0};
    mem_create v = {};
    v.size = size; v.flags = 1 | 2 | 1024 | (&b == &task ? 8 : 0); // Kernel mapping for task descriptors.
    int rc = rocket ? call(fd, _IOWR('d', 0x40, rocket_create), &r) : call(fd, _IOWR('d', 0x42, mem_create), &v);
    if (rc) return rc;
    b.handle = rocket ? r.handle : v.handle; b.object = v.object;
    uint64_t dma = rocket ? r.dma : v.dma;
    mem_map map = {b.handle, 0, r.offset};
    if (!rocket && (rc = call(fd, _IOWR('d', 0x43, mem_map), &map))) return rc;
    if (dma > UINT32_MAX - (size - 1)) return -EOVERFLOW;
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map.offset);
    if (ptr == MAP_FAILED) return -errno;
    b = {ptr, b.object, b.handle, uint32_t(dma), size};
    return rocket ? sync(b, false) : 0;
}
int freerknpu_device::sync(const buffer & b, bool to_device) {
    if (rocket) {
        rocket_fini fini = {b.handle, 0};
        if (to_device) return call(fd, _IOW('d', 0x43, rocket_fini), &fini);
        timespec now;
        if (clock_gettime(CLOCK_MONOTONIC, &now)) return -errno;
        rocket_prep req = {b.handle, 0, (now.tv_sec + 6) * 1000000000LL + now.tv_nsec};
        return call(fd, _IOW('d', 0x42, rocket_prep), &req);
    }
#ifdef FREERKNPU_PARALLEL
    if (&b == &a || &b == &c || &b == &commands || &b == &task) {
        if (&b == &c && to_device) { // Only the NPU writes C.
            if (c.active_bytes <= c.clean_bytes) return 0;
            c.clean_bytes = c.active_bytes;
        }
        auto * ptr = static_cast<char *>(b.ptr);
        if (b.active_bytes < 131072) { sync_lines(ptr, b.active_bytes, to_device); return 0; }
        transfer(4, [&](uint32_t i) {
            const uint32_t lines = b.active_bytes/64, begin = lines*i/4, end = lines*(i+1)/4;
            sync_lines(ptr + begin*64, (end-begin)*64, to_device);
        });
        return 0;
    }
#endif
    mem_sync req = {to_device ? 1u : 2u, 0, b.object, 0, b.active_bytes};
    return call(fd, _IOWR('d', 0x45, mem_sync), &req);
}
int freerknpu_device::run(const buffer & wbuf, uint32_t body_words, uint32_t tasks) {
    int rc;
    if ((rc = sync(a, true)) || (rocket && body_words && (rc = sync(commands, true))) || (rc = sync(c, true))) return rc;
    if (!rocket) return (rc = submit(body_words, tasks)) ? rc : sync(c, false);
    rocket_task desc = {commands.dma, body_words + 4};
    uint32_t inputs[] = {commands.handle, a.handle, wbuf.handle};
    rocket_job job = {uintptr_t(&desc), uintptr_t(inputs), uintptr_t(&c.handle), 1, sizeof(desc), 3, 1};
    rocket_submit req = {uintptr_t(&job), 1, sizeof(job), 0};
    if ((rc = call(fd, _IOW('d', 0x41, rocket_submit), &req))) return rc;
    if ((rc = sync(c, false)) || (rc = sync(commands, false)) || (rc = sync(a, false))) return rc;
    return sync(wbuf, false);
}
int freerknpu_device::submit(uint32_t body_words, uint32_t tasks) {
    if (body_words) {
        if (int rc = sync(commands, true)) return rc;
        auto * desc = static_cast<vendor_task *>(task.ptr);
        const uint32_t stride = commands.active_bytes / tasks;
        for (uint32_t i = 0; i < tasks; ++i)
            desc[i] = {0, 0, 0xd, 0x300, 0x1ffff, 0, body_words, 0, commands.dma + i*stride};
        task.active_bytes = tasks * sizeof(*desc);
        if (int rc = sync(task, true)) return rc;
    }
    vendor_submit req = {};
    req.count = req.cores[0].count = tasks; req.task_object = task.object;
    int rc = call(fd, _IOWR('d', 0x41, vendor_submit), &req);
    submit_failed = rc != 0; return rc;
}
