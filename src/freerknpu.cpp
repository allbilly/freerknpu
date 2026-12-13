#include "freerknpu.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <initializer_list>
#include <libdrm/drm.h>
#include <mutex>
#include <new>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

static constexpr uint32_t command_words = 112;
static constexpr uint32_t command_bytes = command_words * sizeof(uint64_t);

using u16x8 = uint16_t __attribute__((vector_size(16)));

struct mem_create {
    uint32_t handle, flags;
    uint64_t size, object, dma, sram;
    int32_t domain;
    uint32_t mask;
};

struct u32_u64 {
    uint32_t a, b;
    uint64_t c;
}; // mem_map, mem_destroy, rocket_prep

struct mem_sync {
    uint32_t flags, pad;
    uint64_t object, offset, size;
};

struct vendor_task {
    uint32_t flags, index, enable, interrupt, clear, status, count, offset;
    uint64_t commands;
};

struct vendor_submit {
    uint32_t flags, to, st, cnt, c, pri;
    uint64_t obj;
    uint32_t dom, pad;
    uint64_t base, el;
    uint32_t mask;
    int32_t f;

    struct {
        uint32_t s, n;
    } cores[5];
};

struct rocket_create {
    uint32_t size, handle;
    uint64_t dma, offset;
};

struct rocket_pair {
    uint32_t a, b;
}; // rocket_fini, rocket_task

struct rocket_job {
    uint64_t tasks, inputs, outputs;
    uint32_t count, stride, n_inputs, n_outputs;
};

struct rocket_submit {
    uint64_t jobs;
    uint32_t count, stride;
    uint64_t reserved;
};

static_assert(sizeof(vendor_submit) == 104 && sizeof(vendor_task) == 40 && sizeof(rocket_job) == 40 &&
              sizeof(rocket_submit) == 24);

struct buffer {
    void *ptr = nullptr;
    uint64_t object = 0;
    uint32_t handle = 0, dma = 0, size = 0, active = 0, clean = 0;
};

static int call(int fd, unsigned long op, void *data) {
    return ioctl(fd, op, data) < 0 ? -errno : 0;
}

static uint32_t umin(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static bool valid(uint32_t x) {
    return x && x <= 4096 && x % 32 == 0;
}

static bool bad_vec(u16x8 v) {
    for (int i = 0; i < 8; ++i)
        if (v[i] >= 0xf800)
            return true;
    return false;
}

static void copy16(void *d, const void *s, u16x8 &pk) {
    u16x8 v;
    memcpy(&v, s, 16);
    memcpy(d, &v, 16);
    pk = (v << 1) > pk ? (v << 1) : pk;
}
#if defined(__aarch64__) && defined(_OPENMP)
#define FAST_OMP(...) _Pragma(#__VA_ARGS__)
static constexpr bool kFast = true;

static void dc1(void *p, bool to) {
    if (to)
        asm volatile("dc cvac,%0" ::"r"(p) : "memory");
    else
        asm volatile("dc civac,%0" ::"r"(p) : "memory");
}

static void dcache(void *p, uint32_t n, bool to) {
    for (uint32_t i = 0; i < n; i += 64)
        dc1((char *)p + i, to);
    asm volatile("dsb sy" ::: "memory");
}
#else
#define FAST_OMP(...)
static constexpr bool kFast = false;

static void dc1(void *, bool) {}

static void dcache(void *, uint32_t, bool) {}
#endif
// Command words encode <type><register><value>. The program covers CNA
// (0x1xxx), CORE (0x3xxx), DPU (0x4xxx) and PC (0x10/0x14) registers.
static void emit_task(uint64_t *dst, uint32_t m, uint32_t n, uint32_t k, uint32_t a, uint32_t wt, uint32_t c,
                      uint32_t next, bool rocket) {
    uint32_t cnt = 0, banks = (m * k + 16383) / 16384, split = ((12 - banks) << 4) | banks, u = 1u << 16,
             h = m * k > 65536 ? 2 : 1, w = m / h;
    uint32_t mode = h > 1 ? 0x20000120 : 0x120, shp = (w << 16) | h, ext = ((h - 1) << 16) | (w - 1);
    auto wr = [&](uint64_t t, uint32_t r, uint32_t v = 0) {
        dst[cnt++] = (t << 48) | (uint64_t(v) << 16) | r;
    };

    const struct {
        uint32_t reg;
        std::initializer_list<uint32_t> data;
        uint32_t z = 0;
    } prog[] = {
        {0x1040, {split}},
        {0x1104, {0}},
        {0x1100, {0}},
        {0x100c, {mode}},
        {0x4004, {0xe}},
        {0x100c, {mode, 32, 9}},
        {0x1020, {shp, ((k - 1) << 16) | k, w, m, k * 2 * n, k * 2, 0x1010000 | n}},
        {0x1040, {split, w * k / 32}},
        {0x104c, {11, u, u, u, u}, 3},
        {0x1070, {a, 0, 0xf000f, h > 1 ? w : m * 4, h > 1 ? w : (-3 * m) & 0xfffffff, shp, k}},
        {0x1100, {}, 2},
        {0x1110, {wt}},
        {0x1140, {}, 18},
        {0x3010, {0x201, ext, n - 1, 0}},
        {0x3030, {0}},
        {0x400c, {0x1e4, 0xa8000002, 0}},
        {0x4020, {c, m << 4}},
        {0x4030, {w - 1, h - 1, 0, (n - 1) * 0x10001}},
        {0x4040, {0x53, 0, 0, 0, 0x36e, 0, n - 1, ext, 0x53}, 3},
        {0x4070, {0x383, 0, 1, 0, 0, 1, 0}},
        {0x4090, {}, 8},
        {0x40c0, {m * 64, 0}},
        {0x4100, {}, 12},
    };

    for (auto [reg, data, z] : prog) {
        uint64_t t = reg < 0x3000 ? 0x201 : reg < 0x4000 ? 0x801 : 0x1001;
        for (auto x : data) {
            wr(t, reg, x);
            reg += 4;
        }
        for (uint32_t i = 0; i < z; ++i)
            wr(t, reg + 4 * i);
    }
    wr(next || rocket ? 0x101 : 1, next || rocket ? 0x10 : 0, next);
    wr(0x101, 0x14, next ? 55 : 0);
    wr(0x41, 0);
    wr(0x81, 8, 0xd);
}

struct freerknpu_weight {
    freerknpu_device *dev;
    buffer packed;
    uint32_t n, k;
    freerknpu_weight *next;
};

struct freerknpu_device {
    int fd;
    bool rocket, lock_call, failed = false, submit_failed = false;
    std::mutex lock{};
    buffer a{}, w{}, c{}, cmd{}, task{};
    uint32_t key[6] = {};
    vendor_submit cached_req{};
    freerknpu_weight *weights = nullptr;

    int release(buffer &b) {
        memset(key, 0, sizeof(key));
        if (!b.handle)
            return 0;
        if (b.ptr) {
            munmap(b.ptr, b.size);
        }
        if (submit_failed)
            return 0;
        drm_gem_close g = {b.handle, 0};
        u32_u64 d = {b.handle, 0, b.object};
        int rc = rocket ? call(fd, DRM_IOCTL_GEM_CLOSE, &g) : call(fd, _IOWR('d', 0x44, u32_u64), &d);
        b = {};
        return rc;
    }

    int reserve(buffer &b, uint32_t bytes) {
        b.active = bytes;
        if (bytes <= b.size)
            return 0;
        if (int rc = release(b))
            return rc;
        uint32_t sz = (bytes + 4095) & ~4095u;
        rocket_create r = {sz, 0, 0, 0};
        mem_create v = {0, 1 | 2 | 1024 | (&b == &task ? 8u : 0u), sz, 0, 0, 0, 0, 0};
        if (int rc = rocket ? call(fd, _IOWR('d', 0x40, rocket_create), &r)
                            : call(fd, _IOWR('d', 0x42, mem_create), &v))
            return rc;
        b.handle = rocket ? r.handle : v.handle;
        b.object = v.object;
        uint64_t dma = rocket ? r.dma : v.dma;
        u32_u64 m = {b.handle, 0, r.offset};
        if (int rc = rocket ? 0 : call(fd, _IOWR('d', 0x43, u32_u64), &m))
            return rc;
        if (dma > UINT32_MAX - (sz - 1))
            return -EOVERFLOW;
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, m.c);
        if (p == MAP_FAILED)
            return -errno;
        b = {p, b.object, b.handle, uint32_t(dma), sz, bytes, 0};
        return rocket ? sync(b, false) : 0;
    }

    int sync(buffer &b, bool to) {
        if (rocket) {
            timespec ts{};
            if (!to && clock_gettime(CLOCK_MONOTONIC, &ts))
                return -errno;
            rocket_pair f = {b.handle, 0};
            u32_u64 p = {b.handle, 0, uint64_t((ts.tv_sec + 6) * 1000000000LL + ts.tv_nsec)};
            return to ? call(fd, _IOW('d', 0x43, rocket_pair), &f) : call(fd, _IOW('d', 0x42, u32_u64), &p);
        }
        if constexpr (kFast) {
            if (&b == &c && to) {
                if (b.active <= b.clean)
                    return 0;
                b.clean = b.active;
            }
            if (b.active < 131072) {
                dcache(b.ptr, b.active, to);
                return 0;
            }
            FAST_OMP(omp parallel for num_threads(4))
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t l = (b.active + 63) / 64, lo = l * i / 4;
                dcache((char *)b.ptr + lo * 64, (l * (i + 1) / 4 - lo) * 64, to);
            }
            return 0;
        }
        mem_sync s = {to ? 1u : 2u, 0, b.object, 0, b.active};
        return call(fd, _IOWR('d', 0x45, mem_sync), &s);
    }

    int pack_w(buffer &b, uint32_t n, uint32_t k, const uint16_t *src) {
        if (int rc = reserve(b, n * k * 2))
            return rc;
        auto *dst = static_cast<uint16_t *>(b.ptr);
        int bad = 0;
        FAST_OMP(omp parallel for num_threads(4) reduction(|:bad) if(!rocket && n * k >= 65536))
        for (uint32_t j = 0; j < n; j += 16) {
            u16x8 pk[4] = {};
            auto *out = dst + j * k;
            for (uint32_t p = 0; p < k; p += 32)
                for (uint32_t l = 0; l < 16; ++l, out += 32) {
                    const auto *blk = src + (j + l) * k + p;
                    if (p + 64 < k)
                        __builtin_prefetch(blk + 64);
                    for (int i = 0; i < 4; ++i)
                        copy16(out + i * 8, blk + i * 8, pk[i]);
                    if (!rocket && kFast)
                        dc1(out, true);
                }
            for (auto v : pk)
                bad |= bad_vec(v);
        }
        if (bad)
            return -ERANGE;
        if (rocket)
            return 0;
        if (!kFast)
            return sync(b, true);
        dcache(nullptr, 0, true);
        return 0;
    }

    int run(uint32_t m, uint32_t n, uint32_t k, const uint16_t *src, buffer &wt, float *dst) {
        uint32_t tile = (!rocket && m >= 128 && m % 16 == 0 && k >= 576 && k <= 2048)
                            ? umin(m, (131072u / k) & ~15u)
                            : umin(m, umin(112u, 65536u / k));
        uint32_t tiles = (m + tile - 1) / tile, cores = (rocket || n < 64) ? 1 : (n < 96 ? 2 : 3),
                 total = cores * tiles, strips = n / 16;
        if (int rc = reserve(a, m * k * 2))
            return rc;
        if (int rc = reserve(c, m * n * 4))
            return rc;
        if (int rc = reserve(cmd, total * command_bytes))
            return rc;
        if (!rocket) {
            if (int rc = reserve(task, total * sizeof(vendor_task)))
                return rc;
        }

        auto *in = static_cast<uint16_t *>(a.ptr);
        auto *out = static_cast<float *>(c.ptr);
        int bad = 0;
        FAST_OMP(omp parallel for num_threads(4) reduction(|:bad) if(m > 1 && m * k >= 32768))
        for (uint32_t p = 0; p < k / 8; ++p) {
            u16x8 pk = {};
            for (uint32_t r = 0; r < m; r += tile)
                for (uint32_t i = 0, h = umin(tile, m - r); i < h; ++i)
                    copy16(in + r * k + 8 * (p * h + i), src + (r + i) * k + p * 8, pk);
            bad |= bad_vec(pk);
        }
        if (bad)
            return -ERANGE;
        if (int rc = sync(a, true))
            return rc;
        if (int rc = sync(c, true))
            return rc;

        uint32_t cur[6] = {m, n, k, a.dma, wt.dma, c.dma};
        if (rocket || memcmp(cur, key, sizeof(cur))) {
            auto *words = static_cast<uint64_t *>(cmd.ptr);
            auto *descs = static_cast<vendor_task *>(task.ptr);
            for (uint32_t ci = 0, nb = n / 32; ci < cores; ++ci)
                for (uint32_t t = 0, n0 = nb * ci / cores * 32, nw = nb * (ci + 1) / cores * 32 - n0;
                     t < tiles; ++t) {
                    uint32_t r = t * tile, h = umin(tile, m - r), idx = ci * tiles + t;
                    uint32_t address = cmd.dma + idx * command_bytes;
                    uint32_t next = !rocket && t + 1 < tiles ? (address + command_bytes) & ~15u : 0;
                    emit_task(words + idx * command_words, h, nw, k, a.dma + r * k * 2, wt.dma + n0 * k * 2,
                              c.dma + r * n * 4 + n0 * h * 4, next, rocket);
                    if (!rocket)
                        descs[idx] = {0, 0, 0xd, 0x300, 0x1ffff, 0, 108, 0, address};
                }
            if (int rc = sync(cmd, true))
                return rc;
            if (!rocket) {
                if (int rc = sync(task, true))
                    return rc;
                cached_req = {5, 6000, 0, total, 0, 0, task.object, 0, 0, 0, 0, (1u << cores) - 1u, -1, {}};
                for (uint32_t ci = 0; ci < cores; ++ci)
                    cached_req.cores[(cores == 3 ? 2 : 0) + ci] = {ci * tiles, tiles};
                memcpy(key, cur, sizeof(cur));
            }
        }
        if (rocket) {
            rocket_pair rt[32];
            for (uint32_t t = 0; t < tiles; ++t) {
                rt[t] = {cmd.dma + t * command_bytes, command_words};
            }
            uint32_t ins[] = {cmd.handle, a.handle, wt.handle};
            rocket_job job = {
                uintptr_t(rt), uintptr_t(ins), uintptr_t(&c.handle), tiles, sizeof(rt[0]), 3, 1};
            rocket_submit req = {uintptr_t(&job), 1, sizeof(job), 0};
            if (int rc = sync(wt, true))
                return rc;
            if (int rc = call(fd, _IOW('d', 0x41, rocket_submit), &req))
                return rc;
            for (buffer *b : {&c, &cmd, &a, &wt}) {
                if (int rc = sync(*b, false))
                    return rc;
            }
        } else {
            vendor_submit req = cached_req;
            if (int rc = call(fd, _IOWR('d', 0x41, vendor_submit), &req)) {
                submit_failed = true;
                return rc;
            }
            if (!kFast || m == 1)
                if (int rc = sync(c, false))
                    return rc;
        }
        if (m == 1)
            memcpy(dst, out, n * 4);
        else {
            FAST_OMP(omp parallel for num_threads(4) if(m * n >= 16384))
            for (uint32_t idx = 0; idx < tiles * strips; ++idx) {
                uint32_t r = (idx / strips) * tile, h = umin(tile, m - r), j = (idx % strips) * 16;
                auto *s = out + r * n;
                if constexpr (kFast)
                    if (!rocket)
                        dcache(s + j * h, 64 * h, false);
                for (uint32_t i = 0; i < h; ++i)
                    for (uint32_t p = j; p < j + 16; p += 4)
                        memcpy(dst + (r + i) * n + p, s + p * h + i * 4, 16);
            }
        }
        if (getenv("FREERKNPU_TRACE"))
            fprintf(stderr, "FreeRKNPU %s completed M=%u N=%u K=%u tasks=%u\n", rocket ? "rocket" : "rknpu",
                    m, n, k, total);
        return 0;
    }
};

static int multiply(freerknpu_device *d, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                    const uint16_t *w, buffer *packed, float *c) {
    if (!d || !a || !c || !m || m > 512)
        return -EINVAL;
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed)
        return -EIO;
    if (int rc = w ? d->pack_w(d->w, n, k, w) : 0) {
        d->failed |= rc != -ERANGE;
        return rc;
    }
    if (d->lock_call && flock(d->fd, LOCK_EX))
        return -errno;
    int rc = d->run(m, n, k, a, packed ? *packed : d->w, c);
    if (d->lock_call && flock(d->fd, LOCK_UN) && !rc)
        rc = -errno;
    d->failed |= rc != 0 && rc != -ERANGE;
    return rc;
}

int freerknpu_open(freerknpu_device **out, const char *drv) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    if (!drv)
        drv = getenv("FREERKNPU_DRIVER");
    bool au = !drv || !strcmp(drv, "auto"), rk = drv && !strcmp(drv, "rocket"),
         ex = drv && !strcmp(drv, "rknpu-exclusive"), ok = false;
    if (!au && !rk && !ex && strcmp(drv, "rknpu"))
        return -EINVAL;
    FILE *f = fopen("/proc/device-tree/compatible", "rb");
    char buf[256] = {};
    size_t len = f ? fread(buf, 1, sizeof(buf) - 1, f) : 0;
    if (f)
        fclose(f);
    for (char *p = buf; p < buf + len; p += strlen(p) + 1)
        ok |= !strcmp(p, "rockchip,rk3588") || !strcmp(p, "rockchip,rk3588s");
    int fd = -ENODEV;
    if (!ok)
        return -ENODEV;
    for (int pass = 0; pass <= au && fd < 0; ++pass)
        for (int i = 0; i < 64 && fd < 0; ++i) {
            bool r = rk || pass;
            char p[64], nm[32] = {};
            snprintf(p, sizeof(p), r ? "/dev/accel/accel%d" : "/dev/dri/card%d", i);
            int t = open(p, O_RDWR | O_CLOEXEC);
            if (t < 0) {
                if (errno != ENOENT && errno != ENODEV)
                    fd = -errno;
                continue;
            }
            drm_version v = {0, 0, 0, sizeof(nm) - 1, nm, 0, nullptr, 0, nullptr};
            if (!call(t, DRM_IOCTL_VERSION, &v) && !strcasecmp(nm, r ? "rocket" : "rknpu")) {
                fd = t;
                rk = r;
            } else
                close(t);
        }
    if (fd < 0)
        return fd;
    if (ex && flock(fd, LOCK_EX | LOCK_NB)) {
        int rc = -errno;
        close(fd);
        return rc;
    }
    *out = new (std::nothrow) freerknpu_device{fd, rk, !rk && !ex};
    if (!*out) {
        close(fd);
        return -ENOMEM;
    }
    return 0;
}

void freerknpu_close(freerknpu_device *d) {
    if (!d)
        return;
    while (d->weights)
        freerknpu_weight_free(d, d->weights);
    for (buffer *b : {&d->task, &d->cmd, &d->c, &d->w, &d->a}) {
        d->release(*b);
    }
    close(d->fd);
    delete d;
}

int freerknpu_matmul(freerknpu_device *d, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                     const uint16_t *w, float *c) {
    return !w || !valid(n) || !valid(k) ? -EINVAL : multiply(d, m, n, k, a, w, nullptr, c);
}

int freerknpu_matmul_prepared(freerknpu_device *d, uint32_t m, const uint16_t *a, const freerknpu_weight *w,
                              float *c) {
    return !w || w->dev != d
               ? -EINVAL
               : multiply(d, m, w->n, w->k, a, nullptr, &const_cast<freerknpu_weight *>(w)->packed, c);
}

int freerknpu_weight_prepare(freerknpu_device *d, uint32_t n, uint32_t k, const uint16_t *w,
                             freerknpu_weight **out) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    if (!d || !w || !valid(n) || !valid(k))
        return -EINVAL;
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed)
        return -EIO;
    auto *wt = new (std::nothrow) freerknpu_weight{d, {}, n, k, d->weights};
    if (!wt)
        return -ENOMEM;
    if (int rc = d->pack_w(wt->packed, n, k, w)) {
        d->failed |= rc != -ERANGE;
        d->release(wt->packed);
        delete wt;
        return rc;
    }
    *out = d->weights = wt;
    return 0;
}

void freerknpu_weight_free(freerknpu_device *d, freerknpu_weight *w) {
    if (!d || !w) {
        return;
    }
    std::lock_guard<std::mutex> guard(d->lock);
    for (auto **p = &d->weights; *p; p = &(*p)->next)
        if (*p == w) {
            *p = w->next;
            d->release(w->packed);
            delete w;
            return;
        }
}
