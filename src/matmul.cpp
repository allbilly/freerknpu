#include "device.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/file.h>

// RK3588 streaming FP16 sequence from tinygrad-npu's _matmul_body.
// Write inactive fields too: the previous job may have used different modes.
static uint32_t emit(freerknpu_device & d, uint32_t m, uint32_t n, uint32_t k, uint32_t w_dma) {
    auto * words = static_cast<uint64_t *>(d.commands.ptr);
    uint32_t count = 0;
    auto write = [&](uint64_t target, uint32_t reg, uint32_t value = 0) {
        words[count++] = (target << 48) | (uint64_t(value) << 16) | reg;
    };
    constexpr uint32_t cna = 0x201, core = 0x801, dpu = 0x1001;
    uint32_t banks = (m*k*2 + 32767)/32768;
    write(cna, 0x1040, ((12 - banks) << 4) | banks);
    write(cna, 0x1104);
    write(cna, 0x1100);
    write(cna, 0x100c, 0x120);
    write(dpu, 0x4004, 0xe);

    write(cna, 0x100c, 0x120);
    write(cna, 0x1010, 2 << 4);
    write(cna, 0x1014, 9);
    write(cna, 0x1020, (m << 16) | 1);
    write(cna, 0x1024, ((k - 1) << 16) | k);
    write(cna, 0x1028, m);
    write(cna, 0x102c, m);
    write(cna, 0x1030, k*2*n);
    write(cna, 0x1034, k*2);
    write(cna, 0x1038, 0x1010000 | n);
    write(cna, 0x1040, ((12 - banks) << 4) | banks);
    write(cna, 0x1044, m*k/32);
    write(cna, 0x104c, 11);
    for (uint32_t r = 0x1050; r <= 0x105c; r += 4) {
        write(cna, r, 1 << 16);
    }
    write(cna, 0x1060);
    write(cna, 0x1064);
    write(cna, 0x1068);
    write(cna, 0x1070, d.a.dma);
    write(cna, 0x1074);
    write(cna, 0x1078, 0xf000f);
    write(cna, 0x107c, m*4);
    write(cna, 0x1080, (-3*m) & 0xfffffff);
    write(cna, 0x1084, (m << 16) | 1);
    write(cna, 0x1088, k);
    write(cna, 0x1100);
    write(cna, 0x1104);
    write(cna, 0x1110, w_dma);
    for (uint32_t r = 0x1140; r <= 0x1184; r += 4) {
        write(cna, r);
    }
    write(core, 0x3010, 0x201);
    write(core, 0x3014, m - 1);
    write(core, 0x3018, n - 1);
    write(core, 0x301c);
    write(core, 0x3030);

    write(dpu, 0x400c, (15 << 5) | (2 << 1));
    write(dpu, 0x4010, 0xa8000002);
    write(dpu, 0x4014);
    write(dpu, 0x4020, d.c.dma);
    write(dpu, 0x4024, m << 4);
    write(dpu, 0x4030, m - 1);
    write(dpu, 0x4034);
    write(dpu, 0x4038);
    write(dpu, 0x403c, ((n - 1) << 16) | (n - 1));
    write(dpu, 0x4040, 0x53);
    write(dpu, 0x4044);
    write(dpu, 0x4048);
    write(dpu, 0x404c);
    write(dpu, 0x4050, 0x36e);
    write(dpu, 0x4054);
    write(dpu, 0x4058, n - 1);
    write(dpu, 0x405c, m - 1);
    write(dpu, 0x4060, 0x53);
    write(dpu, 0x4064);
    write(dpu, 0x4068);
    write(dpu, 0x406c);
    write(dpu, 0x4070, 0x383);
    write(dpu, 0x4074);
    write(dpu, 0x4078, 1);
    write(dpu, 0x407c);
    write(dpu, 0x4080);
    write(dpu, 0x4084, 1);
    write(dpu, 0x4088);
    for (uint32_t r = 0x4090; r <= 0x40ac; r += 4) {
        write(dpu, r);
    }
    write(dpu, 0x40c0, m*64);
    write(dpu, 0x40c4);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) {
        write(dpu, r);
    }
    const uint32_t body = count;
    if (d.rocket) {
        write(0x101, 0x10);
    } else {
        write(1, 0);
    }
    write(0x101, 0x14);
    write(0x41, 0);
    write(0x81, 8, 0xd);
    return body;
}

static int pack_weight(freerknpu_device & d, buffer & b, uint32_t n, uint32_t k, const uint16_t * w) {
    int rc = d.reserve(b, n*k*2);
    if (rc) {
        return rc;
    }
    auto * weights = static_cast<uint16_t *>(b.ptr);
    for (uint32_t j = 0; j < n; j += 16) {
        for (uint32_t p = 0; p < k; p += 32) {
            for (uint32_t lane = 0; lane < 16; ++lane) {
                memcpy(weights, w + (j + lane)*k + p, 64);
                weights += 32;
            }
        }
    }
    return 0;
}

// 112 rows at K=576 is the four-bank limit. The tinygrad recipe only qualified 64,
// so this was checked against the exact CPU reference on this board.
static uint32_t tile_cap() {
    const char * e = getenv("FREERKNPU_TILE");
    uint32_t cap = e ? (uint32_t) atoi(e) : 112u;
    return cap ? cap : 112u;
}

static int run_tiles(freerknpu_device & d, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t * a, float * c, const buffer & wbuf, bool sync_weight) {
    const uint32_t tile = std::min({ m, tile_cap(), 65536u/k });
    int rc;
    if ((rc = d.reserve(d.a, tile*k*2)) || (rc = d.reserve(d.c, tile*n*4)) ||
        (rc = d.reserve(d.commands, 4096)) || (!d.rocket && (rc = d.reserve(d.task, 4096)))) {
        return rc;
    }
    for (uint32_t base = 0; base < m; base += tile) {
        uint32_t rows = std::min(tile, m - base);
        auto * input = static_cast<uint16_t *>(d.a.ptr);
        for (uint32_t p = 0; p < k; p += 8) {
            for (uint32_t i = 0; i < rows; ++i) {
                memcpy(input, a + (base + i)*k + p, 16);
                input += 8;
            }
        }
        rc = d.run(wbuf, emit(d, rows, n, k, wbuf.dma), sync_weight);
        if (rc) {
            return rc;
        }
        auto * output = static_cast<const float *>(d.c.ptr);
        for (uint32_t j = 0; j < n; j += 4) {
            for (uint32_t i = 0; i < rows; ++i) {
                memcpy(c + (base + i)*n + j, output, 16);
                output += 4;
            }
        }
    }
    if (getenv("FREERKNPU_TRACE")) {
        fprintf(stderr, "FreeRKNPU %s completed M=%u N=%u K=%u submissions=%u\n",
                d.rocket ? "rocket" : "rknpu", m, n, k, (m + tile - 1)/tile);
    }
    return 0;
}

static int compute(freerknpu_device & d, uint32_t m, uint32_t n, uint32_t k,
                   const uint16_t * a, const uint16_t * w, float * c) {
    int rc = pack_weight(d, d.w, n, k, w);
    if (rc) {
        return rc;
    }
    return run_tiles(d, m, n, k, a, c, d.w, true);
}

int freerknpu_matmul(freerknpu_device * d, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t * a, const uint16_t * w, float * c) {
    if (!d || !a || !w || !c || !m || m > 512 || !n || n > 4096 || n%32 || !k || k > 4096 || k%32) {
        return -EINVAL;
    }
    auto invalid = [](uint16_t x) { return (x & 0x7c00) == 0x7c00; };
    if (std::any_of(a, a + m*k, invalid) || std::any_of(w, w + n*k, invalid)) {
        return -ERANGE;
    }
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) {
        return -EIO;
    }
    // Serialize vendor jobs in domain zero without reserving the card for a context's lifetime.
    if (!d->rocket && flock(d->fd, LOCK_EX)) {
        return -errno;
    }
    int rc = compute(*d, m, n, k, a, w, c);
    if (!d->rocket && flock(d->fd, LOCK_UN) && !rc) {
        rc = -errno;
    }
    d->failed = rc != 0;
    return rc;
}

int freerknpu_weight_prepare(freerknpu_device * d, uint32_t n, uint32_t k,
                             const uint16_t * w, freerknpu_weight ** out) {
    if (!d || !w || !out) {
        return -EINVAL;
    }
    *out = nullptr;
    if (!n || n > 4096 || n % 32 || !k || k > 4096 || k % 32) {
        return -EINVAL;
    }
    auto invalid = [](uint16_t x) { return (x & 0x7c00) == 0x7c00; };
    if (std::any_of(w, w + (size_t) n*k, invalid)) {
        return -ERANGE;
    }

    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) {
        return -EIO;
    }
    auto * weight = new (std::nothrow) freerknpu_weight();
    if (!weight) {
        return -ENOMEM;
    }
    weight->dev = d;
    weight->n = n;
    weight->k = k;

    int rc = pack_weight(*d, weight->packed, n, k, w);
    if (!rc) {
        rc = d->sync(weight->packed, true);
        if (rc) {
            d->failed = true;
        }
    }
    if (rc) {
        d->release(weight->packed);
        delete weight;
        return rc;
    }
    weight->next = d->weights;
    d->weights = weight;
    *out = weight;
    return 0;
}

void freerknpu_weight_free(freerknpu_device * d, freerknpu_weight * weight) {
    if (!d || !weight) {
        return;
    }
    std::lock_guard<std::mutex> guard(d->lock);
    freerknpu_weight ** p = &d->weights;
    while (*p && *p != weight) {
        p = &(*p)->next;
    }
    if (*p == weight) {
        *p = weight->next;
    }
    d->release(weight->packed);
    delete weight;
}

int freerknpu_matmul_prepared(freerknpu_device * d, uint32_t m, const uint16_t * a,
                              const freerknpu_weight * weight, float * c) {
    if (!d || !weight || weight->dev != d || !a || !c || !m || m > 512) {
        return -EINVAL;
    }
    const uint32_t n = weight->n;
    const uint32_t k = weight->k;
    auto invalid = [](uint16_t x) { return (x & 0x7c00) == 0x7c00; };
    if (std::any_of(a, a + (size_t) m*k, invalid)) {
        return -ERANGE;
    }

    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) {
        return -EIO;
    }
    if (!d->rocket && flock(d->fd, LOCK_EX)) {
        return -errno;
    }
    int rc = run_tiles(*d, m, n, k, a, c, weight->packed, false);
    if (!d->rocket && flock(d->fd, LOCK_UN) && !rc) {
        rc = -errno;
    }
    d->failed = rc != 0;
    return rc;
}
