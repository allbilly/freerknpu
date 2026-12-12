#include "device.h"
#include <algorithm>
// RK3588 FP16 sequence from tinygrad-npu's _matmul_body. Each span writes consecutive registers.
static uint32_t emit(freerknpu_device &d, uint32_t m, uint32_t n, uint32_t k, uint32_t weights,
                     bool linear, uint32_t row, bool more) {
    auto *words = static_cast<uint64_t *>(d.commands.ptr) + d.commands.active_bytes/8;
    uint32_t count = 0;
    auto span = [&](uint64_t target, uint32_t reg, std::initializer_list<uint32_t> values) {
        uint32_t i = 0;
        for (auto value : values) words[count++] = (target << 48) | (uint64_t(value) << 16) | (reg + 4*i++);
    };
    constexpr uint32_t cna = 0x201, core = 0x801, dpu = 0x1001, unit = 1 << 16;
    const uint32_t banks = (m*k + 16383)/16384, split = ((12 - banks) << 4) | banks;
    const bool planar = !linear && m*k > 65536;
    const uint32_t h = linear ? m : planar ? 2 : 1, w = m/h, mode = linear || planar ? 0x20000120 : 0x120;
    const uint32_t shape = (w << 16) | h, extent = ((h - 1) << 16) | (w - 1);
    const uint32_t grains = linear ? std::min(m + 1, banks*16384/k) : 2;
    for (auto reg : {0x1040, 0x1104, 0x1100}) span(cna, reg, {reg == 0x1040 ? split : 0});
    span(cna, 0x100c, {mode});
    span(dpu, 0x4004, {0xe});
    span(cna, 0x100c, {mode, grains << 4, 9});
    span(cna, 0x1020, {shape, ((k - 1) << 16) | k, w, m, k*2*n, k*2, 0x1010000 | n});
    span(cna, 0x1040, {split, w*k/32});
    span(cna, 0x104c, {11, unit, unit, unit, unit, 0, 0, 0});
    span(cna, 0x1070, {d.a.dma + row*k*2, 0, 0xf000f, linear ? k/8 : planar ? w : m*4,
                       linear ? 0 : planar ? w : (-3*m) & 0xfffffff, shape, k});
    span(cna, 0x1100, {0, 0});
    span(cna, 0x1110, {weights});
    for (uint32_t r = 0x1140; r <= 0x1184; r += 4) span(cna, r, {0});
    span(core, 0x3010, {0x201, extent, n - 1, 0});
    span(core, 0x3030, {0});
    span(dpu, 0x400c, {0x1e4, 0xa8000002, 0});
    span(dpu, 0x4020, {d.c.dma + row*n*4, linear ? 16 : m << 4});
    span(dpu, 0x4030, {w - 1, h - 1, linear ? (n/4 - 1)*0x10001 : 0, (n - 1)*0x10001});
    span(dpu, 0x4040, {0x53, 0, 0, 0, 0x36e, 0, n - 1, extent, 0x53, 0, 0, 0});
    span(dpu, 0x4070, {0x383, 0, 1, 0, 0, 1, 0});
    for (uint32_t r = 0x4090; r <= 0x40ac; r += 4) span(dpu, r, {0});
    span(dpu, 0x40c0, {linear ? 64 : m*64, 0});
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) span(dpu, r, {0});
    const uint32_t body = count, stride = (body + 5) & ~1u;
    d.commands.active_bytes += stride*8;
    span(more || d.rocket ? 0x101 : 1, more || d.rocket ? 0x10 : 0, {more ? d.commands.dma + d.commands.active_bytes : 0});
    span(0x101, 0x14, {more ? (body + 1)/2 + 1 : 0});
    span(0x41, 0, {0});
    span(0x81, 8, {0xd});
    if (count < stride) words[count] = 0;
    return body;
}
static int run_tiles(freerknpu_device &d, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t *a, float *c, const buffer &weight) {
    const char *limit = m > 1 ? getenv("FREERKNPU_TILE") : nullptr;
    const bool large = !limit && !d.rocket && m >= 128 && m%16 == 0 && (k == 1024 || k == 1536);
    bool overlap = false;
#ifdef FREERKNPU_PARALLEL
    overlap = !limit && !d.rocket && m >= 256 && n >= 192 && (k == 576 || (large && k == 1536));
#endif
    const bool linear = large && !overlap;
    const uint32_t cap = limit ? atoi(limit) : 0;
    const uint32_t tile = large ? (k == 1024 ? 64 : 80) : std::min({m, cap ? cap : 112u, 65536/k});
    const uint32_t batch = large || overlap ? m : tile, tasks = linear ? (m + tile - 1)/tile : 1;
    int rc;
    if ((rc = d.reserve(d.a, batch*k*2)) || (rc = d.reserve(d.c, batch*n*4)) ||
        (rc = d.reserve(d.commands, tasks*1024)) || (!d.rocket && (rc = d.reserve(d.task, 4096)))) return rc;
    auto *input = static_cast<uint16_t *>(d.a.ptr);
    auto *output = static_cast<float *>(d.c.ptr);
    for (uint32_t base = 0; base < m; base += batch) {
        const uint32_t rows = std::min(batch, m - base);
        d.a.active_bytes = rows*k*2;
        d.c.active_bytes = rows*n*4;
        auto block = [&](uint32_t p) {
            for (uint32_t r = 0; r < rows; r += tile)
                for (uint32_t i = 0, h = std::min(tile, rows-r); i < h; ++i)
                    memcpy(input + r*k + 8*(p*h+i), a + (base+r+i)*k + p*8, 16);
        };
        if (rows == 1) memcpy(input, a + base*k, k*2);
        else if (linear) transfer(rows, [&](uint32_t i) { memcpy(input + i*k, a + i*k, k*2); });
        else if (overlap) transfer(k/8, block);
        else for (uint32_t p = 0; p < k/8; ++p) block(p);
        const std::array<uint32_t, 6> key{rows, n, k, d.a.dma, weight.dma, d.c.dma};
        auto encode = [&](uint32_t start) {
            if (!d.rocket && rows == 1 && key == d.vendor_key) return 0u;
            d.vendor_key = key;
            d.commands.active_bytes = 0;
            uint32_t body = 0;
            for (uint32_t t = 0, r = start; t < tasks; ++t, r += tile)
                body = emit(d, std::min(tile, rows - r), n, k, weight.dma, linear, r, t+1 < tasks);
            return body;
        };
        auto unpack = [&](uint32_t r, uint32_t j) {
            const uint32_t height = std::min(tile, rows - r);
            auto *src = output + r*n + j*height;
#ifdef FREERKNPU_PARALLEL
            if (overlap) sync_lines(reinterpret_cast<char *>(src), height*64, false);
#endif
            for (uint32_t i = 0; i < height; ++i)
                for (uint32_t p = 0; p < 16; p += 4)
                    memcpy(c + (base+r+i)*n + j+p, src + p*height + i*4, 16);
        };
#ifdef FREERKNPU_PARALLEL
        if (overlap) {
            if ((rc = d.sync(d.a, true)) || (rc = d.sync(d.c, true))) return rc;
            // Master submits the next tile while workers drain the previous one.
            #pragma omp parallel num_threads(4)
            {
                for (uint32_t r = 0; r < rows + tile; r += tile) {
                    #pragma omp master
                    if (r < rows) rc = d.submit(encode(r), 1);
                    #pragma omp for schedule(dynamic, 4)
                    for (uint32_t j = 0; j < (r ? n : 0); j += 16) unpack(r - tile, j);
                    if (rc) break;
                    #pragma omp barrier
                }
            }
            if (rc) return rc;
            continue;
        }
#endif
        if (d.rocket && (rc = d.sync(weight, true))) return rc;
        if ((rc = d.run(weight, encode(0), tasks))) return rc;
        if (rows == 1) memcpy(c + base*n, output, n*4);
        else if (linear) transfer(rows, [&](uint32_t i) { memcpy(c + i*n, output + i*n, n*4); });
        else for (uint32_t j = 0; j < n; j += 16) unpack(0, j);
    }
    if (getenv("FREERKNPU_TRACE"))
        fprintf(stderr, "FreeRKNPU %s completed M=%u N=%u K=%u submissions=%u\n",
                d.rocket ? "rocket" : "rknpu", m, n, k, linear ? 1 : (m + tile - 1)/tile);
    return 0;
}
static bool finite_halves(const uint16_t *data, uint32_t count) {
    uint16_t largest = 0;
    for (uint32_t i = 0; i < count; ++i) largest = std::max(largest, uint16_t(data[i] & 0x7fff));
    return largest < 0x7c00;
}
static bool valid(uint32_t x) { return x && x <= 4096 && x%32 == 0; }
static int pack(freerknpu_device &d, buffer &b, uint32_t n, uint32_t k, const uint16_t *w) {
    if (int rc = d.reserve(b, n*k*2)) return rc;
    b.active_bytes = n*k*2;
    auto *dst = static_cast<uint16_t *>(b.ptr);
    for (uint32_t j = 0; j < n; j += 16)
        for (uint32_t p = 0; p < k; p += 32)
            for (uint32_t lane = 0; lane < 16; ++lane, dst += 32)
                memcpy(dst, w + (j+lane)*k + p, 64);
    int rc = d.rocket ? 0 : d.sync(b, true);
    d.failed = rc != 0;
    return rc;
}
static int multiply(freerknpu_device *d, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                    const uint16_t *w, const buffer &packed, float *c) {
    if (!finite_halves(a, m*k) || (w && !finite_halves(w, n*k))) return -ERANGE;
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) return -EIO;
    if (d->lock_per_call && flock(d->fd, LOCK_EX)) return -errno;
    int rc = w ? pack(*d, d->w, n, k, w) : 0;
    if (!rc) rc = run_tiles(*d, m, n, k, a, c, packed);
    if (d->lock_per_call && flock(d->fd, LOCK_UN) && !rc) rc = -errno;
    d->failed = rc != 0;
    return rc;
}
int freerknpu_matmul(freerknpu_device *d, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t *a, const uint16_t *w, float *c) {
    if (!d || !w || !a || !c || !m || m > 512 || !valid(n) || !valid(k)) return -EINVAL;
    return multiply(d, m, n, k, a, w, d->w, c);
}
int freerknpu_matmul_prepared(freerknpu_device *d, uint32_t m, const uint16_t *a, const freerknpu_weight *w, float *c) {
    if (!d || !w || w->dev != d || !a || !c || !m || m > 512) return -EINVAL;
    return multiply(d, m, w->n, w->k, a, nullptr, w->packed, c);
}
int freerknpu_weight_prepare(freerknpu_device *d, uint32_t n, uint32_t k, const uint16_t *w, freerknpu_weight **out) {
    if (!d || !w || !out) return -EINVAL;
    *out = nullptr;
    if (!valid(n) || !valid(k)) return -EINVAL;
    if (!finite_halves(w, n*k)) return -ERANGE;
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) return -EIO;
    auto *weight = new (std::nothrow) freerknpu_weight{d, {}, n, k, d->weights};
    if (!weight) return -ENOMEM;
    if (int rc = pack(*d, weight->packed, n, k, w)) {
        d->release(weight->packed);
        delete weight;
        return rc;
    }
    *out = d->weights = weight;
    return 0;
}
void freerknpu_weight_free(freerknpu_device *d, freerknpu_weight *weight) {
    if (!d || !weight) return;
    std::lock_guard<std::mutex> guard(d->lock);
    auto **p = &d->weights;
    while (*p && *p != weight) p = &(*p)->next;
    if (!*p) return;
    *p = weight->next;
    d->release(weight->packed);
    delete weight;
}
