#include "device.h"
#include <algorithm>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
// RK3588 FP16 sequence from tinygrad-npu's _matmul_body. Each span writes consecutive registers.
static uint32_t emit(freerknpu_device &d, uint32_t m, uint32_t n, uint32_t k, uint32_t weights, uint32_t row) {
    auto *words = static_cast<uint64_t *>(d.commands.ptr);
    uint32_t count = 0;
    constexpr uint32_t unit = 1 << 16;
    const uint32_t banks = (m*k + 16383)/16384, split = ((12 - banks) << 4) | banks;
    const bool planar = m*k > 65536;
    const uint32_t h = planar ? 2 : 1, w = m/h, mode = planar ? 0x20000120 : 0x120;
    const uint32_t shape = (w << 16) | h, extent = ((h - 1) << 16) | (w - 1);
    auto write = [&](uint64_t target, uint32_t reg, uint32_t value = 0) {
        words[count++] = (target << 48) | (uint64_t(value) << 16) | reg;
    };
    struct span { uint32_t reg; std::initializer_list<uint32_t> data; uint32_t zeros = 0; };
    const span program[] = {
        {0x1040,{split}}, {0x1104,{0}}, {0x1100,{0}}, {0x100c,{mode}}, {0x4004,{0xe}},
        {0x100c,{mode, 32, 9}}, {0x1020,{shape, ((k-1)<<16)|k, w, m, k*2*n, k*2, 0x1010000|n}},
        {0x1040,{split, w*k/32}}, {0x104c,{11, unit, unit, unit, unit},3},
        {0x1070,{d.a.dma + row*k*2, 0, 0xf000f, planar ? w : m*4, planar ? w : (-3*m) & 0xfffffff, shape, k}},
        {0x1100,{},2}, {0x1110,{weights}}, {0x1140,{},18}, {0x3010,{0x201, extent, n-1, 0}}, {0x3030,{0}},
        {0x400c,{0x1e4, 0xa8000002, 0}}, {0x4020,{d.c.dma + row*n*4, m << 4}}, {0x4030,{w-1, h-1, 0, (n-1)*0x10001}},
        {0x4040,{0x53, 0, 0, 0, 0x36e, 0, n-1, extent, 0x53},3}, {0x4070,{0x383, 0, 1, 0, 0, 1, 0}},
        {0x4090,{},8}, {0x40c0,{m*64, 0}}, {0x4100,{},12}
    };
    for (auto [reg, data, zeros] : program) {
        const auto target = reg < 0x3000 ? 0x201 : reg < 0x4000 ? 0x801 : 0x1001;
        for (auto x : data) { write(target, reg, x); reg += 4; }
        for (uint32_t i = 0; i < zeros; ++i) write(target, reg + 4*i);
    }
    write(d.rocket ? 0x101 : 1, d.rocket ? 0x10 : 0);
    write(0x101, 0x14);
    write(0x41, 0);
    write(0x81, 8, 0xd);
    d.commands.active_bytes = count*8;
    return count-4;
}
static int run_tiles(freerknpu_device &d, uint32_t m, uint32_t n, uint32_t k,
                     const uint16_t *a, float *c, const buffer &weight) {
    const char *limit = m > 1 ? getenv("FREERKNPU_TILE") : nullptr;
    const bool planar = !limit && !d.rocket && m >= 128 && m%16 == 0 && k == 1536;
    const uint32_t cap = limit ? atoi(limit) : 0;
    const uint32_t tile = planar ? 80 : std::min({m, cap ? cap : 112u, 65536/k});
    uint32_t batch = tile;
#ifdef FREERKNPU_PARALLEL
    if (!limit && !d.rocket && m >= 128 && n >= 192 && (k == 576 || k == 1024 || planar)) batch = m;
#endif
    int rc;
    if ((rc = d.reserve(d.a, batch*k*2)) || (rc = d.reserve(d.c, batch*n*4)) ||
        (rc = d.reserve(d.commands, 1024)) || (!d.rocket && (rc = d.reserve(d.task, 4096)))) return rc;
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
        else if (batch > tile) transfer(k/8, block);
        else for (uint32_t p = 0; p < k/8; ++p) block(p);
        if ((rc = d.sync(d.a, true)) || (rc = d.sync(d.c, true))) return rc;
        auto submit = [&](uint32_t start) {
            const std::array<uint32_t, 6> key{rows, n, k, d.a.dma, weight.dma, d.c.dma};
            if (!d.rocket && rows == 1 && key == d.vendor_key) return d.submit(weight, 0);
            d.vendor_key = key;
            return d.submit(weight, emit(d, std::min(tile, rows-start), n, k, weight.dma, start));
        };
        if ((rc = submit(0))) return rc;
        if (batch == tile && !d.rocket && (rc = d.sync(d.c, false))) return rc;
        if (rows == 1) { memcpy(c + base*n, output, n*4); continue; }
        auto unpack = [&](uint32_t r, uint32_t part, uint32_t parts) {
            const uint32_t begin = n/16*part/parts*16, end = n/16*(part+1)/parts*16;
            const uint32_t height = std::min(tile, rows - r);
            auto *src = output + r*n;
#ifdef FREERKNPU_PARALLEL
            if (parts > 1) sync_lines(reinterpret_cast<char *>(src + begin*height), (end-begin)*height*4, false);
#endif
            for (uint32_t j = begin; j < end; j += 16)
                for (uint32_t i = 0; i < height; ++i)
                    for (uint32_t p = j; p < j+16; p += 4)
                        memcpy(c + (base+r+i)*n + p, src + p*height + i*4, 16);
        };
        if (batch == tile) unpack(0, 0, 1);
        else for (uint32_t r = 0; r < rows && !rc; r += tile)
            transfer(4, [&](uint32_t i) {
                if (r+tile >= rows) unpack(r, i, 4);
                else if (i == 0) rc = submit(r+tile);
                else unpack(r, i-1, 3);
            });
        if (rc) return rc;
    }
    if (getenv("FREERKNPU_TRACE"))
        fprintf(stderr, "FreeRKNPU %s completed M=%u N=%u K=%u submissions=%u\n",
                d.rocket ? "rocket" : "rknpu", m, n, k, (m + tile - 1)/tile);
    return 0;
}
static bool valid(uint32_t x) { return x && x <= 4096 && x%32 == 0; }
// Validate while packing 64-byte blocks. A is contiguous; W interleaves sixteen rows.
static bool finite_blocks(const uint16_t *src, uint32_t rows, uint32_t k, uint16_t *dst = nullptr) {
    const uint32_t group = dst ? 16 : 1;
#ifdef __aarch64__
    uint16x8_t peak[4] = {};
#else
    uint16_t peak = 0;
#endif
    for (uint32_t j = 0; j < rows; j += group)
        for (uint32_t p = 0; p < k; p += 32)
            for (uint32_t lane = 0; lane < group; ++lane) {
                const auto *block = src + (j+lane)*k + p;
#ifdef __aarch64__
                if (dst && p+64 < k) __builtin_prefetch(block+64);
                auto x = vld1q_u16_x4(block);
                if (dst) { vst1q_u16_x4(dst, x); dst += 32; }
                // Discard the sign bit. Infinity and NaN now start at 0xf800.
                for (int i = 0; i < 4; ++i) peak[i] = vmaxq_u16(peak[i], vshlq_n_u16(x.val[i], 1));
#else
                if (dst) { memcpy(dst, block, 64); dst += 32; }
                for (int i = 0; i < 32; ++i) peak = std::max(peak, uint16_t(block[i] & 0x7fff));
#endif
            }
#ifdef __aarch64__
    for (auto v : peak) if (vmaxvq_u16(v) >= 0xf800) return false;
    return true;
#else
    return peak < 0x7c00;
#endif
}
static int pack(freerknpu_device &d, buffer &b, uint32_t n, uint32_t k, const uint16_t *w) {
    if (int rc = d.reserve(b, n*k*2)) return rc;
    b.active_bytes = n*k*2;
    if (!finite_blocks(w, n, k, static_cast<uint16_t *>(b.ptr))) return -ERANGE;
    int rc = d.rocket ? 0 : d.sync(b, true);
    d.failed = rc != 0;
    return rc;
}
static int multiply(freerknpu_device *d, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                    const uint16_t *w, const buffer &packed, float *c) {
    if (!finite_blocks(a, 1, m*k)) return -ERANGE;
    std::lock_guard<std::mutex> guard(d->lock);
    if (d->failed) return -EIO;
    int rc = w ? pack(*d, d->w, n, k, w) : 0;
    if (rc) { d->failed |= rc != -ERANGE; return rc; }
    if (d->lock_per_call && flock(d->fd, LOCK_EX)) return -errno;
    rc = run_tiles(*d, m, n, k, a, c, packed);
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
