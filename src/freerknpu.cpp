#include "freerknpu.h"
#include "device_discovery.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <initializer_list>
#include <libdrm/drm.h>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

// Command word layout: type[63:48] | value[47:16] | register[15:0].
// regcfg_amount counts the 108 64-bit register words emitted by the program
// table below, summed in order:
// 1+1+1+1+1+3+7+2+8+7+2+1+18+4+1+3+2+4+12+7+8+2+12 = 108.
// The four-word PC trailer is separate, so a command buffer is 112 words.
static constexpr uint32_t vendor_task_words = 108;
static constexpr uint32_t command_trailer_words = 4;
static constexpr uint32_t command_words = vendor_task_words + command_trailer_words;
static constexpr uint32_t command_bytes = command_words * sizeof(uint64_t);

static constexpr uint32_t page_bytes = 4096;
static constexpr uint32_t max_strip_n = 8192;
static constexpr uint32_t max_slice_k = 8192;
static constexpr uint32_t max_m = 4096;
static constexpr uint32_t max_k = 16384;
static constexpr uint32_t dimension_alignment = 32;
static constexpr uint32_t cache_line_bytes = 64;
static constexpr uint32_t max_device_nodes = 64;
// Internal only: negative values are driver errors, including -ERANGE.
static constexpr int nonfinite_input = 1;

// Four A76 cores handle the transfers; the NPU benchmark is pinned to 4-7.
static constexpr uint32_t transfer_threads = 4;
static constexpr uint32_t max_rocket_tasks = 32;
// Limit prepared commands to 8 MiB of additional GEM storage per device.
static constexpr uint32_t max_cached_commands = 1024;
static constexpr uint32_t max_cached_bytes = 2 * page_bytes;
static constexpr uint32_t submit_timeout_ms = 6000;

// A task may cover at most 64K elements; larger shapes split into two passes.
static constexpr uint32_t task_element_limit = 65536;
// One command pass addresses at most 112 rows; a task over the element limit
// splits its rows into two passes, and the tiled path may use 224 rows.
// The row limit is unrelated to the command word count.
static constexpr uint32_t max_task_rows = 112;
// A CBUF bank holds 16K FP16 elements; the hardware addresses 12 banks.
static constexpr uint32_t cna_bank_elements = 16384;
static constexpr uint32_t cna_bank_limit = 12;
// Clean or invalidate large buffers in parallel above this byte count.
static constexpr uint32_t cache_parallel_bytes = 131072;
// Size one tiled task's input at about 128K elements for large M.
static constexpr uint32_t tile_element_budget = 131072;
// Pack weights in parallel above this element count.
static constexpr uint32_t parallel_pack_elements = 65536;
[[maybe_unused]] static constexpr uint32_t parallel_input_elements = 32768;
[[maybe_unused]] static constexpr uint32_t parallel_output_elements = 16384;
// CNA weights are laid out in 32-column banks.
static constexpr uint32_t cna_weight_bank = 32;
static constexpr uint32_t tile_row_alignment = 16;

static constexpr uint32_t mem_non_contiguous = 1;
static constexpr uint32_t mem_cacheable = 2;
static constexpr uint32_t mem_kernel_mapping = 8;
static constexpr uint32_t mem_iommu_limit_alignment = 1024;
static constexpr uint32_t mem_sync_to_device = 1;
static constexpr uint32_t mem_sync_from_device = 2;

static constexpr uint32_t submit_flags = 5;
static constexpr uint32_t task_enable_mask = 0xd;
static constexpr uint32_t task_interrupt_mask = 0x300;
static constexpr uint32_t task_interrupt_clear = 0x1ffff;
static constexpr uint32_t max_iommu_domains = 16;
static constexpr uint64_t iommu_domain_budget = 3ULL << 30;
static constexpr uint32_t vendor_act_set_domain = 25;

using u16x8 = uint16_t __attribute__((vector_size(16)));

// Vendor DRM ABI (drivers/gpu/drm/rockchip/rknpu).
struct vendor_action {
    uint32_t flags, value;
};

struct mem_create {
    uint32_t handle, flags;
    uint64_t size, obj_addr, dma_addr, sram_size;
    int32_t iommu_domain_id;
    uint32_t core_mask;
};

struct mem_map {
    uint32_t handle, reserved;
    uint64_t offset;
};

struct mem_destroy {
    uint32_t handle, reserved;
    uint64_t obj_addr;
};

struct mem_sync {
    uint32_t flags, reserved;
    uint64_t obj_addr, offset, size;
};

struct vendor_task {
    uint32_t flags, op_idx, enable_mask, int_mask, int_clear, int_status;
    uint32_t regcfg_amount, regcfg_offset;
    uint64_t regcmd_addr;
};

struct vendor_submit {
    uint32_t flags, timeout, task_start, task_number, task_counter;
    int32_t priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id, reserved;
    uint64_t task_base_addr;
    int64_t hw_elapse_time;
    uint32_t core_mask;
    int32_t fence_fd;

    struct {
        uint32_t task_start, task_number;
    } subcore_task[5];
};

// Linux include/uapi/drm/rocket_accel.h (MIT, Tomeu Vizoso).
struct rocket_create {
    uint32_t size, handle;
    uint64_t dma_address, offset;
};

struct rocket_prep {
    uint32_t handle, reserved;
    int64_t timeout_ns;
};

struct rocket_fini {
    uint32_t handle, reserved;
};

struct rocket_task {
    uint32_t regcmd, regcmd_count;
};

struct rocket_job {
    uint64_t tasks, in_bo_handles, out_bo_handles;
    uint32_t task_count, task_struct_size, in_bo_handle_count, out_bo_handle_count;
};

struct rocket_submit {
    uint64_t jobs;
    uint32_t job_count, job_struct_size;
    uint64_t reserved;
};

// Local Rocket extension. Stock kernels keep separate DRM opens.
static constexpr auto rocket_parallel = _IOWR('d', 0x44, rocket_submit);
static constexpr uint64_t rocket_parallel_v1 = 0x524b5001;
static constexpr uint64_t rocket_chain = 1;
static constexpr uint64_t rocket_cap_output = 2;
static constexpr uint64_t rocket_sync_batch = 4;

static_assert(sizeof(vendor_action) == 8 && sizeof(mem_create) == 48 && sizeof(mem_map) == 16 &&
              sizeof(mem_destroy) == 16 && sizeof(mem_sync) == 32);
static_assert(sizeof(vendor_task) == 40 && offsetof(vendor_task, regcmd_addr) == 32);
static_assert(sizeof(vendor_submit) == 104 && offsetof(vendor_submit, task_obj_addr) == 24 &&
              offsetof(vendor_submit, subcore_task) == 64);
static_assert(sizeof(rocket_create) == 24 && sizeof(rocket_prep) == 16 && sizeof(rocket_fini) == 8 &&
              sizeof(rocket_task) == 8);
static_assert(sizeof(rocket_job) == 40 && sizeof(rocket_submit) == 24);

struct buffer {
    void *ptr = nullptr;
    uint64_t object = 0;
    uint32_t handle = 0, dma = 0, size = 0, active = 0, clean = 0;
    int32_t domain = 0;
    bool device_owned = false;
};

// NPU register map. Names follow the RK3588 CNA/CORE/DPU blocks; registers
// that are only zeroed for this task keep a block-prefixed address name.
namespace npu {
constexpr uint64_t cna_command = 0x201;
constexpr uint64_t core_command = 0x801;
constexpr uint64_t dpu_command = 0x1001;

constexpr uint32_t cna_conv_con1 = 0x100c;
constexpr uint32_t cna_data_size0 = 0x1020;
constexpr uint32_t cna_cbuf_con0 = 0x1040;
constexpr uint32_t cna_cvt_con0 = 0x104c;
constexpr uint32_t cna_feature_data_addr = 0x1070;
constexpr uint32_t cna_control_1100 = 0x1100;
constexpr uint32_t cna_control_1104 = 0x1104;
constexpr uint32_t cna_dcomp_addr0 = 0x1110;
constexpr uint32_t cna_control_1140 = 0x1140;

constexpr uint32_t core_misc_cfg = 0x3010;
constexpr uint32_t core_reserved_3030 = 0x3030;

constexpr uint32_t dpu_s_pointer = 0x4004;
constexpr uint32_t dpu_feature_mode_cfg = 0x400c;
constexpr uint32_t dpu_dst_base_addr = 0x4020;
constexpr uint32_t dpu_data_cube_width = 0x4030;
constexpr uint32_t dpu_bs_cfg = 0x4040;
constexpr uint32_t dpu_ew_cfg = 0x4070;
constexpr uint32_t dpu_reserved_4090 = 0x4090;
constexpr uint32_t dpu_surface_add = 0x40c0;
constexpr uint32_t dpu_lut_access_cfg = 0x4100;
} // namespace npu

// An exclusive vendor session holds the card lock for its lifetime, so a
// shared submit in the same process would block on flock until the exclusive
// session closed. Coordinate exclusive sessions and in-flight shared submits
// under one process mutex so neither can race with the other on flock.
static std::mutex vendor_session_lock;
static uint32_t exclusive_sessions = 0;
static uint32_t shared_submits = 0;

static int drm_ioctl(int fd, unsigned long request, void *data) {
    while (ioctl(fd, request, data) < 0) {
        if (errno != EINTR)
            return -errno;
    }
    return 0;
}

static int lock_fd(int fd, int operation) {
    while (flock(fd, operation) < 0) {
        if (errno != EINTR)
            return -errno;
    }
    return 0;
}

static uint32_t min_u32(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static uint32_t align_up(uint32_t x) {
    return (x + dimension_alignment - 1) & ~(dimension_alignment - 1);
}

static bool valid_k(uint32_t k) {
    return k && k <= max_k;
}

static bool valid_n(uint32_t n, uint32_t k) {
    return n && size_t(n) <= SIZE_MAX / (size_t(k) * sizeof(uint16_t));
}

struct row_plan {
    uint32_t rows, tile, tiles;
};

struct task_layout {
    uint32_t banks, passes;
};

static task_layout plan_task(uint32_t rows, uint32_t kp) {
    if (!rows || rows > 2 * max_task_rows || !kp || kp > max_slice_k || kp % dimension_alignment)
        return {};
    const uint32_t elements = rows * kp;
    const uint32_t passes = elements > task_element_limit ? 2 : 1;
    // Reserve one packed block of 16 weight columns as a conservative guard.
    const uint32_t data = (elements + cna_bank_elements - 1) / cna_bank_elements;
    const uint32_t weights = (16 * kp + cna_bank_elements - 1) / cna_bank_elements;
    if (elements > tile_element_budget || rows % passes || rows / passes > max_task_rows ||
        data + weights > cna_bank_limit)
        return {};
    return {data, passes};
}

static row_plan plan_rows(uint32_t m, uint32_t kp) {
    const uint32_t limit = min_u32(max_task_rows, task_element_limit / kp);
    const uint32_t rows = min_u32(m, min_u32(512, max_rocket_tasks * limit));
    uint32_t tile = min_u32(rows, limit);
    if (rows >= 128 && rows % tile_row_alignment == 0 && kp >= 576 && kp <= 2048)
        tile = min_u32(rows, (tile_element_budget / kp) & ~(tile_row_alignment - 1));
    // Balance unpack work across three tiles: 176/176/160 instead of 224/224/64.
    if (rows == 512 && tile == 2 * max_task_rows)
        tile = 176;
    if (!plan_task(tile, kp).passes || (rows % tile && !plan_task(rows % tile, kp).passes))
        return {};
    return {rows, tile, (rows + tile - 1) / tile};
}

bool freerknpu_supports_matmul(uint32_t m, uint32_t n, uint32_t k) {
    if (!m || m > max_m || !valid_k(k) || !valid_n(n, k) || n > SIZE_MAX / (size_t(m) * sizeof(float)))
        return false;
    for (uint32_t k0 = 0; k0 < k; k0 += max_slice_k) {
        const uint32_t kp = align_up(min_u32(max_slice_k, k - k0));
        for (uint32_t left = m; left;) {
            const auto plan = plan_rows(left, kp);
            if (!plan.rows || plan.tiles > max_rocket_tasks)
                return false;
            left -= plan.rows;
        }
    }
    return true;
}

static bool has_nonfinite_fp16(u16x8 v) {
    for (int i = 0; i < 8; ++i)
        if (v[i] >= 0xf800)
            return true;
    return false;
}

static void copy_fp16x8(void *dst, const void *src, u16x8 &max_abs_bits) {
    u16x8 v;
    memcpy(&v, src, 16);
    memcpy(dst, &v, 16);
    max_abs_bits = (v << 1) > max_abs_bits ? (v << 1) : max_abs_bits;
}

#if defined(__aarch64__) && defined(_OPENMP)
#define FAST_OMP(...) _Pragma(#__VA_ARGS__)
#define CACHE_SYNC() asm volatile("dsb sy" ::: "memory")
// Each packed weight block gets one maintenance instruction. Unknown or
// different line sizes must use MEM_SYNC for every vendor transfer.
static const bool fast_cache_enabled = sysconf(_SC_LEVEL1_DCACHE_LINESIZE) == cache_line_bytes;

// dc cvac cleans to the point of coherency; dc civac invalidates from it.
static void cache_line_sync(void *p, bool to_device) {
    if (to_device)
        asm volatile("dc cvac,%0" ::"r"(p) : "memory");
    else
        asm volatile("dc civac,%0" ::"r"(p) : "memory");
}

static bool probe_dc_zva_64() {
    uint64_t dczid = 0;
    asm volatile("mrs %0, dczid_el0" : "=r"(dczid));
    return ((dczid & 0x10u) == 0) && ((4u << (dczid & 0xfu)) == cache_line_bytes);
}

static const bool fast_dc_zva_enabled = fast_cache_enabled && probe_dc_zva_64();

static inline void cache_line_zero(void *p) {
    if (fast_dc_zva_enabled)
        asm volatile("dc zva,%0" ::"r"(p) : "memory");
}

static void cache_range_sync(void *p, uint32_t n, bool to_device) {
    for (uint32_t i = 0; i < n; i += cache_line_bytes)
        cache_line_sync((char *)p + i, to_device);
    CACHE_SYNC();
}
#else
#define FAST_OMP(...)
#define CACHE_SYNC() ((void)0)
static constexpr bool fast_cache_enabled = false;

[[maybe_unused]] static void cache_line_sync(void *, bool) {}

[[maybe_unused]] static void cache_line_zero(void *) {}

[[maybe_unused]] static void cache_range_sync(void *, uint32_t, bool) {}
#endif

// Emit the 108 register words for one task plus the four-word PC trailer.
// The caller allocates exactly command_words and treats false as an internal
// sizing error.
// The FP16 command sequence follows the author's allbilly/tinygrad-npu fork,
// _matmul_body and _encode_task_chain (MIT), adapted to the table-driven
// emitter. See README.md "License and references".
static bool emit_task(uint64_t *dst, uint32_t m, uint32_t n, uint32_t k, uint32_t a, uint32_t wt, uint32_t c,
                      uint32_t next, bool rocket) {
    uint32_t word_count = 0;
    bool overflow = false;

    const auto [banks, h] = plan_task(m, k);
    if (!n || n > max_strip_n || n % cna_weight_bank || !h)
        return false;
    // The low nibble is the bank count; the high nibble is 12 - banks.
    uint32_t split = ((cna_bank_limit - banks) << 4) | banks;
    // Tall tasks run as two passes; w is the rows per pass.
    uint32_t w = m / h;
    uint32_t mode = h > 1 ? 0x20000120 : 0x120;
    uint32_t shp = (w << 16) | h;
    uint32_t ext = ((h - 1) << 16) | (w - 1);
    // Bit 16 is set in the conversion configuration words.
    uint32_t u = 1u << 16;

    auto write_command = [&](uint64_t type, uint32_t address, uint32_t value = 0) {
        if (word_count >= command_words) {
            overflow = true;
            return;
        }
        dst[word_count++] = (type << 48) | (uint64_t(value) << 16) | address;
    };

    // Table entry: starting register, consecutive values, trailing zero words.
    const struct {
        uint32_t address;
        std::initializer_list<uint32_t> values;
        uint32_t zero_words = 0;
    } program[] = {
        {npu::cna_cbuf_con0, {split}},       // CBUF bank split
        {npu::cna_control_1104, {0}},        // CNA control
        {npu::cna_control_1100, {0}},        // CNA control
        {npu::cna_conv_con1, {mode}},        // convolution mode
        {npu::dpu_s_pointer, {0xe}},         // DPU pointer
        {npu::cna_conv_con1, {mode, 32, 9}}, // mode and kernel extents
        {npu::cna_data_size0, {shp, ((k - 1) << 16) | k, w, m, k * 2 * n, k * 2, 0x1010000 | n}},
        {npu::cna_cbuf_con0, {split, w * k / 32}}, // split and depth
        {npu::cna_cvt_con0, {11, u, u, u, u}, 3},  // conversion config
        {npu::cna_feature_data_addr,
         {a, 0, 0xf000f, h > 1 ? w : m * 4, h > 1 ? w : (-3 * m) & 0xfffffff, shp, k}},
        {npu::cna_control_1100, {}, 2},               // zero CNA controls
        {npu::cna_dcomp_addr0, {wt}},                 // weight DMA address
        {npu::cna_control_1140, {}, 18},              // zero CNA controls
        {npu::core_misc_cfg, {0x201, ext, n - 1, 0}}, // CORE dimensions
        {npu::core_reserved_3030, {0}},
        {npu::dpu_feature_mode_cfg, {0x1e4, 0xa8000002, 0}},               // DPU feature and format
        {npu::dpu_dst_base_addr, {c, m << 4}},                             // output base and stride
        {npu::dpu_data_cube_width, {w - 1, h - 1, 0, (n - 1) * 0x10001}},  // cube dims
        {npu::dpu_bs_cfg, {0x53, 0, 0, 0, 0x36e, 0, n - 1, ext, 0x53}, 3}, // BS/BN config
        {npu::dpu_ew_cfg, {0x383, 0, 1, 0, 0, 1, 0}},                      // EW config
        {npu::dpu_reserved_4090, {}, 8},                                   // zero DPU words
        {npu::dpu_surface_add, {m * 64, 0}},                               // output surface stride
        {npu::dpu_lut_access_cfg, {}, 12},                                 // zero LUT words
    };

    for (auto [address, values, zero_words] : program) {
        uint64_t type = address < npu::core_misc_cfg   ? npu::cna_command
                        : address < npu::dpu_s_pointer ? npu::core_command
                                                       : npu::dpu_command;
        for (auto value : values) {
            write_command(type, address, value);
            address += 4;
        }
        for (uint32_t i = 0; i < zero_words; ++i)
            write_command(type, address + 4 * i);
    }

    // PC trailer. A chained task points at the next command buffer and
    // advertises 55 PC registers; rocket tasks always use the chained form.
    write_command(next || rocket ? 0x101 : 1, next || rocket ? 0x10 : 0, next);
    write_command(0x101, 0x14, next ? 55 : 0);
    write_command(0x41, 0);
    write_command(0x81, 8, 0xd);
    return !overflow && word_count == command_words;
}

struct command_cache {
    buffer buf{};
    uint32_t key[7]{};
    rocket_task tasks[max_rocket_tasks]{};
};

struct i8_part_slice {
    uint32_t col_off, width;
    size_t c_off;
};

struct vendor_i8_cache {
    buffer cmd{}, task{};
    vendor_submit submit{};
    uint32_t key[8]{};
    std::vector<i8_part_slice> slices{};
    uint32_t slices_per_rk[4]{};
    uint32_t item_slice_base[4]{};
};

struct freerknpu_weight {
    freerknpu_device *dev;
    std::vector<buffer> strips;
    uint32_t n, k;
    freerknpu_weight *next;
    std::unique_ptr<command_cache[]> commands;
    uint32_t decode_lanes = 0;
    int32_t domain = 0;
    bool int8 = false;
    uint32_t i8_strip_n = 0;
    std::vector<float> scales{};
    mutable vendor_i8_cache vendor_i8[2]{};
    mutable vendor_i8_cache vendor_i8_multi[2]{};
};

static uint32_t core_count(uint32_t n) {
    return min_u32(3, 1 + (n - 1) / cna_weight_bank);
}

struct column_range {
    uint32_t start, width;
};

static column_range split_columns(uint32_t n, uint32_t i, uint32_t lanes) {
    const uint32_t banks = align_up(n) / cna_weight_bank;
    const uint32_t start = banks * i / lanes * cna_weight_bank;
    const uint32_t end = banks * (i + 1) / lanes * cna_weight_bank;
    return {start, min_u32(n, end) - start};
}

struct submit_context {
    int fd = -1;
    bool shared_vm = false, borrowed_fd = false, chained = false;
    bool readonly_output = false;
    uint32_t input_handles[3]{};
    bool use_rocket = false, submit_failed = false;
    bool profile = false;
    unsigned long long submissions = 0;
    buffer input_buf{}, weight_buf{}, output_buf{}, task_buf{};
    buffer fa_k_buf[3]{}, fa_vt_buf[3]{};
    buffer fa_in_buf[2]{}, fa_s_buf[2]{}, fa_p_buf[2]{}, fa_o_buf[2]{};
    buffer spare_input{}, spare_output{};
    buffer extra_input[max_iommu_domains - 1]{};
    buffer extra_output[max_iommu_domains - 1]{};
    uint64_t domain_used[max_iommu_domains]{};
    int32_t max_domain = 0;
    command_cache commands{};
    vendor_submit cached_submit{};

    buffer &input_for(int32_t domain) {
        return domain > 0 ? extra_input[domain - 1] : input_buf;
    }

    buffer &output_for(int32_t domain) {
        return domain > 0 ? extra_output[domain - 1] : output_buf;
    }

    bool is_output_buf(const buffer &buf) const {
        return &buf == &output_buf || &buf == &fa_s_buf[0] || &buf == &fa_s_buf[1] || &buf == &fa_o_buf[0] ||
               &buf == &fa_o_buf[1] ||
               (&buf >= extra_output && &buf < extra_output + (max_iommu_domains - 1));
    }

    int32_t pick_domain(uint64_t need) const {
        for (uint32_t d = 0; d < max_iommu_domains; ++d) {
            if (domain_used[d] + need <= iommu_domain_budget)
                return int32_t(d);
        }
        return -1;
    }

    void shutdown() {
        if (fd < 0)
            return;
        for (buffer *buf :
             {&task_buf,     &commands.buf, &output_buf,   &weight_buf,   &input_buf,    &fa_k_buf[0],
              &fa_k_buf[1],  &fa_k_buf[2],  &fa_vt_buf[0], &fa_vt_buf[1], &fa_vt_buf[2], &fa_in_buf[0],
              &fa_in_buf[1], &fa_s_buf[0],  &fa_s_buf[1],  &fa_p_buf[0],  &fa_p_buf[1],  &fa_o_buf[0],
              &fa_o_buf[1],  &spare_input,  &spare_output})
            release(*buf);
        for (uint32_t i = 0; i < max_iommu_domains - 1; ++i) {
            release(extra_output[i]);
            release(extra_input[i]);
        }
        if (!use_rocket && max_domain > 0) {
            vendor_action act = {vendor_act_set_domain, 0};
            drm_ioctl(fd, _IOWR('d', 0x40, vendor_action), &act);
        }
        memset(domain_used, 0, sizeof(domain_used));
        max_domain = 0;
        if (!borrowed_fd)
            close(fd);
        fd = -1;
    }

    ~submit_context() {
        shutdown();
    }

    // A failed submit can leave the kernel owning the GEM objects.
    // Unmap the CPU view and drop the handle without closing it; the fd
    // teardown releases the kernel objects. Clear buf so a second release
    // cannot unmap it again.
    int release(buffer &buf) {
        memset(commands.key, 0, sizeof(commands.key));
        if (!buf.handle)
            return 0;
        if (!use_rocket && buf.domain >= 0 && uint32_t(buf.domain) < max_iommu_domains &&
            domain_used[buf.domain] >= buf.size)
            domain_used[buf.domain] -= buf.size;
        if (buf.ptr) {
            munmap(buf.ptr, buf.size);
        }
        if (submit_failed) {
            buf = {};
            return 0;
        }
        if (use_rocket) {
            drm_gem_close close_args = {buf.handle, 0};
            int rc = drm_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &close_args);
            buf = {};
            return rc;
        }
        mem_destroy destroy = {};
        destroy.handle = buf.handle;
        destroy.obj_addr = buf.object;
        int rc = drm_ioctl(fd, _IOWR('d', 0x44, mem_destroy), &destroy);
        buf = {};
        return rc;
    }

    int reserve(buffer &buf, uint32_t bytes, bool kernel_map = false, int32_t domain = 0) {
        if (domain < 0 || uint32_t(domain) >= max_iommu_domains)
            return -EINVAL;
        // Rocket PREP/FINI sync the entire allocation, even for smaller projections.
        if (use_rocket && (&buf == &input_buf || &buf == &output_buf)) {
            auto &spare = &buf == &input_buf ? spare_input : spare_output;
            if ((bytes > buf.size && spare.size > buf.size) ||
                (buf.size >= cache_parallel_bytes && bytes <= buf.size / 2 && spare.size < buf.size))
                std::swap(buf, spare);
        }
        buf.active = bytes;
        if (bytes <= buf.size && buf.domain == domain)
            return 0;
        if (int rc = release(buf))
            return rc;
        uint32_t size = (bytes + page_bytes - 1) & ~(page_bytes - 1);
        uint64_t dma = 0;
        uint64_t mmap_offset = 0;
        const bool output = readonly_output && &buf == &output_buf;
        if (use_rocket) {
            rocket_create create = {};
            create.size = size;
            auto request = _IOWR('d', 0x40, rocket_create);
            if (output)
                request = _IOWR('d', 0x46, rocket_create);
            else if (shared_vm && &buf != &output_buf)
                request = _IOWR('d', 0x45, rocket_create);
            if (int rc = drm_ioctl(fd, request, &create))
                return rc;
            buf.handle = create.handle;
            dma = create.dma_address;
            mmap_offset = create.offset;
        } else {
            mem_create create = {};
            create.flags = mem_non_contiguous | mem_cacheable | mem_iommu_limit_alignment |
                           ((kernel_map || &buf == &task_buf) ? mem_kernel_mapping : 0);
            create.size = size;
            create.iommu_domain_id = domain;
            if (int rc = drm_ioctl(fd, _IOWR('d', 0x42, mem_create), &create))
                return rc;
            buf.handle = create.handle;
            buf.object = create.obj_addr;
            dma = create.dma_addr;
            mem_map map = {};
            map.handle = buf.handle;
            if (int rc = drm_ioctl(fd, _IOWR('d', 0x43, mem_map), &map)) {
                release(buf);
                return rc;
            }
            mmap_offset = map.offset;
        }
        if (dma > UINT32_MAX - (size - 1)) {
            release(buf);
            return -EOVERFLOW;
        }
        void *ptr =
            mmap(nullptr, size, output ? PROT_READ : PROT_READ | PROT_WRITE, MAP_SHARED, fd, mmap_offset);
        if (ptr == MAP_FAILED) {
            int rc = -errno;
            release(buf);
            return rc;
        }
        buf.ptr = ptr;
        buf.dma = uint32_t(dma);
        buf.size = size;
        buf.active = bytes;
        buf.clean = 0;
        buf.domain = domain;
        buf.device_owned = use_rocket;
        if (!use_rocket) {
            domain_used[domain] += size;
            if (domain > max_domain)
                max_domain = domain;
        }
        // Output-only BOs stay device-owned until the first completion.
        return use_rocket && !output ? sync(buf, false) : 0;
    }

    int sync(buffer &buf, bool to_device) {
        if (use_rocket) {
            // PREP starts CPU ownership and waits for prior NPU jobs; FINI
            // synchronizes caches for the next NPU access.
            if (to_device) {
                if (readonly_output && &buf == &output_buf) {
                    buf.device_owned = true;
                    return 0;
                }
                rocket_fini fini = {buf.handle, 0};
                int rc = drm_ioctl(fd, _IOW('d', 0x43, rocket_fini), &fini);
                if (!rc)
                    buf.device_owned = true;
                return rc;
            }
            timespec now{};
            if (clock_gettime(CLOCK_MONOTONIC, &now))
                return -errno;
            int64_t now_ns = int64_t(now.tv_sec) * 1000000000LL + now.tv_nsec;
            rocket_prep prep = {};
            prep.handle = buf.handle;
            prep.timeout_ns = now_ns + int64_t(submit_timeout_ms) * 1000000LL;
            int rc = drm_ioctl(fd, _IOW('d', 0x42, rocket_prep), &prep);
            if (!rc)
                buf.device_owned = false;
            return rc;
        }
        if (fast_cache_enabled) {
            if (is_output_buf(buf) && to_device) {
                if (buf.active <= buf.clean)
                    return 0;
                buf.clean = buf.active;
            }
            if (buf.active < cache_parallel_bytes) {
                cache_range_sync(buf.ptr, buf.active, to_device);
                return 0;
            }
            // Each chunk owner executes its own dsb on the core that issued
            // the maintenance instructions.
            FAST_OMP(omp parallel for num_threads(transfer_threads))
            for (uint32_t i = 0; i < transfer_threads; ++i) {
                uint32_t lines = (buf.active + cache_line_bytes - 1) / cache_line_bytes;
                uint32_t begin = lines * i / transfer_threads;
                cache_range_sync((char *)buf.ptr + begin * cache_line_bytes,
                                 (lines * (i + 1) / transfer_threads - begin) * cache_line_bytes, to_device);
            }
            return 0;
        }
        mem_sync sync_args = {};
        sync_args.flags = to_device ? mem_sync_to_device : mem_sync_from_device;
        sync_args.obj_addr = buf.object;
        sync_args.size = buf.active;
        return drm_ioctl(fd, _IOWR('d', 0x45, mem_sync), &sync_args);
    }

    int prepare_write(buffer &buf, uint32_t bytes, int32_t domain = 0) {
        if (int rc = reserve(buf, bytes, false, domain))
            return rc;
        return buf.device_owned ? sync(buf, false) : 0;
    }

    int pack_weights(buffer &buf, uint32_t n, uint32_t k, uint32_t stride, const uint16_t *src,
                     int32_t domain = 0) {
        uint32_t np = align_up(n), kp = align_up(k);
        if (int rc = prepare_write(buf, np * kp * 2, domain))
            return rc;
        auto *dst = static_cast<uint16_t *>(buf.ptr);
        int bad = 0;
        [[maybe_unused]] bool parallel = np * kp >= parallel_pack_elements;
        // Cache maintenance runs on the thread that wrote the block, so each
        // thread must execute its own dsb after its share of the loop.
        FAST_OMP(omp parallel num_threads(transfer_threads) if (parallel)) {
            FAST_OMP(omp for reduction(|:bad))
            for (uint32_t j = 0; j < np; j += 16) {
                u16x8 max_abs_bits[4] = {};
                auto *out = dst + j * kp;
                for (uint32_t p = 0; p < kp; p += 32) {
                    auto *blk_out = out;
                    for (uint32_t l = 0; l < 16; ++l, out += 32) {
                        if (!use_rocket && fast_dc_zva_enabled)
                            cache_line_zero(out);
                        if (j + l < n && p + 32 <= k) {
                            const auto *blk = src + size_t(j + l) * stride + p;
                            if (p + 64 < k)
                                __builtin_prefetch(blk + 64);
                            for (int i = 0; i < 4; ++i)
                                copy_fp16x8(out + i * 8, blk + i * 8, max_abs_bits[i]);
                        } else {
                            uint16_t tmp[32] = {};
                            if (j + l < n && p < k)
                                memcpy(tmp, src + size_t(j + l) * stride + p, (k - p) * sizeof(uint16_t));
                            for (int i = 0; i < 4; ++i)
                                copy_fp16x8(out + i * 8, tmp + i * 8, max_abs_bits[i]);
                        }
                    }
                    if (!use_rocket && fast_cache_enabled) {
                        for (uint32_t l = 0; l < 16; ++l)
                            cache_line_sync(blk_out + l * 32, true);
                    }
                }
                for (auto value : max_abs_bits)
                    bad |= has_nonfinite_fp16(value);
            }
            if (!use_rocket && fast_cache_enabled)
                CACHE_SYNC();
        }
        if (bad)
            return nonfinite_input;
        if (use_rocket || !fast_cache_enabled)
            return sync(buf, true);
        return 0;
    }

    static int pack_input(uint16_t *const inputs[], uint32_t count, uint32_t m, uint32_t k, uint32_t kp,
                          uint32_t tile, uint32_t stride, const uint16_t *src) {
        auto *in = inputs[0];
        int bad = 0;
        if (count == 1 && k == kp && m > 1 && m * kp >= parallel_input_elements) {
            FAST_OMP(omp parallel for num_threads(transfer_threads) reduction(|:bad))
            for (uint32_t p = 0; p < kp / 8; ++p) {
                u16x8 max_abs_bits = {};
                for (uint32_t r = 0; r < m; r += tile)
                    for (uint32_t i = 0, rows = min_u32(tile, m - r); i < rows; ++i)
                        copy_fp16x8(in + r * kp + 8 * (p * rows + i), src + size_t(r + i) * stride + p * 8,
                                    max_abs_bits);
                bad |= has_nonfinite_fp16(max_abs_bits);
            }
            return bad ? nonfinite_input : 0;
        }
        FAST_OMP(omp parallel for num_threads(transfer_threads) reduction(|:bad) if(m > 1 && m * kp >= parallel_input_elements))
        for (uint32_t p = 0; p < kp / 8; ++p) {
            u16x8 max_abs_bits = {};
            for (uint32_t r = 0; r < m; r += tile) {
                const uint32_t rows = min_u32(tile, m - r);
                const uint32_t offset = r * kp + 8 * p * rows;
                if ((p + 1) * 8 <= k) {
                    for (uint32_t i = 0; i < rows; ++i)
                        copy_fp16x8(in + offset + 8 * i, src + size_t(r + i) * stride + p * 8, max_abs_bits);
                } else {
                    for (uint32_t i = 0; i < rows; ++i) {
                        uint16_t tmp[8] = {};
                        if (p * 8 < k)
                            memcpy(tmp, src + size_t(r + i) * stride + p * 8, (k - p * 8) * sizeof(uint16_t));
                        copy_fp16x8(in + offset + 8 * i, tmp, max_abs_bits);
                    }
                }
                // Each DRM context needs the same packed block in its own address space.
                for (uint32_t lane = 1; lane < count; ++lane)
                    memcpy(inputs[lane] + offset, in + offset, rows * 8 * sizeof(uint16_t));
            }
            bad |= has_nonfinite_fp16(max_abs_bits);
        }
        return bad ? nonfinite_input : 0;
    }

    int submit_strip(uint32_t m, uint32_t n, uint32_t kp, uint32_t tile, uint32_t tiles, const buffer &input,
                     const buffer &weight, rocket_job &job, command_cache &cache, int32_t domain = 0,
                     uint32_t input_kp = 0, buffer *custom_out = nullptr) {
        auto &command_buf = cache.buf;
        auto &cached_key = cache.key;
        auto &cached_tasks = cache.tasks;
        auto &out_buf = custom_out ? *custom_out : output_for(domain);
        const uint32_t in_stride = input_kp ? input_kp : kp;
        uint32_t np = align_up(n);
        uint32_t cores = use_rocket ? 1 : core_count(np);
        uint32_t total = cores * tiles;
        if (use_rocket && tiles > max_rocket_tasks)
            return -EINVAL;
        if (int rc = reserve(out_buf, m * np * 4, false, domain))
            return rc;
        if (int rc = reserve(command_buf, total * command_bytes, false, domain))
            return rc;
        if (!use_rocket) {
            if (int rc = reserve(task_buf, total * sizeof(vendor_task), true, domain))
                return rc;
        }

        if (int rc = sync(out_buf, true))
            return rc;

        uint32_t current_key[7] = {m, np, kp, in_stride, input.dma, weight.dma, out_buf.dma};
        if (memcmp(current_key, cached_key, sizeof(current_key))) {
            if (command_buf.device_owned)
                if (int rc = sync(command_buf, false))
                    return rc;
            auto *words = static_cast<uint64_t *>(command_buf.ptr);
            auto *task_descs = static_cast<vendor_task *>(task_buf.ptr);
            for (uint32_t core = 0; core < cores; ++core) {
                const auto [bank_start, bank_width] = split_columns(np, core, cores);
                for (uint32_t t = 0; t < tiles; ++t) {
                    uint32_t row = t * tile, rows = min_u32(tile, m - row), idx = core * tiles + t;
                    uint32_t command_address = command_buf.dma + idx * command_bytes;
                    uint32_t next_command =
                        (!use_rocket || chained) && t + 1 < tiles ? command_address + command_bytes : 0;
                    if (!emit_task(words + idx * command_words, rows, bank_width, kp,
                                   input.dma + row * in_stride * 2, weight.dma + bank_start * kp * 2,
                                   out_buf.dma + row * np * 4 + bank_start * rows * 4, next_command,
                                   use_rocket))
                        return -EOVERFLOW;
                    if (use_rocket) {
                        cached_tasks[idx].regcmd = command_address;
                        cached_tasks[idx].regcmd_count = command_words;
                    } else {
                        vendor_task &desc = task_descs[idx];
                        desc.flags = 0;
                        desc.op_idx = 0;
                        desc.enable_mask = task_enable_mask;
                        desc.int_mask = task_interrupt_mask;
                        desc.int_clear = task_interrupt_clear;
                        desc.int_status = 0;
                        desc.regcfg_amount = vendor_task_words;
                        desc.regcfg_offset = 0;
                        desc.regcmd_addr = command_address;
                    }
                }
            }
            if (int rc = sync(command_buf, true))
                return rc;
            if (!use_rocket) {
                if (int rc = sync(task_buf, true))
                    return rc;
                cached_submit = {};
                cached_submit.flags = submit_flags;
                cached_submit.timeout = submit_timeout_ms;
                cached_submit.task_number = total;
                cached_submit.task_obj_addr = task_buf.object;
                cached_submit.iommu_domain_id = uint32_t(domain);
                cached_submit.core_mask = (1u << cores) - 1u;
                cached_submit.fence_fd = -1;
                // Three-core jobs use subcore slots 2-4; one- and two-core
                // jobs use slots 0-1, matching the vendor scheduler ABI.
                for (uint32_t core = 0; core < cores; ++core) {
                    uint32_t slot = (cores == 3 ? 2 : 0) + core;
                    cached_submit.subcore_task[slot].task_start = core * tiles;
                    cached_submit.subcore_task[slot].task_number = tiles;
                }
            }
            memcpy(cached_key, current_key, sizeof(current_key));
        }
        if (use_rocket) {
            input_handles[0] = command_buf.handle;
            input_handles[1] = input.handle;
            input_handles[2] = weight.handle;
            job.tasks = uintptr_t(cached_tasks);
            job.in_bo_handles = uintptr_t(input_handles);
            job.out_bo_handles = uintptr_t(&out_buf.handle);
            job.task_count = tiles;
            job.task_struct_size = sizeof(rocket_task);
            job.in_bo_handle_count = 3;
            job.out_bo_handle_count = 1;
            if (shared_vm)
                return 0;
            rocket_submit submit = {};
            submit.jobs = uintptr_t(&job);
            submit.job_count = 1;
            submit.job_struct_size = sizeof(job);
            if (int rc = drm_ioctl(fd, _IOW('d', 0x41, rocket_submit), &submit)) {
                submit_failed = true;
                return rc;
            }
            if (profile)
                ++submissions;
        } else {
            vendor_submit submit = cached_submit;
            if (int rc = drm_ioctl(fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
                submit_failed = true;
                return rc;
            }
            if (profile)
                ++submissions;
            if (!fast_cache_enabled || m == 1)
                if (int rc = sync(out_buf, false)) {
                    // The job was submitted, so the kernel may still own the BOs.
                    submit_failed = true;
                    return rc;
                }
        }
        return 0;
    }

    int finish_strip(uint32_t m, uint32_t n, uint32_t dst_stride, uint32_t n0, uint32_t tile, uint32_t tiles,
                     float *dst, bool accumulate, int32_t domain = 0, buffer *custom_out = nullptr) {
        auto &out_buf = custom_out ? *custom_out : output_for(domain);
        if (use_rocket && out_buf.device_owned) {
            if (int rc = sync(out_buf, false)) {
                submit_failed = true;
                return rc;
            }
        }
        const uint32_t np = align_up(n), strips = np / 16;
        auto *out = static_cast<float *>(out_buf.ptr);
        if (m == 1) {
            if (accumulate) {
                for (uint32_t j = 0; j < n; ++j)
                    dst[n0 + j] += out[j];
            } else
                memcpy(dst + n0, out, n * sizeof(float));
        } else {
            FAST_OMP(omp parallel for num_threads(transfer_threads) if(m * np >= parallel_output_elements))
            for (uint32_t idx = 0; idx < tiles * strips; ++idx) {
                uint32_t row = (idx / strips) * tile, rows = min_u32(tile, m - row),
                         strip = (idx % strips) * 16;
                if (strip >= n)
                    continue;
                auto *s = out + row * np;
                if (fast_cache_enabled && !use_rocket)
                    cache_range_sync(s + strip * rows, cache_line_bytes * rows, false);
                if (!accumulate && strip + 16 <= n) {
                    const auto *src = s + strip * rows;
                    auto *d = dst + size_t(row) * dst_stride + n0 + strip;
                    for (uint32_t i = 0; i < rows; ++i)
                        for (uint32_t j = 0; j < 4; ++j)
                            memcpy(d + size_t(i) * dst_stride + 4 * j, src + 4 * (i + j * rows), 16);
                    continue;
                }
                for (uint32_t i = 0; i < rows; ++i)
                    for (uint32_t p = strip; p < strip + 16 && p < n; p += 4) {
                        auto *d = dst + size_t(row + i) * dst_stride + n0 + p;
                        const auto *src_p = s + p * rows + i * 4;
                        if (accumulate) {
                            for (uint32_t j = 0; j < min_u32(4, n - p); ++j)
                                d[j] += src_p[j];
                        } else if (p + 4 <= n)
                            memcpy(d, src_p, 16);
                        else
                            memcpy(d, src_p, (n - p) * sizeof(float));
                    }
            }
        }
        return 0;
    }
};

struct fa_npu_worker {
    std::mutex mu{};
    std::condition_variable cv{};
    std::thread th{};
    std::function<int()> task{};
    int rc = 0;
    bool has_task = false;
    bool done = true;
    bool stop = false;

    void start_if_needed() {
        if (th.joinable())
            return;
        th = std::thread([this]() {
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk, [this]() { return has_task || stop; });
                if (stop && !has_task)
                    break;
                auto fn = std::move(task);
                has_task = false;
                lk.unlock();
                int r = fn();
                lk.lock();
                rc = r;
                done = true;
                cv.notify_one();
            }
        });
    }

    void dispatch(std::function<int()> fn) {
        start_if_needed();
        {
            std::lock_guard<std::mutex> lk(mu);
            task = std::move(fn);
            done = false;
            has_task = true;
        }
        cv.notify_one();
    }

    int wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this]() { return done; });
        return rc;
    }

    ~fa_npu_worker() {
        if (!th.joinable())
            return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        th.join();
    }
};

struct freerknpu_device : submit_context {
    bool sync_batch = false;
    unsigned long long sync_batches = 0, sync_fallbacks = 0;
    std::mutex lock{};
    size_t command_slots = 0;
    bool lock_per_submit = false, exclusive = false, failed = false;
    unsigned long long matmuls = 0;
    freerknpu_weight *weights = nullptr;
    // Each Rocket open has its own DRM scheduler entity and IOMMU address space.
    std::unique_ptr<submit_context[]> extra;
    fa_npu_worker fa_worker{};

    submit_context &lane(uint32_t i) {
        return i ? extra[i - 1] : static_cast<submit_context &>(*this);
    }

    uint32_t lanes(uint32_t n) const {
        return extra ? core_count(n) : 1;
    }

    int sync_inputs(uint32_t count, bool to_device, int32_t domain = 0) {
        if (shared_vm || count == 1) {
            auto &in_buf = input_for(domain);
            if (!to_device && (!use_rocket || submit_failed || !in_buf.device_owned))
                return 0;
            int rc = sync(in_buf, to_device);
            if (rc && !to_device)
                submit_failed = true;
            return rc;
        }
        int errors[3]{};
        FAST_OMP(omp parallel for num_threads(transfer_threads))
        for (uint32_t i = 0; i < count; ++i) {
            auto &ctx = lane(i);
            if (!to_device && (ctx.submit_failed || !ctx.input_buf.device_owned))
                continue;
            errors[i] = ctx.sync(ctx.input_buf, to_device);
            if (errors[i] && !to_device)
                ctx.submit_failed = true;
        }
        for (int rc : errors)
            if (rc)
                return rc;
        return 0;
    }

    void release_weight(freerknpu_weight *weight) {
        const uint32_t count = lanes(weight->n);
        if (weight->commands)
            command_slots += weight->strips.size();
        for (size_t i = 0; i < weight->strips.size(); ++i) {
            if (weight->commands)
                lane(i % count).release(weight->commands[i].buf);
            lane(i % count).release(weight->strips[i]);
        }
        if (weight->int8) {
            for (auto &vc : weight->vendor_i8) {
                if (vc.cmd.handle)
                    release(vc.cmd);
                if (vc.task.handle)
                    release(vc.task);
            }
            for (auto &vc : weight->vendor_i8_multi) {
                if (vc.cmd.handle)
                    release(vc.cmd);
                if (vc.task.handle)
                    release(vc.task);
            }
        }
        delete weight;
    }
};

struct shared_submit_guard {
    bool active = false;

    int acquire() {
        std::lock_guard<std::mutex> guard(vendor_session_lock);
        if (exclusive_sessions)
            return -EBUSY;
        ++shared_submits;
        active = true;
        return 0;
    }

    ~shared_submit_guard() {
        if (!active)
            return;
        try {
            std::lock_guard<std::mutex> guard(vendor_session_lock);
            --shared_submits;
        } catch (...) {
            // Keep exceptions inside the C ABI.
        }
    }
};

static uint32_t strip_count(uint32_t n) {
    return 1 + (n - 1) / max_strip_n;
}

static int run_batch(freerknpu_device *device, row_plan plan, uint32_t n, uint32_t k, uint32_t k0,
                     const uint16_t *a, const uint16_t *w, const freerknpu_weight *packed, float *c) {
    const uint32_t width = min_u32(max_slice_k, k - k0);
    const uint32_t kp = align_up(width);
    const uint32_t stride = device->lanes(n);
    const uint32_t copies = device->shared_vm ? 1 : stride;
    const int32_t domain = (!device->use_rocket && packed) ? packed->domain : 0;
    uint16_t *inputs[3];
    for (uint32_t i = 0; i < copies; ++i) {
        auto &ctx = device->lane(i);
        auto &in_buf = ctx.input_for(domain);
        if (int rc = ctx.prepare_write(in_buf, plan.rows * kp * 2, domain))
            return rc;
        inputs[i] = static_cast<uint16_t *>(in_buf.ptr);
    }
    if (int rc = device->pack_input(inputs, copies, plan.rows, width, kp, plan.tile, k, a + k0))
        return rc;
    const uint32_t count = strip_count(n);
    bool direct = device->sync_batch && packed && plan.rows == 1 && plan.tiles == 1;
    for (uint32_t s = 0; s < count; ++s) {
        const uint32_t n0 = s * max_strip_n;
        const uint32_t chunk = min_u32(max_strip_n, n - n0);
        const bool compact = packed && packed->decode_lanes;
        const uint32_t lanes = compact && plan.rows == 1 ? packed->decode_lanes : device->lanes(chunk);
        const uint32_t base = (k0 / max_slice_k * count + s) * stride;
        column_range columns[3];
        for (uint32_t i = 0; i < lanes; ++i) {
            auto &ctx = device->lane(i);
            columns[i] = split_columns(chunk, i, lanes);
            if (w) {
                const auto *src = w + size_t(n0 + columns[i].start) * k + k0;
                if (int rc = ctx.pack_weights(ctx.weight_buf, columns[i].width, width, k, src))
                    return rc;
            }
        }
        if (!direct && s == 0)
            if (int rc = device->sync_inputs(lanes, true, domain))
                return rc;
        rocket_job jobs[3]{};
        uint32_t queued = 0;
        int rc = 0;
        for (; queued < lanes; ++queued) {
            auto &ctx = device->lane(queued);
            const auto &input = device->shared_vm ? device->input_buf : ctx.input_for(domain);
            buffer weight = packed ? packed->strips[base + (compact ? 0 : queued)] : ctx.weight_buf;
            if (compact)
                weight.dma += columns[queued].start * kp * 2;
            const bool reuse = packed && packed->commands && plan.tiles * command_bytes <= max_cached_bytes;
            auto &cache = reuse ? packed->commands[base + queued] : ctx.commands;
            rc = ctx.submit_strip(plan.rows, columns[queued].width, kp, plan.tile, plan.tiles, input, weight,
                                  jobs[queued], cache, domain);
            if (rc)
                break;
        }
        if (device->shared_vm) {
            if (rc)
                return rc;
            rocket_submit submit{uintptr_t(jobs), lanes, sizeof(rocket_job),
                                 device->chained ? rocket_chain : 0};
            int err = 0;
            if (direct) {
                rocket_submit batch{uintptr_t(jobs), lanes, sizeof(rocket_job), rocket_sync_batch};
                err = drm_ioctl(device->fd, rocket_parallel, &batch);
                if (!err) {
                    if (device->profile)
                        ++device->sync_batches;
                    // The activation and all outputs are already CPU-owned.
                    for (uint32_t i = 0; i < lanes; ++i)
                        device->lane(i).output_buf.device_owned = false;
                } else if (err == -EAGAIN) {
                    if (device->profile)
                        ++device->sync_fallbacks;
                    // No DMA or launch occurred. Use normal ownership and
                    // scheduling for this and any remaining strips.
                    direct = false;
                    if (int result = device->sync_inputs(lanes, true))
                        return result;
                }
            }
            if (!direct)
                err = drm_ioctl(device->fd, rocket_parallel, &submit);
            if (err) {
                // A prefix may be in flight. Leave all handles to fd teardown.
                for (uint32_t i = 0; i < 3; ++i)
                    device->lane(i).submit_failed = true;
                return err;
            }
            if (device->profile)
                for (uint32_t i = 0; i < lanes; ++i)
                    ++device->lane(i).submissions;
        }
        // Drain earlier jobs even when a later submission or wait fails.
        for (uint32_t i = 0; i < queued; ++i) {
            int result = device->lane(i).finish_strip(plan.rows, columns[i].width, n, n0 + columns[i].start,
                                                      plan.tile, plan.tiles, c, k0 != 0, domain);
            if (!rc)
                rc = result;
        }
        if (rc)
            return rc;
    }
    return 0;
}

static int multiply(freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                    const uint16_t *w, const freerknpu_weight *packed, float *c) {
    if (!device || !a || !c || !freerknpu_supports_matmul(m, n, k))
        return -EINVAL;
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        // A shared device cannot submit while this process holds an exclusive
        // session; fail fast before packing weights.
        if (device->lock_per_submit) {
            std::lock_guard<std::mutex> session_guard(vendor_session_lock);
            if (exclusive_sessions)
                return -EBUSY;
        }
        shared_submit_guard submit_guard;
        if (device->lock_per_submit) {
            if (int rc = submit_guard.acquire())
                return rc;
            if (int rc = lock_fd(device->fd, LOCK_EX))
                return rc;
        }
        int rc = 0;
        for (uint32_t k0 = 0; k0 < k && !rc; k0 += max_slice_k) {
            const uint32_t kp = align_up(min_u32(max_slice_k, k - k0));
            for (uint32_t row = 0; row < m && !rc;) {
                const auto plan = plan_rows(m - row, kp);
                rc = run_batch(device, plan, n, k, k0, a + size_t(row) * k, w, packed, c + size_t(row) * n);
                row += plan.rows;
            }
        }
        int sync_rc = device->sync_inputs(device->lanes(n), false);
        if (sync_rc && rc >= 0)
            rc = sync_rc;
        if (device->lock_per_submit) {
            int unlock_rc = lock_fd(device->fd, LOCK_UN);
            if (!rc && unlock_rc)
                rc = unlock_rc;
        }
        device->failed = rc < 0;
        if (!rc && device->profile)
            ++device->matmuls;
        return rc == nonfinite_input ? -ERANGE : rc;
    } catch (...) {
        // std::mutex::lock can throw; keep it inside the C ABI.
        return -EIO;
    }
}

static bool node_driver_matches(const char *path, bool rocket, const char *wanted) {
    const char *name = strrchr(path, '/');
    if (!name)
        return false;
    char sysfs[128], target[256];
    int n =
        snprintf(sysfs, sizeof(sysfs), "/sys/class/%s/%s/device/driver", rocket ? "accel" : "drm", name + 1);
    if (n < 0 || n >= int(sizeof(sysfs)))
        return false;
    ssize_t len = readlink(sysfs, target, sizeof(target) - 1);
    if (len <= 0 || size_t(len) >= sizeof(target) - 1)
        return false;
    target[len] = '\0';
    return freerknpu_detail::driver_name_matches(target, wanted);
}

static int open_node(const char *drv, bool &use_rocket, bool &exclusive) {
    if (!drv)
        drv = getenv("FREERKNPU_DRIVER");
    bool auto_detect = !drv || !strcmp(drv, "auto");
    use_rocket = drv && !strcmp(drv, "rocket");
    exclusive = drv && !strcmp(drv, "rknpu-exclusive");
    bool supported_soc = false;
    if (!auto_detect && !use_rocket && !exclusive && strcmp(drv, "rknpu"))
        return -EINVAL;
    FILE *compatible_file = fopen("/proc/device-tree/compatible", "rb");
    char compatible[256] = {};
    size_t length = compatible_file ? fread(compatible, 1, sizeof(compatible) - 1, compatible_file) : 0;
    if (compatible_file)
        fclose(compatible_file);
    for (char *p = compatible; p < compatible + length; p += strlen(p) + 1)
        supported_soc |= !strcmp(p, "rockchip,rk3588") || !strcmp(p, "rockchip,rk3588s");
    int fd = -ENODEV;
    if (!supported_soc)
        return -ENODEV;
    for (int attempt = 0; attempt <= auto_detect && fd < 0; ++attempt)
        for (uint32_t i = 0; i < max_device_nodes && fd < 0; ++i) {
            bool try_rocket = use_rocket || attempt;
            char path[64], driver_name[32] = {};
            snprintf(path, sizeof(path), try_rocket ? "/dev/accel/accel%u" : "/dev/dri/card%u", i);
            int candidate;
            do {
                candidate = open(path, O_RDWR | O_CLOEXEC);
            } while (candidate < 0 && errno == EINTR);
            if (candidate < 0) {
                const int error = errno;
                // Attribute card-specific errors to the requested driver only.
                // An unrelated card must not mask ENODEV.
                bool matches = false;
                if (error != ENOENT && error != ENODEV)
                    matches = node_driver_matches(path, try_rocket, try_rocket ? "rocket" : "rknpu");
                const int reported = freerknpu_detail::candidate_error(error, matches);
                if (reported)
                    fd = reported;
                continue;
            }
            drm_version version = {};
            version.name = driver_name;
            version.name_len = sizeof(driver_name) - 1;
            if (!drm_ioctl(candidate, DRM_IOCTL_VERSION, &version) &&
                !strcasecmp(driver_name, try_rocket ? "rocket" : "rknpu")) {
                fd = candidate;
                use_rocket = try_rocket;
            } else
                close(candidate);
        }
    return fd;
}

// The adapter asks about every graph node, sometimes before opening the
// device. Cache the module capabilities, never the environment overrides.
static std::atomic<int> rocket_sync_available{-1};

static rocket_submit rocket_capabilities(int fd) {
    rocket_submit probe{};
    if (drm_ioctl(fd, rocket_parallel, &probe) || probe.reserved != rocket_parallel_v1)
        probe = {};
    rocket_sync_available = (probe.jobs & rocket_cap_output) && (probe.jobs & rocket_sync_batch);
    return probe;
}

static bool rocket_sync_enabled() {
    const char *cores = getenv("FREERKNPU_ROCKET_CORES");
    const char *shared = getenv("FREERKNPU_ROCKET_SHARED_VM");
    const char *output = getenv("FREERKNPU_ROCKET_READONLY_OUTPUT");
    return (!cores || !strcmp(cores, "3")) && (!shared || strcmp(shared, "0")) &&
           (!output || strcmp(output, "0"));
}

bool freerknpu_prefers_matmul(uint32_t m, uint32_t n, uint32_t k) {
    if (!freerknpu_supports_matmul(m, n, k))
        return false;
    if (m != 1)
        return true;
    const char *force = getenv("FREERKNPU_FORCE_MATMUL");
    if (force && !strcmp(force, "1"))
        return true;
    if (force && !strcmp(force, "cpu"))
        return false;
    const char *drv = getenv("FREERKNPU_DRIVER");
    if (!drv || !strcmp(drv, "auto")) {
        static const bool auto_rocket = [] {
            bool rocket, exclusive;
            int fd = open_node("auto", rocket, exclusive);
            if (fd < 0)
                return false;
            if (rocket)
                rocket_capabilities(fd);
            close(fd);
            return rocket;
        }();
        if (!auto_rocket)
            return true;
    } else if (strcmp(drv, "rocket"))
        return true;
    if (!rocket_sync_enabled())
        return false;
    if (rocket_sync_available < 0) {
        bool rocket, exclusive;
        int fd = open_node("rocket", rocket, exclusive);
        if (fd < 0)
            return false;
        rocket_capabilities(fd);
        close(fd);
    }
    return rocket_sync_available == 1;
}

int freerknpu_probe(void) {
    bool rocket, exclusive;
    int fd = open_node(nullptr, rocket, exclusive);
    if (fd < 0)
        return fd;
    close(fd);
    return 0;
}

int freerknpu_open(freerknpu_device **out, const char *drv) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    bool use_rocket, exclusive;
    int fd = open_node(drv, use_rocket, exclusive);
    if (fd < 0)
        return fd;
    auto *device = new (std::nothrow) freerknpu_device{};
    if (!device) {
        close(fd);
        return -ENOMEM;
    }
    if (exclusive) {
        try {
            std::lock_guard<std::mutex> guard(vendor_session_lock);
            if (exclusive_sessions || shared_submits) {
                delete device;
                close(fd);
                return -EWOULDBLOCK;
            }
            if (int rc = lock_fd(fd, LOCK_EX | LOCK_NB)) {
                delete device;
                close(fd);
                return rc;
            }
            ++exclusive_sessions;
        } catch (...) {
            delete device;
            close(fd);
            return -EIO;
        }
    }
    device->fd = fd;
    device->use_rocket = use_rocket;
    device->lock_per_submit = !use_rocket && !exclusive;
    device->exclusive = exclusive;
    const char *profile = getenv("FREERKNPU_PROFILE");
    device->profile = profile && !strcmp(profile, "1");
    const char *cores = getenv("FREERKNPU_ROCKET_CORES");
    if (use_rocket && (!cores || strcmp(cores, "1"))) {
        if (cores && strcmp(cores, "3")) {
            delete device;
            return -EINVAL;
        }
        device->extra.reset(new (std::nothrow) submit_context[2]{});
        if (!device->extra) {
            delete device;
            return -ENOMEM;
        }
        const char *shared = getenv("FREERKNPU_ROCKET_SHARED_VM");
        const auto probe = (!shared || strcmp(shared, "0")) ? rocket_capabilities(fd) : rocket_submit{};
        device->shared_vm = probe.reserved == rocket_parallel_v1;
        const char *chain = getenv("FREERKNPU_ROCKET_CHAIN");
        device->chained = device->shared_vm && (probe.jobs & rocket_chain) && (!chain || strcmp(chain, "0"));
        const char *output = getenv("FREERKNPU_ROCKET_READONLY_OUTPUT");
        device->readonly_output =
            device->shared_vm && (probe.jobs & rocket_cap_output) && (!output || strcmp(output, "0"));
        device->sync_batch = device->readonly_output && (probe.jobs & rocket_sync_batch);
        const char *cache = getenv("FREERKNPU_ROCKET_COMMAND_CACHE");
        if (device->shared_vm && (!cache || strcmp(cache, "0")))
            device->command_slots = max_cached_commands;
        if (device->profile)
            fprintf(stderr, "FreeRKNPU: rocket_shared_vm=%d chain=%d readonly_output=%d sync_batch=%d\n",
                    device->shared_vm, device->chained, device->readonly_output, device->sync_batch);
        for (uint32_t i = 1; i < 3; ++i) {
            auto &ctx = device->lane(i);
            ctx.shared_vm = ctx.borrowed_fd = device->shared_vm;
            ctx.chained = device->chained;
            ctx.readonly_output = device->readonly_output;
            ctx.use_rocket = true;
            ctx.fd = device->shared_vm ? fd : open_node("rocket", ctx.use_rocket, exclusive);
            if (ctx.fd < 0) {
                int rc = ctx.fd;
                delete device;
                return rc;
            }
            ctx.profile = device->profile;
        }
    }
    *out = device;
    return 0;
}

void freerknpu_close(freerknpu_device *device) {
    if (!device)
        return;
    // close must not run concurrently with calls that use the device, so the
    // weight list does not need the device lock here.
    while (device->weights) {
        freerknpu_weight *weight = device->weights;
        device->weights = weight->next;
        device->release_weight(weight);
    }
    if (device->extra) {
        if (device->profile && device->sync_batch)
            fprintf(stderr, "FreeRKNPU: rocket_sync_batches=%llu fallbacks=%llu\n", device->sync_batches,
                    device->sync_fallbacks);
        if (device->profile)
            fprintf(stderr, "FreeRKNPU: rocket_context_submissions=%llu,%llu,%llu\n", device->submissions,
                    device->lane(1).submissions, device->lane(2).submissions);
        device->submissions += device->lane(1).submissions + device->lane(2).submissions;
        device->lane(1).shutdown();
        device->lane(2).shutdown();
    }
    device->shutdown();
    if (device->exclusive) {
        try {
            std::lock_guard<std::mutex> guard(vendor_session_lock);
            --exclusive_sessions;
        } catch (...) {
            // Keep exceptions inside the C ABI.
        }
    }
    if (device->profile)
        fprintf(stderr, "FreeRKNPU: driver=%s matmuls=%llu submissions=%llu\n",
                device->use_rocket ? "rocket" : "rknpu", device->matmuls, device->submissions);
    delete device;
}

int freerknpu_matmul(freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const uint16_t *a,
                     const uint16_t *w, float *c) {
    return !w || !valid_k(k) || !valid_n(n, k) ? -EINVAL : multiply(device, m, n, k, a, w, nullptr, c);
}

int freerknpu_matmul_prepared(freerknpu_device *device, uint32_t m, const uint16_t *a,
                              const freerknpu_weight *w, float *c) {
    return !w || w->dev != device || w->int8 ? -EINVAL : multiply(device, m, w->n, w->k, a, nullptr, w, c);
}

int freerknpu_weight_prepare(freerknpu_device *device, uint32_t n, uint32_t k, const uint16_t *w,
                             freerknpu_weight **out) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    if (!device || !w || !valid_k(k) || !valid_n(n, k))
        return -EINVAL;
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        uint32_t num_strips = strip_count(n) * (1 + (k - 1) / max_slice_k);
        const uint32_t stride = device->lanes(n);
        std::vector<buffer> strips(num_strips * stride);
        std::unique_ptr<command_cache[]> commands;
        if (strips.size() <= device->command_slots)
            commands.reset(new (std::nothrow) command_cache[strips.size()]);
        uint64_t total_weight_bytes = 0;
        if (!device->use_rocket) {
            for (uint32_t s = 0; s < num_strips; ++s) {
                const uint32_t n0 = s % strip_count(n) * max_strip_n;
                const uint32_t k0 = s / strip_count(n) * max_slice_k;
                const uint32_t chunk = min_u32(max_strip_n, n - n0);
                const uint32_t width = min_u32(max_slice_k, k - k0);
                uint64_t bo_bytes = uint64_t(align_up(chunk)) * align_up(width) * 2;
                total_weight_bytes += (bo_bytes + page_bytes - 1) & ~uint64_t(page_bytes - 1);
            }
        }
        const int32_t domain = device->use_rocket ? 0 : device->pick_domain(total_weight_bytes);
        if (domain < 0)
            return -ENOMEM;
        auto *weight = new (std::nothrow)
            freerknpu_weight{device, std::move(strips), n, k, device->weights, std::move(commands)};
        if (!weight)
            return -ENOMEM;
        weight->domain = domain;
        if (weight->commands)
            device->command_slots -= weight->strips.size();
        // A single mapping lets short decode projections avoid extra scheduler
        // jobs. Prefill still splits at aligned column banks in the same BO.
        if (device->shared_vm && !device->sync_batch && num_strips == 1) {
            const auto elements = align_up(n) * align_up(k);
            if (elements <= 384 * 1024)
                weight->decode_lanes = min_u32(stride, elements <= 128 * 1024 ? 1 : 2);
        }
        for (uint32_t s = 0; s < num_strips; ++s) {
            const uint32_t n0 = s % strip_count(n) * max_strip_n;
            const uint32_t k0 = s / strip_count(n) * max_slice_k;
            const uint32_t chunk = min_u32(max_strip_n, n - n0);
            const uint32_t width = min_u32(max_slice_k, k - k0);
            const uint32_t lanes = weight->decode_lanes ? 1 : device->lanes(chunk);
            for (uint32_t i = 0; i < lanes; ++i) {
                const auto part = split_columns(chunk, i, lanes);
                const auto *src = w + size_t(n0 + part.start) * k + k0;
                if (int rc = device->lane(i).pack_weights(weight->strips[s * stride + i], part.width, width,
                                                          k, src, domain)) {
                    device->failed = rc < 0;
                    device->release_weight(weight);
                    return rc == nonfinite_input ? -ERANGE : rc;
                }
            }
        }
        *out = device->weights = weight;
        return 0;
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        // std::mutex::lock can throw; keep it inside the C ABI.
        return -EIO;
    }
}

void freerknpu_weight_free(freerknpu_device *device, freerknpu_weight *weight) {
    if (!device || !weight) {
        return;
    }
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        for (auto **p = &device->weights; *p; p = &(*p)->next)
            if (*p == weight) {
                *p = weight->next;
                device->release_weight(weight);
                return;
            }
    } catch (...) {
        // std::mutex::lock can throw; the device close path still frees the list.
    }
}

// --- INT8 W8A8 matmul ---

static constexpr uint32_t int8_max_slice_k = 2048;
static constexpr uint32_t int8_max_slices = 8;
static constexpr uint32_t int8_max_output_bytes = 32u << 20;

static uint32_t int8_slice_k(uint32_t k) {
    if (k == 2304u)
        return 1152u;
    if (k == 6400u)
        return 1280u;
    return int8_max_slice_k;
}

static uint32_t int8_padded_depth(uint32_t k) {
    switch (k) {
    case 576:
    case 768:
    case 896:
    case 1152:
    case 1280:
    case 2304:
        return k;
    default:
        return k <= 512 ? 512 : ((k + 511u) & ~511u);
    }
}

static bool pick_int8_sdk_hw(uint32_t m, uint32_t kp, uint32_t &h, uint32_t &w, uint32_t &db) {
    if (m < 8 || (m & 3u) != 0 || uint64_t(m) * kp > 262144u)
        return false;
    db = (m * kp + 32767u) / 32768u;
    if (db < 1 || db > 8)
        return false;
    for (uint32_t cand_h : {1u, 2u, 4u, 8u}) {
        if (m % cand_h == 0) {
            uint32_t cand_w = m / cand_h;
            if (cand_w >= 8 && uint64_t(cand_w) * kp <= 131072u && (cand_w * kp) % 64u == 0) {
                h = cand_h;
                w = cand_w;
                return true;
            }
        }
    }
    return false;
}

static bool emit_int8_task(uint64_t *dst, uint32_t m, uint32_t n, uint32_t k, uint32_t a, uint32_t wt,
                           uint32_t c, uint32_t next, bool rocket, bool sdk, uint32_t sh, uint32_t sw,
                           uint32_t sdb, bool data_reuse) {
    uint32_t word_count = 0;
    bool overflow = false;
    if (!m || !n || n % cna_weight_bank || n > (m == 1 ? 8160u : 4096u) || k < 512 || k > int8_max_slice_k ||
        k % 64u)
        return false;

    uint32_t grains = 0, cbuf0 = 0;
    if (sdk) {
        const uint32_t max_lines = (sdb * 32768u) / (sw * k);
        grains = 16u * min_u32(sh + 1u, std::max(2u, max_lines));
        cbuf0 = (((cna_bank_limit - sdb) << 4) | sdb) | (data_reuse ? (1u << 12) : 0u);
    } else {
        const uint32_t cap = 1u << (31 - __builtin_clz(131072u / k));
        const uint32_t grp = (k + 511u) / 512u;
        const int32_t raw_banks =
            177 - 15 * int32_t(grp - 1u) - 15 * int32_t(grp) * int32_t((m + 63u) / 64u - 1u);
        cbuf0 = raw_banks > 0x1b ? uint32_t(raw_banks) : 0x1bu;
        if (m == 1 && (k == 3584 || k == 4096) && (n >= 512 || n == 320 || n == 352))
            cbuf0 = 0xb1;
        grains = 16u * min_u32(m + 1u, cap);
    }
    const uint32_t shp = sdk ? ((sw << 16) | sh) : ((1u << 16) | m);
    const uint32_t ext = sdk ? (((sh - 1u) << 16) | (sw - 1u)) : ((m - 1u) << 16);
    const uint32_t u = 1u << 16;

    auto write_command = [&](uint64_t type, uint32_t address, uint32_t value = 0) {
        if (word_count >= command_words) {
            overflow = true;
            return;
        }
        dst[word_count++] = (type << 48) | (uint64_t(value) << 16) | address;
    };

    const struct {
        uint32_t address;
        std::initializer_list<uint32_t> values;
        uint32_t zero_words = 0;
    } program[] = {
        {npu::cna_cbuf_con0, {cbuf0}},
        {npu::cna_control_1104, {0}},
        {npu::cna_control_1100, {0}},
        {npu::cna_conv_con1, {1u << 29}},
        {npu::dpu_s_pointer, {0xe}},
        {npu::cna_conv_con1, {1u << 29, grains, 9}},
        {npu::cna_data_size0, {shp, ((k - 1u) << 16) | k, sdk ? sw : 1u, m, k * n, k, 0x01010000u | n}},
        {npu::cna_cbuf_con0, {cbuf0, sdk ? (sw * k / 64u) : ((k + 63u) / 64u)}},
        {npu::cna_cvt_con0, {11, u, u, u, u}, 3},
        {npu::cna_feature_data_addr,
         {a, 0, 0x000f000fu, sdk ? sw : (k / 16u), sdk ? (sw * (sh - 1u)) : 0u, shp, k}},
        {npu::cna_control_1100, {}, 2},
        {npu::cna_dcomp_addr0, {wt}},
        {npu::cna_control_1140, {}, 18},
        {npu::core_misc_cfg, {1, ext, n - 1u, 0}},
        {npu::core_reserved_3030, {0}},
        {npu::dpu_feature_mode_cfg, {0x1e4, 0x80000000u, 0}},
        {npu::dpu_dst_base_addr, {c, sdk ? (m * 16u) : 16u}},
        {npu::dpu_data_cube_width,
         {sdk ? (sw - 1u) : 0u, sdk ? (sh - 1u) : (m - 1u),
          sdk ? 0u : (((n / 4u - 1u) << 16) | (n / 4u - 1u)), ((n - 1u) << 16) | (n - 1u)}},
        {npu::dpu_bs_cfg, {0x53, 0, 0, 0, 0x7fc, 0, n - 1u, ext, 0x53}, 3},
        {npu::dpu_ew_cfg, {0x383, 0, 1, 0, 0, 1, 0}},
        {npu::dpu_reserved_4090, {}, 8},
        {npu::dpu_surface_add, {sdk ? (m * 128u) : 0x80u, 0}},
        {npu::dpu_lut_access_cfg, {}, 12},
    };

    for (auto [address, values, zero_words] : program) {
        uint64_t type = address < npu::core_misc_cfg   ? npu::cna_command
                        : address < npu::dpu_s_pointer ? npu::core_command
                                                       : npu::dpu_command;
        for (auto value : values) {
            write_command(type, address, value);
            address += 4;
        }
        for (uint32_t i = 0; i < zero_words; ++i)
            write_command(type, address + 4 * i);
    }

    write_command(next || rocket ? 0x101 : 1, next || rocket ? 0x10 : 0, next);
    write_command(0x101, 0x14, next ? 55 : 0);
    write_command(0x41, 0);
    write_command(0x81, 8, 0xd);
    return !overflow && word_count == command_words;
}

static bool row_amax_finite(const float *x, uint32_t k, float &amax) {
    uint32_t i = 0;
    float best = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0);
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= k; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask));
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
    }
    if (vmaxvq_u32(bad))
        return false;
    best = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
    for (; i < k; ++i) {
        if (!std::isfinite(x[i]))
            return false;
        float a = std::fabs(x[i]);
        if (a > best)
            best = a;
    }
    amax = best;
    return true;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline int8x16_t pack_s32x16_to_s8x16(int32x4_t q0, int32x4_t q1, int32x4_t q2, int32x4_t q3) {
    int16x8_t lo = vqmovn_high_s32(vqmovn_s32(q0), q1);
    int16x8_t hi = vqmovn_high_s32(vqmovn_s32(q2), q3);
    return vmaxq_s8(vqmovn_high_s16(vqmovn_s16(lo), hi), vdupq_n_s8(-127));
}
#endif

static void quantize_row_1d(const float *x, uint32_t kl, uint32_t kp, float inv, int8_t *dst) {
    uint32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 16 <= kl; i += 16) {
        vst1q_s8(dst + i, pack_s32x16_to_s8x16(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv)),
                                               vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv)),
                                               vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv)),
                                               vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv))));
    }
#endif
    for (; i < kl; ++i)
        dst[i] = int8_t(std::max(-127.0f, std::min(127.0f, std::nearbyintf(x[i] * inv))));
    if (kp > kl)
        memset(dst + kl, 0, kp - kl);
}

static void quantize_4rows_sdk(const float *const xr[4], const float inv[4], uint32_t kl, uint32_t kp,
                               uint32_t mr, uint32_t rb, int8_t *tile, bool flush) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vs[4] = {vdupq_n_f32(inv[0]), vdupq_n_f32(inv[1]), vdupq_n_f32(inv[2]),
                               vdupq_n_f32(inv[3])};
#endif
    for (uint32_t c = 0; c < kp; c += 16) {
        int8_t *dst64 = tile + (size_t(c >> 4) * mr + rb) * 16;
        if (c + 16 <= kl) {
            for (uint32_t l = 0; l < 4; ++l) {
                const float *xk = xr[l] + c;
#if defined(__aarch64__) && defined(__ARM_NEON)
                vst1q_s8(dst64 + l * 16,
                         pack_s32x16_to_s8x16(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk), vs[l])),
                                              vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk + 4), vs[l])),
                                              vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk + 8), vs[l])),
                                              vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk + 12), vs[l]))));
#else
                for (uint32_t j = 0; j < 16; ++j)
                    dst64[l * 16 + j] =
                        int8_t(std::max(-127.0f, std::min(127.0f, std::nearbyintf(xk[j] * inv[l]))));
#endif
            }
        } else if (c < kl) {
            const uint32_t rem = kl - c;
            for (uint32_t l = 0; l < 4; ++l) {
                const float *xk = xr[l] + c;
                int8_t *d16 = dst64 + l * 16;
                for (uint32_t j = 0; j < rem; ++j)
                    d16[j] = int8_t(std::max(-127.0f, std::min(127.0f, std::nearbyintf(xk[j] * inv[l]))));
                memset(d16 + rem, 0, 16 - rem);
            }
        } else {
            memset(dst64, 0, 64);
        }
        if (flush)
            cache_line_sync(dst64, true);
    }
}

static void dequant_row_1d(const int32_t *const srcs[], uint32_t nk, const float sa[], const float *ws,
                           float *dst, uint32_t cols, bool acc) {
    uint32_t j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nk == 1) {
        const int32_t *s0 = srcs[0];
        const float32x4_t vsa = vdupq_n_f32(sa[0]);
        for (; j + 16 <= cols; j += 16) {
            for (uint32_t o = 0; o < 16; o += 4) {
                float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j + o)), vsa);
                if (ws)
                    v = vmulq_f32(v, vld1q_f32(ws + j + o));
                if (acc)
                    v = vaddq_f32(v, vld1q_f32(dst + j + o));
                vst1q_f32(dst + j + o, v);
            }
        }
        for (; j + 4 <= cols; j += 4) {
            float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j)), vsa);
            if (ws)
                v = vmulq_f32(v, vld1q_f32(ws + j));
            if (acc)
                v = vaddq_f32(v, vld1q_f32(dst + j));
            vst1q_f32(dst + j, v);
        }
    } else {
        float32x4_t vsa[int8_max_slices];
        for (uint32_t ki = 0; ki < nk; ++ki)
            vsa[ki] = vdupq_n_f32(sa[ki]);
        for (; j + 4 <= cols; j += 4) {
            float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] + j)), vsa[0]);
            for (uint32_t ki = 1; ki < nk; ++ki)
                v = vfmaq_f32(v, vcvtq_f32_s32(vld1q_s32(srcs[ki] + j)), vsa[ki]);
            if (ws)
                v = vmulq_f32(v, vld1q_f32(ws + j));
            if (acc)
                v = vaddq_f32(v, vld1q_f32(dst + j));
            vst1q_f32(dst + j, v);
        }
    }
#endif
    for (; j < cols; ++j) {
        float v = 0.0f;
        for (uint32_t ki = 0; ki < nk; ++ki)
            v += float(srcs[ki][j]) * sa[ki];
        if (ws)
            v *= ws[j];
        dst[j] = acc ? dst[j] + v : v;
    }
}

static void dequant_4rows_sdk(const int32_t *const srcs[], uint32_t nk, const float sa[int8_max_slices][4],
                              const float *ws, float *const drow[4], uint32_t mr, uint32_t rb, uint32_t cols,
                              bool acc) {
    uint32_t c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const size_t step = size_t(mr) * 4;
    const float32x4_t vsa00 = vdupq_n_f32(sa[0][0]), vsa01 = vdupq_n_f32(sa[0][1]);
    const float32x4_t vsa02 = vdupq_n_f32(sa[0][2]), vsa03 = vdupq_n_f32(sa[0][3]);
    for (; c + 4 <= cols; c += 4) {
        const size_t blk_off = (size_t(c >> 2) * mr + rb) * 4;
        const int32_t *s0 = srcs[0] + blk_off;
        __builtin_prefetch(s0 + step * 4, 0, 0);
        float32x4_t a0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 0)), vsa00);
        float32x4_t a1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 4)), vsa01);
        float32x4_t a2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 8)), vsa02);
        float32x4_t a3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 12)), vsa03);
        for (uint32_t ki = 1; ki < nk; ++ki) {
            const int32_t *sk = srcs[ki] + blk_off;
            __builtin_prefetch(sk + step * 4, 0, 0);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vld1q_s32(sk + 0)), vdupq_n_f32(sa[ki][0]));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vld1q_s32(sk + 4)), vdupq_n_f32(sa[ki][1]));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vld1q_s32(sk + 8)), vdupq_n_f32(sa[ki][2]));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vld1q_s32(sk + 12)), vdupq_n_f32(sa[ki][3]));
        }
        if (ws) {
            const float32x4_t vw = vld1q_f32(ws + c);
            a0 = vmulq_f32(a0, vw);
            a1 = vmulq_f32(a1, vw);
            a2 = vmulq_f32(a2, vw);
            a3 = vmulq_f32(a3, vw);
        }
        if (acc) {
            a0 = vaddq_f32(a0, vld1q_f32(drow[0] + c));
            a1 = vaddq_f32(a1, vld1q_f32(drow[1] + c));
            a2 = vaddq_f32(a2, vld1q_f32(drow[2] + c));
            a3 = vaddq_f32(a3, vld1q_f32(drow[3] + c));
        }
        vst1q_f32(drow[0] + c, a0);
        vst1q_f32(drow[1] + c, a1);
        vst1q_f32(drow[2] + c, a2);
        vst1q_f32(drow[3] + c, a3);
    }
#endif
    for (; c < cols; ++c) {
        const size_t off_el = (size_t(c >> 2) * mr + rb) * 4 + (c & 3u);
        for (uint32_t l = 0; l < 4; ++l) {
            float v = 0.0f;
            for (uint32_t ki = 0; ki < nk; ++ki)
                v += float(srcs[ki][off_el + size_t(l) * 4]) * sa[ki][l];
            if (ws)
                v *= ws[c];
            drow[l][c] = acc ? drow[l][c] + v : v;
        }
    }
}

static int pack_weights_i8(submit_context &ctx, buffer &buf, uint32_t n, uint32_t kl, uint32_t kp,
                           uint32_t stride, const int8_t *src, int32_t domain = 0) {
    const uint32_t np = align_up(n);
    const uint64_t total_bytes = uint64_t(np) * kp;
    if (total_bytes > UINT32_MAX - page_bytes)
        return -EOVERFLOW;
    if (int rc = ctx.prepare_write(buf, uint32_t(total_bytes), domain))
        return rc;
    auto *dst = static_cast<int8_t *>(buf.ptr);
    const uint32_t nblocks = np >> 5;
    const uint32_t kblocks = kp >> 5;
    [[maybe_unused]] const bool parallel = total_bytes >= parallel_pack_elements;
    FAST_OMP(omp parallel num_threads(transfer_threads) if (parallel)) {
        FAST_OMP(omp for)
        for (uint32_t nb = 0; nb < nblocks; ++nb) {
            for (uint32_t kb = 0; kb < kblocks; ++kb) {
                int8_t *tile = dst + (size_t(nb) * kblocks + kb) * 1024;
                const uint32_t k0 = kb << 5;
                for (uint32_t nn = 0; nn < 32; ++nn) {
                    const uint32_t row = (nb << 5) + nn;
                    int8_t *d32 = tile + size_t(nn) * 32;
                    if (row < n && k0 + 32 <= kl) {
                        memcpy(d32, src + size_t(row) * stride + k0, 32);
                    } else if (row < n && k0 < kl) {
                        const uint32_t av = kl - k0;
                        memcpy(d32, src + size_t(row) * stride + k0, av);
                        memset(d32 + av, 0, 32 - av);
                    } else {
                        memset(d32, 0, 32);
                    }
                }
                if (!ctx.use_rocket && fast_cache_enabled) {
                    for (uint32_t off = 0; off < 1024; off += cache_line_bytes)
                        cache_line_sync(tile + off, true);
                }
            }
        }
        if (!ctx.use_rocket && fast_cache_enabled)
            CACHE_SYNC();
    }
    if (ctx.use_rocket || !fast_cache_enabled)
        return ctx.sync(buf, true);
    return 0;
}

static uint32_t int8_bo_strip_n(bool use_rocket, uint32_t k) {
    if (use_rocket)
        return 12288u;
    const uint32_t sk = int8_slice_k(k);
    const uint32_t max_kp = k > sk ? sk : int8_padded_depth(k);
    const uint32_t units = (512u << 20) / (24384u * max_kp);
    return std::max(1u, units) * 24384u;
}

struct i8_ktile {
    uint32_t k_off, k_len, k_pad;
    size_t a_off;
};

static int quantize_i8_vendor_input(freerknpu_device *device, buffer &in_buf, int32_t domain,
                                    uint32_t m_batch, uint32_t k, const float *a_batch,
                                    const i8_ktile ktiles[int8_max_slices], uint32_t nk, uint32_t max_kp,
                                    uint32_t max_m, size_t a_total, bool use_sdk, float *scales_a) {
    if (int rc = device->prepare_write(in_buf, uint32_t(a_total), domain))
        return rc;
    auto *a_base = static_cast<int8_t *>(in_buf.ptr);
    int bad = 0;
    const bool inline_clean = fast_cache_enabled;

    if (use_sdk) {
        const uint32_t n_blk = m_batch / 4u;
        FAST_OMP(omp parallel num_threads(transfer_threads)
                     reduction(| : bad) if (n_blk > 1 && m_batch * max_kp >= 16384u)) {
            FAST_OMP(omp for)
            for (uint32_t blk = 0; blk < n_blk; ++blk) {
                const uint32_t r_abs = blk * 4u;
                const uint32_t ri = r_abs / max_m, r0 = ri * max_m;
                const uint32_t mr = min_u32(max_m, m_batch - r0), rb = r_abs - r0;
                for (uint32_t ki = 0; ki < nk; ++ki) {
                    const auto &kt = ktiles[ki];
                    const float *xr[4];
                    float inv[4];
                    bool ok = true;
                    for (uint32_t l = 0; l < 4; ++l) {
                        xr[l] = a_batch + size_t(r_abs + l) * k + kt.k_off;
                        float amax = 0.0f;
                        if (!row_amax_finite(xr[l], kt.k_len, amax)) {
                            ok = false;
                            break;
                        }
                        float sc = amax / 127.0f;
                        if (sc > 1e-30f) {
                            scales_a[size_t(ki) * m_batch + r_abs + l] = sc;
                            inv[l] = 1.0f / sc;
                        } else {
                            scales_a[size_t(ki) * m_batch + r_abs + l] = 0.0f;
                            inv[l] = 0.0f;
                        }
                    }
                    if (!ok) {
                        bad = 1;
                        continue;
                    }
                    int8_t *tile = a_base + kt.a_off + size_t(r0) * kt.k_pad;
                    quantize_4rows_sdk(xr, inv, kt.k_len, kt.k_pad, mr, rb, tile, inline_clean);
                }
            }
            if (inline_clean)
                CACHE_SYNC();
        }
    } else {
        FAST_OMP(omp parallel num_threads(transfer_threads)
                     reduction(| : bad) if (m_batch > 1 && m_batch * max_kp >= 16384u)) {
            FAST_OMP(omp for)
            for (uint32_t r = 0; r < m_batch; ++r) {
                for (uint32_t ki = 0; ki < nk; ++ki) {
                    const auto &kt = ktiles[ki];
                    const float *xr = a_batch + size_t(r) * k + kt.k_off;
                    float amax = 0.0f;
                    if (!row_amax_finite(xr, kt.k_len, amax)) {
                        bad = 1;
                        continue;
                    }
                    float sc = amax / 127.0f;
                    float inv = sc > 1e-30f ? 1.0f / sc : 0.0f;
                    scales_a[size_t(ki) * m_batch + r] = sc > 1e-30f ? sc : 0.0f;
                    int8_t *dst_row = a_base + kt.a_off + size_t(r) * kt.k_pad;
                    quantize_row_1d(xr, kt.k_len, kt.k_pad, inv, dst_row);
                    if (inline_clean) {
                        for (uint32_t off = 0; off < kt.k_pad; off += cache_line_bytes)
                            cache_line_sync(dst_row + off, true);
                    }
                }
            }
            if (inline_clean)
                CACHE_SYNC();
        }
    }
    if (bad)
        return nonfinite_input;
    if (!inline_clean)
        return device->sync(in_buf, true);
    return 0;
}

static void dequant_i8_vendor_sdk_blk(const int32_t *c_out, const i8_part_slice *slices, size_t slices_per_rk,
                                      uint32_t ki_beg, uint32_t ki_cnt, uint32_t m_batch, uint32_t max_m,
                                      uint32_t blk, bool inline_inval, const float *scales_a,
                                      const float *ws_chunk, float *c_batch, uint32_t n_stride,
                                      uint32_t col_base, uint32_t chunk_n, bool acc) {
    const uint32_t r_abs = blk * 4u;
    const uint32_t ri = r_abs / max_m, r0 = ri * max_m;
    const uint32_t mr = min_u32(max_m, m_batch - r0), rb = r_abs - r0;
    const size_t base_s = size_t(ri) * ki_cnt * slices_per_rk;
    if (inline_inval) {
        for (size_t pi = 0; pi < slices_per_rk; ++pi) {
            const auto &ps0 = slices[base_s + pi];
            if (ps0.col_off >= chunk_n)
                continue;
            const uint32_t groups = (min_u32(ps0.width, chunk_n - ps0.col_off) + 3u) >> 2;
            for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki) {
                const int32_t *base = c_out + slices[base_s + local_ki * slices_per_rk + pi].c_off;
                for (uint32_t g = 0; g < groups; ++g)
                    cache_line_sync(const_cast<int32_t *>(base + (size_t(g) * mr + rb) * 4), false);
            }
        }
        CACHE_SYNC();
    }
    float sa[int8_max_slices][4];
    for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
        for (uint32_t l = 0; l < 4; ++l)
            sa[local_ki][l] = scales_a[size_t(ki_beg + local_ki) * m_batch + r_abs + l];
    float *drow[4];
    for (uint32_t l = 0; l < 4; ++l)
        drow[l] = c_batch + size_t(r_abs + l) * n_stride + col_base;
    const int32_t *srcs[int8_max_slices];
    for (size_t pi = 0; pi < slices_per_rk; ++pi) {
        const auto &ps0 = slices[base_s + pi];
        if (ps0.col_off >= chunk_n)
            continue;
        const uint32_t cols = min_u32(ps0.width, chunk_n - ps0.col_off);
        for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
            srcs[local_ki] = c_out + slices[base_s + local_ki * slices_per_rk + pi].c_off;
        float *drow_c[4] = {drow[0] + ps0.col_off, drow[1] + ps0.col_off, drow[2] + ps0.col_off,
                            drow[3] + ps0.col_off};
        dequant_4rows_sdk(srcs, ki_cnt, sa, ws_chunk ? ws_chunk + ps0.col_off : nullptr, drow_c, mr, rb, cols,
                          acc);
    }
}

static void dequant_i8_vendor_item(const int32_t *c_out, const i8_part_slice *slices, size_t slices_per_rk,
                                   uint32_t ki_beg, uint32_t ki_cnt, uint32_t m_batch, uint32_t max_m,
                                   bool use_sdk, bool inline_inval, const float *scales_a,
                                   const float *ws_chunk, float *c_batch, uint32_t n_stride,
                                   uint32_t col_base, uint32_t chunk_n, bool acc) {
    if (use_sdk) {
        const uint32_t n_blk = m_batch / 4u;
        FAST_OMP(omp parallel for num_threads(transfer_threads) if (n_blk > 1 && size_t(m_batch) * chunk_n >= 16384u))
        for (uint32_t blk = 0; blk < n_blk; ++blk) {
            dequant_i8_vendor_sdk_blk(c_out, slices, slices_per_rk, ki_beg, ki_cnt, m_batch, max_m, blk,
                                      inline_inval, scales_a, ws_chunk, c_batch, n_stride, col_base, chunk_n,
                                      acc);
        }
    } else if (m_batch == 1) {
        float sa[int8_max_slices];
        for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
            sa[local_ki] = scales_a[size_t(ki_beg + local_ki) * m_batch];
        float *drow = c_batch + col_base;
        FAST_OMP(omp parallel for num_threads(transfer_threads) if (chunk_n >= 16384u && slices_per_rk > 1))
        for (size_t pi = 0; pi < slices_per_rk; ++pi) {
            const auto &ps0 = slices[pi];
            if (ps0.col_off >= chunk_n)
                continue;
            const uint32_t cols = min_u32(ps0.width, chunk_n - ps0.col_off);
            const int32_t *srcs[int8_max_slices];
            for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
                srcs[local_ki] = c_out + slices[local_ki * slices_per_rk + pi].c_off;
            if (inline_inval) {
                const uint32_t bytes =
                    ((cols * uint32_t(sizeof(int32_t)) + cache_line_bytes - 1u) & ~(cache_line_bytes - 1u));
                for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
                    for (uint32_t off = 0; off < bytes; off += cache_line_bytes)
                        cache_line_sync(
                            const_cast<char *>(reinterpret_cast<const char *>(srcs[local_ki]) + off), false);
                CACHE_SYNC();
            }
            dequant_row_1d(srcs, ki_cnt, sa, ws_chunk ? ws_chunk + ps0.col_off : nullptr, drow + ps0.col_off,
                           cols, acc);
        }
    } else {
        FAST_OMP(omp parallel for num_threads(transfer_threads) if (m_batch > 1 && size_t(m_batch) * chunk_n >= 16384u))
        for (uint32_t r_abs = 0; r_abs < m_batch; ++r_abs) {
            const uint32_t ri = r_abs / max_m, r = r_abs % max_m;
            float sa[int8_max_slices];
            for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki)
                sa[local_ki] = scales_a[size_t(ki_beg + local_ki) * m_batch + r_abs];
            float *drow = c_batch + size_t(r_abs) * n_stride + col_base;
            const int32_t *srcs[int8_max_slices];
            const size_t base_s = size_t(ri) * ki_cnt * slices_per_rk;
            for (size_t pi = 0; pi < slices_per_rk; ++pi) {
                const auto &ps0 = slices[base_s + pi];
                if (ps0.col_off >= chunk_n)
                    continue;
                const uint32_t cols = min_u32(ps0.width, chunk_n - ps0.col_off);
                for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki) {
                    const auto &psk = slices[base_s + local_ki * slices_per_rk + pi];
                    srcs[local_ki] = c_out + psk.c_off + size_t(r) * psk.width;
                }
                dequant_row_1d(srcs, ki_cnt, sa, ws_chunk ? ws_chunk + ps0.col_off : nullptr,
                               drow + ps0.col_off, cols, acc);
            }
        }
    }
}

static int run_i8_vendor(freerknpu_device *device, uint32_t m_batch, uint32_t n, uint32_t k,
                         const float *a_batch, const int8_t *w, const freerknpu_weight *packed,
                         const float *w_scale, float *c_batch) {
    const uint32_t sk = int8_slice_k(k);
    const uint32_t nk = 1u + (k - 1u) / sk;
    i8_ktile ktiles[int8_max_slices]{};
    uint32_t max_kp = 0;
    size_t a_total = 0;
    for (uint32_t ki = 0; ki < nk; ++ki) {
        const uint32_t k0 = ki * sk;
        const uint32_t kl = min_u32(sk, k - k0);
        const uint32_t kp = int8_padded_depth(kl);
        ktiles[ki] = {k0, kl, kp, a_total};
        max_kp = std::max(max_kp, kp);
        a_total += ((size_t(m_batch) * kp + 63u) & ~size_t(63u));
    }
    if (a_total > UINT32_MAX - page_bytes)
        return -EOVERFLOW;

    const uint32_t max_m = max_kp <= 2048u ? 128u : 64u;
    const uint32_t n_rtiles = (m_batch + max_m - 1u) / max_m;
    bool use_sdk = true;
    for (uint32_t ri = 0; ri < n_rtiles && use_sdk; ++ri) {
        const uint32_t mr = min_u32(max_m, m_batch - ri * max_m);
        for (uint32_t ki = 0; ki < nk; ++ki) {
            uint32_t sh, sw, sdb;
            if (!pick_int8_sdk_hw(mr, ktiles[ki].k_pad, sh, sw, sdb)) {
                use_sdk = false;
                break;
            }
        }
    }

    const int32_t domain = packed ? packed->domain : 0;
    buffer &in_buf = device->input_for(domain);
    buffer &out_buf = device->output_for(domain);

    float scales_stack[512];
    std::vector<float> scales_heap;
    float *scales_a = scales_stack;
    if (size_t(nk) * m_batch > 512u) {
        scales_heap.resize(size_t(nk) * m_batch);
        scales_a = scales_heap.data();
    }
    if (int rc = quantize_i8_vendor_input(device, in_buf, domain, m_batch, k, a_batch, ktiles, nk, max_kp,
                                          max_m, a_total, use_sdk, scales_a))
        return rc;

    const uint32_t bo_strip_n = packed ? packed->i8_strip_n : int8_bo_strip_n(false, k);
    const uint32_t n_bo_strips = 1u + (n - 1u) / bo_strip_n;
    const uint32_t max_nt = m_batch == 1 ? 24384u : 12288u;
    const uint32_t max_chunk_by_out =
        std::max(max_nt, uint32_t(int8_max_output_bytes / (size_t(nk) * m_batch * sizeof(int32_t))) & ~31u);

    for (uint32_t bs = 0; bs < n_bo_strips; ++bs) {
        const uint32_t bo_n0 = bs * bo_strip_n;
        const uint32_t bo_n = min_u32(bo_strip_n, n - bo_n0);
        for (uint32_t ch_off = 0; ch_off < bo_n;) {
            const uint32_t chunk_n = min_u32(bo_n - ch_off, packed ? max_chunk_by_out : max_nt);
            const uint32_t chunk_np = align_up(chunk_n);
            const uint32_t cores = core_count(chunk_np);

            const uint32_t k_passes = packed ? 1u : nk;
            for (uint32_t kp_idx = 0; kp_idx < k_passes; ++kp_idx) {
                const uint32_t ki_beg = packed ? 0u : kp_idx;
                const uint32_t ki_cnt = packed ? nk : 1u;
                uint32_t w_dma[int8_max_slices]{};
                if (packed) {
                    for (uint32_t ki = 0; ki < nk; ++ki)
                        w_dma[ki] = packed->strips[ki * n_bo_strips + bs].dma + ch_off * ktiles[ki].k_pad;
                } else {
                    const auto &kt = ktiles[ki_beg];
                    if (int rc = pack_weights_i8(*device, device->weight_buf, chunk_n, kt.k_len, kt.k_pad, k,
                                                 w + size_t(bo_n0 + ch_off) * k + kt.k_off))
                        return rc;
                    w_dma[0] = device->weight_buf.dma;
                }

                const uint64_t out_bytes = uint64_t(ki_cnt) * m_batch * chunk_np * sizeof(int32_t);
                if (out_bytes > UINT32_MAX - page_bytes)
                    return -EOVERFLOW;
                if (int rc = device->reserve(out_buf, uint32_t(out_bytes), false, domain))
                    return rc;
                if (int rc = device->sync(out_buf, true))
                    return rc;

                const bool can_cache = packed && n_bo_strips == 1 && ch_off == 0 && chunk_n == bo_n;
                vendor_i8_cache *vc = can_cache ? &packed->vendor_i8[m_batch == 1 ? 0 : 1] : nullptr;
                const uint32_t cur_key[8] = {m_batch,     bo_n0 + ch_off, chunk_n, in_buf.dma,
                                             out_buf.dma, w_dma[0],       0,       0};
                const bool cache_hit =
                    vc && vc->cmd.handle && vc->task.handle && memcmp(vc->key, cur_key, sizeof(cur_key)) == 0;

                std::vector<i8_part_slice> tmp_slices;
                const i8_part_slice *slices_ptr = nullptr;
                size_t slices_per_rk = 0;
                vendor_submit submit{};

                if (cache_hit) {
                    submit = vc->submit;
                    slices_ptr = vc->slices.data();
                    slices_per_rk = vc->slices_per_rk[0];
                } else {
                    column_range ctiles[64];
                    uint32_t n_ctiles = 0;
                    for (uint32_t c0 = 0; c0 < chunk_np;) {
                        if (n_ctiles >= 64u)
                            return -EOVERFLOW;
                        uint32_t cw = min_u32(max_nt, chunk_np - c0);
                        if (cores == 3 && chunk_np - (c0 + cw) > 0 && chunk_np - (c0 + cw) < 96u)
                            cw -= 64u;
                        ctiles[n_ctiles++] = {c0, cw};
                        c0 += cw;
                    }
                    const uint32_t per_core = n_rtiles * ki_cnt * n_ctiles;
                    const uint32_t ntasks = per_core * cores;

                    struct body_spec {
                        uint32_t mr, width, kp, sh, sw, sdb;
                        bool reuse;
                        uint32_t lhs, rhs, dst;
                    };

                    std::vector<i8_part_slice> &slices_vec = vc ? vc->slices : tmp_slices;
                    slices_per_rk = size_t(n_ctiles) * cores;
                    slices_vec.resize(size_t(n_rtiles) * ki_cnt * slices_per_rk);
                    std::vector<body_spec> cb[3];
                    for (uint32_t ci = 0; ci < cores; ++ci)
                        cb[ci].reserve(per_core);

                    size_t c_cur = 0;
                    for (uint32_t ri = 0; ri < n_rtiles; ++ri) {
                        const uint32_t r0 = ri * max_m;
                        const uint32_t mr = min_u32(max_m, m_batch - r0);
                        for (uint32_t local_ki = 0; local_ki < ki_cnt; ++local_ki) {
                            const uint32_t ki = ki_beg + local_ki;
                            const auto &kt = ktiles[ki];
                            uint32_t sh = 0, sw = 0, sdb = 0;
                            if (use_sdk)
                                pick_int8_sdk_hw(mr, kt.k_pad, sh, sw, sdb);
                            const uint32_t lhs = in_buf.dma + uint32_t(kt.a_off + size_t(r0) * kt.k_pad);
                            size_t s_idx = (size_t(ri) * ki_cnt + local_ki) * slices_per_rk;
                            for (uint32_t cti = 0; cti < n_ctiles; ++cti) {
                                const uint32_t c0 = ctiles[cti].start, cw = ctiles[cti].width;
                                const bool reuse = use_sdk && cti > 0;
                                for (uint32_t ci = 0; ci < cores; ++ci) {
                                    const auto part = split_columns(cw, ci, cores);
                                    const uint32_t col = c0 + part.start;
                                    slices_vec[s_idx++] = {col, part.width, c_cur};
                                    cb[ci].push_back({mr, part.width, kt.k_pad, sh, sw, sdb, reuse, lhs,
                                                      w_dma[local_ki] + col * kt.k_pad,
                                                      out_buf.dma + uint32_t(c_cur * sizeof(int32_t))});
                                    c_cur += size_t(mr) * part.width;
                                }
                            }
                        }
                    }

                    buffer &cmd_buf = vc ? vc->cmd : device->commands.buf;
                    buffer &tsk_buf = vc ? vc->task : device->task_buf;
                    if (int rc = device->reserve(cmd_buf, ntasks * command_bytes, false, domain))
                        return rc;
                    if (int rc = device->reserve(tsk_buf, ntasks * sizeof(vendor_task), true, domain))
                        return rc;
                    if (!vc)
                        memset(device->commands.key, 0, sizeof(device->commands.key));
                    auto *words = static_cast<uint64_t *>(cmd_buf.ptr);
                    auto *descs = static_cast<vendor_task *>(tsk_buf.ptr);
                    for (uint32_t ci = 0, tid = 0; ci < cores; ++ci) {
                        for (uint32_t j = 0; j < per_core; ++j, ++tid) {
                            const auto &b = cb[ci][j];
                            const uint32_t cmd_addr = cmd_buf.dma + tid * command_bytes;
                            const uint32_t next_cmd = j + 1 < per_core ? cmd_addr + command_bytes : 0;
                            if (!emit_int8_task(words + size_t(tid) * command_words, b.mr, b.width, b.kp,
                                                b.lhs, b.rhs, b.dst, next_cmd, false, use_sdk, b.sh, b.sw,
                                                b.sdb, b.reuse))
                                return -EOVERFLOW;
                            vendor_task &desc = descs[tid];
                            desc.flags = 0;
                            desc.op_idx = 0;
                            desc.enable_mask = task_enable_mask;
                            desc.int_mask = task_interrupt_mask;
                            desc.int_clear = task_interrupt_clear;
                            desc.int_status = 0;
                            desc.regcfg_amount = vendor_task_words;
                            desc.regcfg_offset = 0;
                            desc.regcmd_addr = cmd_addr;
                        }
                    }
                    if (int rc = device->sync(cmd_buf, true))
                        return rc;
                    if (int rc = device->sync(tsk_buf, true))
                        return rc;
                    submit.flags = submit_flags;
                    submit.timeout = submit_timeout_ms;
                    submit.task_number = ntasks;
                    submit.task_obj_addr = tsk_buf.object;
                    submit.iommu_domain_id = uint32_t(domain);
                    submit.core_mask = (1u << cores) - 1u;
                    submit.fence_fd = -1;
                    for (uint32_t ci = 0; ci < cores; ++ci) {
                        uint32_t slot = (cores == 3 ? 2 : 0) + ci;
                        submit.subcore_task[slot].task_start = ci * per_core;
                        submit.subcore_task[slot].task_number = per_core;
                    }
                    if (vc) {
                        vc->submit = submit;
                        vc->slices_per_rk[0] = uint32_t(slices_per_rk);
                        memcpy(vc->key, cur_key, sizeof(cur_key));
                    }
                    slices_ptr = slices_vec.data();
                }

                if (int rc = drm_ioctl(device->fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
                    device->submit_failed = true;
                    return rc;
                }
                if (device->profile)
                    ++device->submissions;
                const bool inline_inval = fast_cache_enabled && (use_sdk || m_batch == 1);
                if (!inline_inval) {
                    if (int rc = device->sync(out_buf, false)) {
                        device->submit_failed = true;
                        return rc;
                    }
                }

                const auto *c_out = static_cast<const int32_t *>(out_buf.ptr);
                const float *ws_chunk =
                    packed ? (packed->scales.empty() ? nullptr : packed->scales.data() + bo_n0 + ch_off)
                           : (w_scale ? w_scale + bo_n0 + ch_off : nullptr);
                dequant_i8_vendor_item(c_out, slices_ptr, slices_per_rk, ki_beg, ki_cnt, m_batch, max_m,
                                       use_sdk, inline_inval, scales_a, ws_chunk, c_batch, n, bo_n0 + ch_off,
                                       chunk_n, !packed && kp_idx > 0);
            }
            ch_off += chunk_n;
        }
    }
    return 0;
}

static int submit_i8_vendor_multi_cached(freerknpu_device *device, uint32_t m_batch,
                                         const i8_ktile ktiles[int8_max_slices], uint32_t nk, uint32_t max_m,
                                         uint32_t n_rtiles, bool use_sdk, uint32_t count,
                                         const freerknpu_weight *const *weights, vendor_i8_cache &vc) {
    const int32_t domain = weights[0]->domain;
    const buffer &in_buf = device->input_for(domain);
    const buffer &out_buf = device->output_for(domain);
    uint32_t w_hash = 0;
    for (uint32_t wi = 0; wi < count; ++wi)
        w_hash = w_hash * 1315423911u ^ weights[wi]->strips[0].dma ^ (weights[wi]->n << 1);
    const uint32_t cur_key[8] = {m_batch,     count,
                                 w_hash,      in_buf.dma,
                                 out_buf.dma, weights[count - 1]->strips[0].dma,
                                 nk,          nk ? ktiles[0].k_pad : 0};
    const bool cache_hit = vc.cmd.handle && vc.task.handle && memcmp(vc.key, cur_key, sizeof(cur_key)) == 0;

    vendor_submit submit{};
    if (cache_hit) {
        submit = vc.submit;
    } else {
        const uint32_t cores = 3u;
        const uint32_t max_nt = m_batch == 1 ? 24384u : 12288u;

        struct body_spec {
            uint32_t mr, width, kp, sh, sw, sdb;
            bool reuse;
            uint32_t lhs, rhs, dst;
        };

        std::vector<body_spec> cb[3];
        vc.slices.clear();
        size_t c_cur = 0;
        for (uint32_t wi = 0; wi < count; ++wi) {
            const uint32_t w_np = align_up(weights[wi]->n);
            column_range ctiles[64];
            uint32_t n_ctiles = 0;
            for (uint32_t c0 = 0; c0 < w_np;) {
                if (n_ctiles >= 64u)
                    return -EOVERFLOW;
                uint32_t cw = min_u32(max_nt, w_np - c0);
                if (w_np - (c0 + cw) > 0 && w_np - (c0 + cw) < 96u)
                    cw -= 64u;
                ctiles[n_ctiles++] = {c0, cw};
                c0 += cw;
            }
            vc.item_slice_base[wi] = uint32_t(vc.slices.size());
            vc.slices_per_rk[wi] = n_ctiles * cores;
            vc.slices.resize(vc.slices.size() + size_t(n_rtiles) * nk * vc.slices_per_rk[wi]);
            for (uint32_t ri = 0; ri < n_rtiles; ++ri) {
                const uint32_t r0 = ri * max_m, mr = min_u32(max_m, m_batch - r0);
                for (uint32_t ki = 0; ki < nk; ++ki) {
                    const auto &kt = ktiles[ki];
                    uint32_t sh = 0, sw = 0, sdb = 0;
                    if (use_sdk)
                        pick_int8_sdk_hw(mr, kt.k_pad, sh, sw, sdb);
                    const uint32_t lhs = in_buf.dma + uint32_t(kt.a_off + size_t(r0) * kt.k_pad);
                    size_t s_idx = vc.item_slice_base[wi] + (size_t(ri) * nk + ki) * vc.slices_per_rk[wi];
                    for (uint32_t cti = 0; cti < n_ctiles; ++cti) {
                        const uint32_t c0 = ctiles[cti].start, cw = ctiles[cti].width;
                        const bool reuse = use_sdk && (cti > 0 || (wi > 0 && n_rtiles == 1 && nk == 1));
                        for (uint32_t ci = 0; ci < cores; ++ci) {
                            const auto part = split_columns(cw, ci, cores);
                            const uint32_t col = c0 + part.start;
                            vc.slices[s_idx++] = {col, part.width, c_cur};
                            const uint32_t sk = int8_slice_k(weights[wi]->k);
                            const uint32_t strip_idx = kt.k_off / sk;
                            const uint32_t strip_off = kt.k_off - strip_idx * sk;
                            const uint32_t strip_kp =
                                int8_padded_depth(min_u32(sk, weights[wi]->k - strip_idx * sk));
                            cb[ci].push_back(
                                {mr, part.width, kt.k_pad, sh, sw, sdb, reuse, lhs,
                                 weights[wi]->strips[strip_idx].dma + col * strip_kp + strip_off * 32u,
                                 out_buf.dma + uint32_t(c_cur * sizeof(int32_t))});
                            c_cur += size_t(mr) * part.width;
                        }
                    }
                }
            }
        }
        const uint32_t per_core = uint32_t(cb[0].size());
        const uint32_t ntasks = per_core * cores;
        if (int rc = device->reserve(vc.cmd, ntasks * command_bytes, false, domain))
            return rc;
        if (int rc = device->reserve(vc.task, ntasks * sizeof(vendor_task), true, domain))
            return rc;
        auto *words = static_cast<uint64_t *>(vc.cmd.ptr);
        auto *descs = static_cast<vendor_task *>(vc.task.ptr);
        for (uint32_t ci = 0, tid = 0; ci < cores; ++ci) {
            for (uint32_t j = 0; j < per_core; ++j, ++tid) {
                const auto &b = cb[ci][j];
                const uint32_t cmd_addr = vc.cmd.dma + tid * command_bytes;
                const uint32_t next_cmd = j + 1 < per_core ? cmd_addr + command_bytes : 0;
                if (!emit_int8_task(words + size_t(tid) * command_words, b.mr, b.width, b.kp, b.lhs, b.rhs,
                                    b.dst, next_cmd, false, use_sdk, b.sh, b.sw, b.sdb, b.reuse))
                    return -EOVERFLOW;
                vendor_task &desc = descs[tid];
                desc.flags = 0;
                desc.op_idx = 0;
                desc.enable_mask = task_enable_mask;
                desc.int_mask = task_interrupt_mask;
                desc.int_clear = task_interrupt_clear;
                desc.int_status = 0;
                desc.regcfg_amount = vendor_task_words;
                desc.regcfg_offset = 0;
                desc.regcmd_addr = cmd_addr;
            }
        }
        if (int rc = device->sync(vc.cmd, true))
            return rc;
        if (int rc = device->sync(vc.task, true))
            return rc;
        submit.flags = submit_flags;
        submit.timeout = submit_timeout_ms;
        submit.task_number = ntasks;
        submit.task_obj_addr = vc.task.object;
        submit.iommu_domain_id = uint32_t(domain);
        submit.core_mask = 7u;
        submit.fence_fd = -1;
        for (uint32_t ci = 0; ci < cores; ++ci) {
            submit.subcore_task[2 + ci].task_start = ci * per_core;
            submit.subcore_task[2 + ci].task_number = per_core;
        }
        vc.submit = submit;
        memcpy(vc.key, cur_key, sizeof(cur_key));
    }

    if (int rc = drm_ioctl(device->fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
        device->submit_failed = true;
        return rc;
    }
    if (device->profile)
        ++device->submissions;
    return 0;
}

static int run_i8_vendor_multi(freerknpu_device *device, uint32_t m_batch, uint32_t k, const float *a_batch,
                               uint32_t count, const freerknpu_weight *const *weights,
                               float *const *outputs) {
    const uint32_t sk = int8_slice_k(k);
    const uint32_t nk = 1u + (k - 1u) / sk;
    i8_ktile ktiles[int8_max_slices]{};
    uint32_t max_kp = 0;
    size_t a_total = 0;
    for (uint32_t ki = 0; ki < nk; ++ki) {
        const uint32_t k0 = ki * sk;
        const uint32_t kl = min_u32(sk, k - k0);
        const uint32_t kp = int8_padded_depth(kl);
        ktiles[ki] = {k0, kl, kp, a_total};
        max_kp = std::max(max_kp, kp);
        a_total += ((size_t(m_batch) * kp + 63u) & ~size_t(63u));
    }
    if (a_total > UINT32_MAX - page_bytes)
        return -EOVERFLOW;

    const uint32_t max_m = max_kp <= 2048u ? 128u : 64u;
    const uint32_t n_rtiles = (m_batch + max_m - 1u) / max_m;
    bool use_sdk = true;
    for (uint32_t ri = 0; ri < n_rtiles && use_sdk; ++ri) {
        const uint32_t mr = min_u32(max_m, m_batch - ri * max_m);
        for (uint32_t ki = 0; ki < nk; ++ki) {
            uint32_t sh, sw, sdb;
            if (!pick_int8_sdk_hw(mr, ktiles[ki].k_pad, sh, sw, sdb)) {
                use_sdk = false;
                break;
            }
        }
    }

    const int32_t domain = weights[0]->domain;
    buffer &in_buf = device->input_for(domain);
    buffer &out_buf = device->output_for(domain);

    float scales_stack[512];
    std::vector<float> scales_heap;
    float *scales_a = scales_stack;
    if (size_t(nk) * m_batch > 512u) {
        scales_heap.resize(size_t(nk) * m_batch);
        scales_a = scales_heap.data();
    }
    if (int rc = quantize_i8_vendor_input(device, in_buf, domain, m_batch, k, a_batch, ktiles, nk, max_kp,
                                          max_m, a_total, use_sdk, scales_a))
        return rc;

    uint64_t total_out_elems = 0;
    for (uint32_t wi = 0; wi < count; ++wi)
        total_out_elems += uint64_t(nk) * m_batch * align_up(weights[wi]->n);
    const uint64_t out_bytes = total_out_elems * sizeof(int32_t);
    if (out_bytes > UINT32_MAX - page_bytes)
        return -EOVERFLOW;
    if (int rc = device->reserve(out_buf, uint32_t(out_bytes), false, domain))
        return rc;
    if (int rc = device->sync(out_buf, true))
        return rc;

    vendor_i8_cache &vc = weights[0]->vendor_i8_multi[m_batch == 1 ? 0 : 1];
    if (int rc = submit_i8_vendor_multi_cached(device, m_batch, ktiles, nk, max_m, n_rtiles, use_sdk, count,
                                               weights, vc))
        return rc;

    const bool inline_inval = fast_cache_enabled && (use_sdk || m_batch == 1);
    if (!inline_inval) {
        if (int rc = device->sync(out_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out = static_cast<const int32_t *>(out_buf.ptr);
    if (use_sdk) {
        const uint32_t n_blk = m_batch / 4u;
        FAST_OMP(omp parallel for num_threads(transfer_threads) if (n_blk > 1))
        for (uint32_t blk = 0; blk < n_blk; ++blk) {
            for (uint32_t wi = 0; wi < count; ++wi) {
                const float *ws = weights[wi]->scales.empty() ? nullptr : weights[wi]->scales.data();
                dequant_i8_vendor_sdk_blk(c_out, vc.slices.data() + vc.item_slice_base[wi],
                                          vc.slices_per_rk[wi], 0, nk, m_batch, max_m, blk, inline_inval,
                                          scales_a, ws, outputs[wi], weights[wi]->n, 0, weights[wi]->n,
                                          false);
            }
        }
    } else {
        for (uint32_t wi = 0; wi < count; ++wi) {
            const float *ws = weights[wi]->scales.empty() ? nullptr : weights[wi]->scales.data();
            dequant_i8_vendor_item(c_out, vc.slices.data() + vc.item_slice_base[wi], vc.slices_per_rk[wi], 0,
                                   nk, m_batch, max_m, false, inline_inval, scales_a, ws, outputs[wi],
                                   weights[wi]->n, 0, weights[wi]->n, false);
        }
    }
    return 0;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t fast_exp2_f32x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(125.0f)), vdupq_n_f32(-125.0f));
    int32x4_t q = vcvtnq_s32_f32(x);
    float32x4_t s = vsubq_f32(x, vcvtq_f32_s32(q));
    float32x4_t s2 = vmulq_f32(s, s);
    float32x4_t p01 = vfmaq_f32(vdupq_n_f32(1.0f), s, vdupq_n_f32(0.6931471824645996f));
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.24022644758224487f), s, vdupq_n_f32(0.055503472685813904f));
    float32x4_t p45 = vfmaq_f32(vdupq_n_f32(0.009618384763598442f), s, vdupq_n_f32(0.0013392627006396651f));
    p45 = vfmaq_f32(p45, s2, vdupq_n_f32(0.00015359208919107914f));
    float32x4_t y = vfmaq_f32(p01, s2, vfmaq_f32(p23, s2, p45));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(q, 23)));
}

static inline float32x4_t silu_mul_f32x4(float32x4_t g, float32x4_t u) {
    float32x4_t d =
        vaddq_f32(vdupq_n_f32(1.0f), fast_exp2_f32x4(vmulq_f32(g, vdupq_n_f32(-1.4426950408889634f))));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vmulq_f32(vmulq_f32(g, r), u);
}

static inline float32x4_t geglu_mul_f32x4(float32x4_t g, float32x4_t u) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t inner = vmulq_f32(vmulq_f32(vdupq_n_f32(0.7978845608028654f), g),
                                  vfmaq_f32(one, vdupq_n_f32(0.044715f), vmulq_f32(g, g)));
    float32x4_t e = fast_exp2_f32x4(vmulq_f32(vabsq_f32(inner), vdupq_n_f32(-2.8853900817779268f)));
    float32x4_t d = vaddq_f32(one, e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    float32x4_t t = vmulq_f32(vsubq_f32(one, e), r);
    t = vbslq_f32(vcltq_f32(inner, vdupq_n_f32(0.0f)), vnegq_f32(t), t);
    return vmulq_f32(vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), g), vaddq_f32(one, t)), u);
}

static inline float32x4_t geglu_erf_mul_f32x4(float32x4_t g, float32x4_t u) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z = vmulq_f32(vabsq_f32(g), vdupq_n_f32(0.7071067811865475f));
    float32x4_t d = vfmaq_f32(one, z, vdupq_n_f32(0.3275911f));
    float32x4_t t = vrecpeq_f32(d);
    t = vmulq_f32(t, vrecpsq_f32(d, t));
    t = vmulq_f32(t, vrecpsq_f32(d, t));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), t, vdupq_n_f32(1.061405429f));
    p = vfmaq_f32(vdupq_n_f32(1.421413741f), t, p);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), t, p);
    p = vfmaq_f32(vdupq_n_f32(0.254829592f), t, p);
    float32x4_t erfc_z = vmulq_f32(
        vmulq_f32(t, p), fast_exp2_f32x4(vmulq_f32(vmulq_f32(z, z), vdupq_n_f32(-1.4426950408889634f))));
    float32x4_t factor =
        vbslq_f32(vcltq_f32(g, vdupq_n_f32(0.0f)), erfc_z, vsubq_f32(vdupq_n_f32(2.0f), erfc_z));
    return vmulq_f32(vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), g), factor), u);
}

template <int GluOp> static inline float32x4_t glu_mul_f32x4(float32x4_t g, float32x4_t u) {
    if constexpr (GluOp == FREERKNPU_GLU_GEGLU)
        return geglu_mul_f32x4(g, u);
    else if constexpr (GluOp == FREERKNPU_GLU_GEGLU_ERF)
        return geglu_erf_mul_f32x4(g, u);
    else
        return silu_mul_f32x4(g, u);
}
#endif

static inline float silu_mul_scalar(float g, float u) {
    return (g / (1.0f + std::exp(-g))) * u;
}

static inline float geglu_mul_scalar(float g, float u) {
    return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
}

static inline float geglu_erf_mul_scalar(float g, float u) {
    float act = g < -5.5f ? 0.5f * g * std::erfc(-g * 0.7071067811865475f)
                          : 0.5f * g * (1.0f + std::erf(g * 0.7071067811865475f));
    return act * u;
}

template <int GluOp> static inline float glu_mul_scalar(float g, float u) {
    if constexpr (GluOp == FREERKNPU_GLU_GEGLU)
        return geglu_mul_scalar(g, u);
    else if constexpr (GluOp == FREERKNPU_GLU_GEGLU_ERF)
        return geglu_erf_mul_scalar(g, u);
    else
        return silu_mul_scalar(g, u);
}

template <int GluOp>
static int run_ffn_glu_i8_vendor(freerknpu_device *device, uint32_t mb, const float *a_batch,
                                 const freerknpu_weight *w_gate, const freerknpu_weight *w_up,
                                 const freerknpu_weight *w_down, float *c_batch) {
    const uint32_t k_in = w_gate->k, n_ff = w_gate->n, n_out = w_down->n;
    const uint32_t sk_gu = int8_slice_k(k_in);
    const uint32_t nk_gu = 1u + (k_in - 1u) / sk_gu;
    i8_ktile kt_in[int8_max_slices]{};
    uint32_t max_kp_gu = 0;
    size_t a_total_gu = 0;
    for (uint32_t ki = 0; ki < nk_gu; ++ki) {
        const uint32_t k0 = ki * sk_gu;
        const uint32_t kl = min_u32(sk_gu, k_in - k0);
        const uint32_t kp = int8_padded_depth(kl);
        kt_in[ki] = {k0, kl, kp, a_total_gu};
        max_kp_gu = std::max(max_kp_gu, kp);
        a_total_gu += ((size_t(mb) * kp + 63u) & ~size_t(63u));
    }

    const uint32_t sk_dn = int8_slice_k(n_ff);
    const uint32_t nk_dn = 1u + (n_ff - 1u) / sk_dn;
    i8_ktile kt_dn[int8_max_slices]{};
    uint32_t max_kp_dn = 0;
    size_t a_total_dn = 0;
    for (uint32_t ki = 0; ki < nk_dn; ++ki) {
        const uint32_t k0 = ki * sk_dn;
        const uint32_t kl = min_u32(sk_dn, n_ff - k0);
        const uint32_t kp = int8_padded_depth(kl);
        kt_dn[ki] = {k0, kl, kp, a_total_dn};
        max_kp_dn = std::max(max_kp_dn, kp);
        a_total_dn += ((size_t(mb) * kp + 63u) & ~size_t(63u));
    }

    const uint32_t max_m_gu = max_kp_gu <= 2048u ? 128u : 64u;
    const uint32_t max_m_dn = max_kp_dn <= 2048u ? 128u : 64u;
    const uint32_t n_rtiles_dn = (mb + max_m_dn - 1u) / max_m_dn;
    uint32_t sh_t = 0, sw_t = 0, sdb_t = 0;
    const bool use_sdk_gu = pick_int8_sdk_hw(mb, max_kp_gu, sh_t, sw_t, sdb_t);
    bool use_sdk_dn = true;
    for (uint32_t ri = 0; ri < n_rtiles_dn && use_sdk_dn; ++ri) {
        const uint32_t mr = min_u32(max_m_dn, mb - ri * max_m_dn);
        for (uint32_t ki = 0; ki < nk_dn; ++ki) {
            if (!pick_int8_sdk_hw(mr, kt_dn[ki].k_pad, sh_t, sw_t, sdb_t)) {
                use_sdk_dn = false;
                break;
            }
        }
    }

    // Reserve scratch buffers for both stages (handling same or split IOMMU domains) so DMA addresses stay
    // stable across cached submits.
    const int32_t d_gu = w_gate->domain, d_dn = w_down->domain;
    buffer &in_gu = device->input_for(d_gu);
    buffer &out_gu_buf = device->output_for(d_gu);
    buffer &in_dn = device->input_for(d_dn);
    buffer &out_dn_buf = device->output_for(d_dn);
    const uint64_t a_max = std::max(a_total_gu, a_total_dn);
    const uint64_t out_gu = uint64_t(2u) * nk_gu * mb * align_up(n_ff) * sizeof(int32_t);
    const uint64_t out_dn = uint64_t(nk_dn) * mb * align_up(n_out) * sizeof(int32_t);
    const uint64_t out_max = std::max(out_gu, out_dn);
    if (a_max > UINT32_MAX - page_bytes || out_max > UINT32_MAX - page_bytes)
        return -EOVERFLOW;
    if (d_gu == d_dn) {
        if (int rc = device->reserve(in_gu, uint32_t(a_max), false, d_gu))
            return rc;
        if (int rc = device->reserve(out_gu_buf, uint32_t(out_max), false, d_gu))
            return rc;
        if (int rc = device->sync(out_gu_buf, true))
            return rc;
    } else {
        if (int rc = device->reserve(in_gu, uint32_t(a_total_gu), false, d_gu))
            return rc;
        if (int rc = device->reserve(out_gu_buf, uint32_t(out_gu), false, d_gu))
            return rc;
        if (int rc = device->sync(out_gu_buf, true))
            return rc;
        if (int rc = device->reserve(in_dn, uint32_t(a_total_dn), false, d_dn))
            return rc;
        if (int rc = device->reserve(out_dn_buf, uint32_t(out_dn), false, d_dn))
            return rc;
        if (int rc = device->sync(out_dn_buf, true))
            return rc;
    }

    float sc_in[1024]{}, sc_mid[2048]{};
    if (int rc = quantize_i8_vendor_input(device, in_gu, d_gu, mb, k_in, a_batch, kt_in, nk_gu, max_kp_gu,
                                          max_m_gu, a_total_gu, use_sdk_gu, sc_in))
        return rc;

    const freerknpu_weight *gu_w[2] = {w_gate, w_up};
    vendor_i8_cache &vc_gu = w_gate->vendor_i8_multi[mb == 1 ? 0 : 1];
    if (int rc =
            submit_i8_vendor_multi_cached(device, mb, kt_in, nk_gu, max_m_gu, 1, use_sdk_gu, 2, gu_w, vc_gu))
        return rc;

    const bool inline_cache = fast_cache_enabled;
    if (!inline_cache) {
        if (int rc = device->sync(out_gu_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out = static_cast<const int32_t *>(out_gu_buf.ptr);
    auto *a_base = static_cast<int8_t *>(in_dn.ptr);
    const float *wg = w_gate->scales.empty() ? nullptr : w_gate->scales.data();
    const float *wu = w_up->scales.empty() ? nullptr : w_up->scales.data();
    const size_t spr = vc_gu.slices_per_rk[0];
    const i8_part_slice *sl_g = vc_gu.slices.data() + vc_gu.item_slice_base[0];
    const i8_part_slice *sl_u = vc_gu.slices.data() + vc_gu.item_slice_base[1];

    if (use_sdk_gu) {
        const uint32_t n_blk = mb / 4u;
        const size_t step = size_t(mb) * 4;
        FAST_OMP(omp parallel num_threads(transfer_threads) if (n_blk > 1)) {
            // +16 floats avoids 8 KiB L1D set-aliasing on Cortex-A76.
            alignas(64) float act4[4][int8_max_slice_k + 16];
            FAST_OMP(omp for)
            for (uint32_t blk = 0; blk < n_blk; ++blk) {
                const uint32_t r0 = blk * 4u;
                if (inline_cache) {
                    for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                        const i8_part_slice *sgk = sl_g + size_t(ki_gu) * spr;
                        const i8_part_slice *suk = sl_u + size_t(ki_gu) * spr;
                        for (size_t pi = 0; pi < spr; ++pi) {
                            if (sgk[pi].col_off >= n_ff)
                                continue;
                            const uint32_t groups =
                                (min_u32(sgk[pi].width, n_ff - sgk[pi].col_off) + 3u) >> 2;
                            const int32_t *bg = c_out + sgk[pi].c_off;
                            const int32_t *bu = c_out + suk[pi].c_off;

                            for (uint32_t g = 0; g < groups; ++g) {
                                const size_t off = (size_t(g) * mb + r0) * 4;
                                cache_line_sync(const_cast<int32_t *>(bg + off), false);
                                cache_line_sync(const_cast<int32_t *>(bu + off), false);
                            }
                        }
                    }
                    CACHE_SYNC();
                }
                const uint32_t ri_dn = r0 / max_m_dn, r0_dn = ri_dn * max_m_dn;
                const uint32_t mr_dn = min_u32(max_m_dn, mb - r0_dn), rb_dn = r0 - r0_dn;
                for (uint32_t ki = 0; ki < nk_dn; ++ki) {
                    const auto &kt = kt_dn[ki];
                    const uint32_t k_end = kt.k_off + kt.k_len;
                    float mv[4] = {};
#if defined(__aarch64__) && defined(__ARM_NEON)
                    float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                    float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
#endif
                    for (size_t pi = 0; pi < spr; ++pi) {
                        const uint32_t s_lo = sl_g[pi].col_off;
                        const uint32_t s_hi = min_u32(n_ff, s_lo + sl_g[pi].width);
                        const uint32_t lo = std::max(s_lo, kt.k_off);
                        const uint32_t hi = std::min(s_hi, k_end);
                        if (lo >= hi)
                            continue;
                        uint32_t col = lo;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        if (nk_gu == 1) {
                            const float32x4_t vsa0 = vdupq_n_f32(sc_in[r0 + 0]);
                            const float32x4_t vsa1 = vdupq_n_f32(sc_in[r0 + 1]);
                            const float32x4_t vsa2 = vdupq_n_f32(sc_in[r0 + 2]);
                            const float32x4_t vsa3 = vdupq_n_f32(sc_in[r0 + 3]);
                            const int32_t *pg =
                                c_out + sl_g[pi].c_off + (size_t((col - s_lo) >> 2) * mb + r0) * 4;
                            const int32_t *pu =
                                c_out + sl_u[pi].c_off + (size_t((col - s_lo) >> 2) * mb + r0) * 4;
                            for (; col + 4 <= hi; col += 4, pg += step, pu += step) {
                                __builtin_prefetch(pg + step * 4, 0, 0);
                                __builtin_prefetch(pu + step * 4, 0, 0);
                                const float32x4_t vwg = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
                                const float32x4_t vwu = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
                                float32x4_t s0 = vmulq_f32(
                                    glu_mul_f32x4<GluOp>(
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 0)), vmulq_f32(vsa0, vwg)),
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 0)), vwu)),
                                    vsa0);
                                float32x4_t s1 = vmulq_f32(
                                    glu_mul_f32x4<GluOp>(
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 4)), vmulq_f32(vsa1, vwg)),
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 4)), vwu)),
                                    vsa1);
                                float32x4_t s2 = vmulq_f32(
                                    glu_mul_f32x4<GluOp>(
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 8)), vmulq_f32(vsa2, vwg)),
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 8)), vwu)),
                                    vsa2);
                                float32x4_t s3 = vmulq_f32(
                                    glu_mul_f32x4<GluOp>(
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 12)), vmulq_f32(vsa3, vwg)),
                                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 12)), vwu)),
                                    vsa3);
                                const uint32_t c_off = col - kt.k_off;
                                vst1q_f32(act4[0] + c_off, s0);
                                vst1q_f32(act4[1] + c_off, s1);
                                vst1q_f32(act4[2] + c_off, s2);
                                vst1q_f32(act4[3] + c_off, s3);
                                vm0 = vmaxq_f32(vm0, vabsq_f32(s0));
                                vm1 = vmaxq_f32(vm1, vabsq_f32(s1));
                                vm2 = vmaxq_f32(vm2, vabsq_f32(s2));
                                vm3 = vmaxq_f32(vm3, vabsq_f32(s3));
                            }
                        } else {
                            float32x4_t vsa[int8_max_slices][4];
                            const int32_t *pgk[int8_max_slices];
                            const int32_t *puk[int8_max_slices];
                            const size_t init_off = (size_t((col - s_lo) >> 2) * mb + r0) * 4;
                            for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                                for (uint32_t l = 0; l < 4; ++l)
                                    vsa[ki_gu][l] = vdupq_n_f32(sc_in[size_t(ki_gu) * mb + r0 + l]);
                                pgk[ki_gu] = c_out + (sl_g + size_t(ki_gu) * spr)[pi].c_off + init_off;
                                puk[ki_gu] = c_out + (sl_u + size_t(ki_gu) * spr)[pi].c_off + init_off;
                            }
                            for (; col + 4 <= hi; col += 4) {
                                const float32x4_t vwg = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
                                const float32x4_t vwu = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
                                float32x4_t vg0 = vdupq_n_f32(0.0f), vu0 = vdupq_n_f32(0.0f);
                                float32x4_t vg1 = vdupq_n_f32(0.0f), vu1 = vdupq_n_f32(0.0f);
                                float32x4_t vg2 = vdupq_n_f32(0.0f), vu2 = vdupq_n_f32(0.0f);
                                float32x4_t vg3 = vdupq_n_f32(0.0f), vu3 = vdupq_n_f32(0.0f);
                                for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                                    const int32_t *pg = pgk[ki_gu];
                                    const int32_t *pu = puk[ki_gu];
                                    __builtin_prefetch(pg + step * 4, 0, 0);
                                    __builtin_prefetch(pu + step * 4, 0, 0);
                                    pgk[ki_gu] = pg + step;
                                    puk[ki_gu] = pu + step;
                                    vg0 = vfmaq_f32(vg0, vcvtq_f32_s32(vld1q_s32(pg + 0)), vsa[ki_gu][0]);
                                    vg1 = vfmaq_f32(vg1, vcvtq_f32_s32(vld1q_s32(pg + 4)), vsa[ki_gu][1]);
                                    vg2 = vfmaq_f32(vg2, vcvtq_f32_s32(vld1q_s32(pg + 8)), vsa[ki_gu][2]);
                                    vg3 = vfmaq_f32(vg3, vcvtq_f32_s32(vld1q_s32(pg + 12)), vsa[ki_gu][3]);
                                    vu0 = vfmaq_f32(vu0, vcvtq_f32_s32(vld1q_s32(pu + 0)), vsa[ki_gu][0]);
                                    vu1 = vfmaq_f32(vu1, vcvtq_f32_s32(vld1q_s32(pu + 4)), vsa[ki_gu][1]);
                                    vu2 = vfmaq_f32(vu2, vcvtq_f32_s32(vld1q_s32(pu + 8)), vsa[ki_gu][2]);
                                    vu3 = vfmaq_f32(vu3, vcvtq_f32_s32(vld1q_s32(pu + 12)), vsa[ki_gu][3]);
                                }
                                float32x4_t s0 =
                                    glu_mul_f32x4<GluOp>(vmulq_f32(vg0, vwg), vmulq_f32(vu0, vwu));
                                float32x4_t s1 =
                                    glu_mul_f32x4<GluOp>(vmulq_f32(vg1, vwg), vmulq_f32(vu1, vwu));
                                float32x4_t s2 =
                                    glu_mul_f32x4<GluOp>(vmulq_f32(vg2, vwg), vmulq_f32(vu2, vwu));
                                float32x4_t s3 =
                                    glu_mul_f32x4<GluOp>(vmulq_f32(vg3, vwg), vmulq_f32(vu3, vwu));
                                const uint32_t c_off = col - kt.k_off;
                                vst1q_f32(act4[0] + c_off, s0);
                                vst1q_f32(act4[1] + c_off, s1);
                                vst1q_f32(act4[2] + c_off, s2);
                                vst1q_f32(act4[3] + c_off, s3);
                                vm0 = vmaxq_f32(vm0, vabsq_f32(s0));
                                vm1 = vmaxq_f32(vm1, vabsq_f32(s1));
                                vm2 = vmaxq_f32(vm2, vabsq_f32(s2));
                                vm3 = vmaxq_f32(vm3, vabsq_f32(s3));
                            }
                        }
#endif
                        for (; col < hi; ++col) {
                            const uint32_t loc = col - s_lo;
                            const size_t off_el = (size_t(loc >> 2) * mb + r0) * 4 + (loc & 3u);
                            const float wgc = wg ? wg[col] : 1.0f, wuc = wu ? wu[col] : 1.0f;
                            for (uint32_t l = 0; l < 4; ++l) {
                                float g = 0.0f, u = 0.0f;
                                for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                                    g += float(c_out[(sl_g + size_t(ki_gu) * spr)[pi].c_off + off_el +
                                                     size_t(l) * 4]) *
                                         (sc_in[size_t(ki_gu) * mb + r0 + l] * wgc);
                                    u += float(c_out[(sl_u + size_t(ki_gu) * spr)[pi].c_off + off_el +
                                                     size_t(l) * 4]) *
                                         (sc_in[size_t(ki_gu) * mb + r0 + l] * wuc);
                                }
                                float v = glu_mul_scalar<GluOp>(g, u);
                                act4[l][col - kt.k_off] = v;
                                mv[l] = std::max(mv[l], std::fabs(v));
                            }
                        }
                    }
#if defined(__aarch64__) && defined(__ARM_NEON)
                    mv[0] = std::max(mv[0], vmaxvq_f32(vm0));
                    mv[1] = std::max(mv[1], vmaxvq_f32(vm1));
                    mv[2] = std::max(mv[2], vmaxvq_f32(vm2));
                    mv[3] = std::max(mv[3], vmaxvq_f32(vm3));
#endif
                    float inv_q[4];
                    const float *ar[4] = {act4[0], act4[1], act4[2], act4[3]};
                    for (uint32_t l = 0; l < 4; ++l) {
                        float sc = mv[l] / 127.0f;
                        if (sc > 1e-30f) {
                            sc_mid[size_t(ki) * mb + r0 + l] = sc;
                            inv_q[l] = 1.0f / sc;
                        } else {
                            sc_mid[size_t(ki) * mb + r0 + l] = 0.0f;
                            inv_q[l] = 0.0f;
                        }
                    }
                    if (use_sdk_dn) {
                        quantize_4rows_sdk(ar, inv_q, kt.k_len, kt.k_pad, mr_dn, rb_dn,
                                           a_base + kt.a_off + size_t(r0_dn) * kt.k_pad, inline_cache);
                    } else {
                        for (uint32_t l = 0; l < 4; ++l) {
                            int8_t *dst_row = a_base + kt.a_off + size_t(r0 + l) * kt.k_pad;
                            quantize_row_1d(ar[l], kt.k_len, kt.k_pad, inv_q[l], dst_row);
                            if (inline_cache) {
                                for (uint32_t off = 0; off < kt.k_pad; off += cache_line_bytes)
                                    cache_line_sync(dst_row + off, true);
                            }
                        }
                    }
                }
            }
            if (inline_cache)
                CACHE_SYNC();
        }
    } else {
        // mb == 1 single-row decode path.
        const bool par_dn = nk_dn >= 3u;
        FAST_OMP(omp parallel num_threads(transfer_threads) if (par_dn)) {
            alignas(64) float act[int8_max_slice_k];
            if (inline_cache) {
                FAST_OMP(omp for schedule(static) nowait)
                for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                    const i8_part_slice *sgk = sl_g + size_t(ki_gu) * spr;
                    const i8_part_slice *suk = sl_u + size_t(ki_gu) * spr;
                    for (size_t pi = 0; pi < spr; ++pi) {
                        if (sgk[pi].col_off >= n_ff)
                            continue;
                        const uint32_t bytes =
                            (min_u32(sgk[pi].width, n_ff - sgk[pi].col_off) * uint32_t(sizeof(int32_t)) +
                             cache_line_bytes - 1u) &
                            ~(cache_line_bytes - 1u);
                        const char *bg = reinterpret_cast<const char *>(c_out + sgk[pi].c_off);
                        const char *bu = reinterpret_cast<const char *>(c_out + suk[pi].c_off);
                        for (uint32_t off = 0; off < bytes; off += cache_line_bytes) {
                            cache_line_sync(const_cast<char *>(bg + off), false);
                            cache_line_sync(const_cast<char *>(bu + off), false);
                        }
                    }
                }
                CACHE_SYNC();
                FAST_OMP(omp barrier)
            }
            FAST_OMP(omp for schedule(static))
            for (uint32_t ki = 0; ki < nk_dn; ++ki) {
                const auto &kt = kt_dn[ki];
                const uint32_t k_end = kt.k_off + kt.k_len;
                float amax = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
#endif
                for (size_t pi = 0; pi < spr; ++pi) {
                    const uint32_t s_lo = sl_g[pi].col_off;
                    const uint32_t s_hi = min_u32(n_ff, s_lo + sl_g[pi].width);
                    const uint32_t lo = std::max(s_lo, kt.k_off);
                    const uint32_t hi = std::min(s_hi, k_end);
                    if (lo >= hi)
                        continue;
                    uint32_t col = lo;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (nk_gu == 1) {
                        const float32x4_t vsa = vdupq_n_f32(sc_in[0]);
                        const int32_t *pg0 = c_out + sl_g[pi].c_off + (col - s_lo);
                        const int32_t *pu0 = c_out + sl_u[pi].c_off + (col - s_lo);
                        for (; col + 16 <= hi; col += 16, pg0 += 16, pu0 += 16) {
                            const float32x4_t vwg0 = wg ? vld1q_f32(wg + col + 0) : vdupq_n_f32(1.0f);
                            const float32x4_t vwg1 = wg ? vld1q_f32(wg + col + 4) : vdupq_n_f32(1.0f);
                            const float32x4_t vwg2 = wg ? vld1q_f32(wg + col + 8) : vdupq_n_f32(1.0f);
                            const float32x4_t vwg3 = wg ? vld1q_f32(wg + col + 12) : vdupq_n_f32(1.0f);
                            const float32x4_t vwu0 = wu ? vld1q_f32(wu + col + 0) : vdupq_n_f32(1.0f);
                            const float32x4_t vwu1 = wu ? vld1q_f32(wu + col + 4) : vdupq_n_f32(1.0f);
                            const float32x4_t vwu2 = wu ? vld1q_f32(wu + col + 8) : vdupq_n_f32(1.0f);
                            const float32x4_t vwu3 = wu ? vld1q_f32(wu + col + 12) : vdupq_n_f32(1.0f);
                            float32x4_t r0 = vmulq_f32(
                                glu_mul_f32x4<GluOp>(
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg0 + 0)), vmulq_f32(vsa, vwg0)),
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu0 + 0)), vwu0)),
                                vsa);
                            float32x4_t r1 = vmulq_f32(
                                glu_mul_f32x4<GluOp>(
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg0 + 4)), vmulq_f32(vsa, vwg1)),
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu0 + 4)), vwu1)),
                                vsa);
                            float32x4_t r2 = vmulq_f32(
                                glu_mul_f32x4<GluOp>(
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg0 + 8)), vmulq_f32(vsa, vwg2)),
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu0 + 8)), vwu2)),
                                vsa);
                            float32x4_t r3 = vmulq_f32(
                                glu_mul_f32x4<GluOp>(
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg0 + 12)), vmulq_f32(vsa, vwg3)),
                                    vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu0 + 12)), vwu3)),
                                vsa);
                            vst1q_f32(act + (col - kt.k_off) + 0, r0);
                            vst1q_f32(act + (col - kt.k_off) + 4, r1);
                            vst1q_f32(act + (col - kt.k_off) + 8, r2);
                            vst1q_f32(act + (col - kt.k_off) + 12, r3);
                            vm0 = vmaxq_f32(vm0, vabsq_f32(r0));
                            vm1 = vmaxq_f32(vm1, vabsq_f32(r1));
                            vm2 = vmaxq_f32(vm2, vabsq_f32(r2));
                            vm3 = vmaxq_f32(vm3, vabsq_f32(r3));
                        }
                    }
                    for (; col + 8 <= hi; col += 8) {
                        const float32x4_t vwg0 = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
                        const float32x4_t vwu0 = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
                        const float32x4_t vwg1 = wg ? vld1q_f32(wg + col + 4) : vdupq_n_f32(1.0f);
                        const float32x4_t vwu1 = wu ? vld1q_f32(wu + col + 4) : vdupq_n_f32(1.0f);
                        float32x4_t vg0 = vdupq_n_f32(0.0f), vu0 = vdupq_n_f32(0.0f);
                        float32x4_t vg1 = vdupq_n_f32(0.0f), vu1 = vdupq_n_f32(0.0f);
                        for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                            const int32_t *pg = c_out + (sl_g + size_t(ki_gu) * spr)[pi].c_off + (col - s_lo);
                            const int32_t *pu = c_out + (sl_u + size_t(ki_gu) * spr)[pi].c_off + (col - s_lo);
                            const float32x4_t vsak = vdupq_n_f32(sc_in[ki_gu]);
                            vg0 = vaddq_f32(vg0,
                                            vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg)), vmulq_f32(vsak, vwg0)));
                            vg1 = vaddq_f32(
                                vg1, vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 4)), vmulq_f32(vsak, vwg1)));
                            vu0 = vaddq_f32(vu0,
                                            vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu)), vmulq_f32(vsak, vwu0)));
                            vu1 = vaddq_f32(
                                vu1, vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 4)), vmulq_f32(vsak, vwu1)));
                        }
                        float32x4_t r0 = glu_mul_f32x4<GluOp>(vg0, vu0);
                        float32x4_t r1 = glu_mul_f32x4<GluOp>(vg1, vu1);
                        vst1q_f32(act + (col - kt.k_off), r0);
                        vst1q_f32(act + (col - kt.k_off) + 4, r1);
                        vm0 = vmaxq_f32(vm0, vabsq_f32(r0));
                        vm1 = vmaxq_f32(vm1, vabsq_f32(r1));
                    }
#endif
                    for (; col < hi; ++col) {
                        float g = 0.0f, u = 0.0f;
                        for (uint32_t ki_gu = 0; ki_gu < nk_gu; ++ki_gu) {
                            g += float(c_out[(sl_g + size_t(ki_gu) * spr)[pi].c_off + (col - s_lo)]) *
                                 (sc_in[ki_gu] * (wg ? wg[col] : 1.0f));
                            u += float(c_out[(sl_u + size_t(ki_gu) * spr)[pi].c_off + (col - s_lo)]) *
                                 (sc_in[ki_gu] * (wu ? wu[col] : 1.0f));
                        }
                        float v = glu_mul_scalar<GluOp>(g, u);
                        act[col - kt.k_off] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                }
#if defined(__aarch64__) && defined(__ARM_NEON)
                amax = std::max(amax, vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3))));
#endif
                float sc = amax / 127.0f;
                float inv = sc > 1e-30f ? 1.0f / sc : 0.0f;
                sc_mid[ki] = sc > 1e-30f ? sc : 0.0f;
                int8_t *dst_row = a_base + kt.a_off;
                quantize_row_1d(act, kt.k_len, kt.k_pad, inv, dst_row);
                if (inline_cache) {
                    for (uint32_t off = 0; off < kt.k_pad; off += cache_line_bytes)
                        cache_line_sync(dst_row + off, true);
                }
            }
            if (inline_cache)
                CACHE_SYNC();
        }
    }
    if (!inline_cache) {
        in_dn.active = uint32_t(a_total_dn);
        if (int rc = device->sync(in_dn, true))
            return rc;
    }

    const freerknpu_weight *dn_w[1] = {w_down};
    vendor_i8_cache &vc_dn = w_down->vendor_i8_multi[mb == 1 ? 0 : 1];
    if (int rc = submit_i8_vendor_multi_cached(device, mb, kt_dn, nk_dn, max_m_dn, n_rtiles_dn, use_sdk_dn, 1,
                                               dn_w, vc_dn))
        return rc;

    const bool inline_inval_dn = inline_cache && (use_sdk_dn || mb == 1);
    if (!inline_inval_dn) {
        out_dn_buf.active = uint32_t(out_dn);
        if (int rc = device->sync(out_dn_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }
    const auto *c_out_dn = static_cast<const int32_t *>(out_dn_buf.ptr);
    const float *ws_dn = w_down->scales.empty() ? nullptr : w_down->scales.data();
    dequant_i8_vendor_item(c_out_dn, vc_dn.slices.data(), vc_dn.slices_per_rk[0], 0, nk_dn, mb, max_m_dn,
                           use_sdk_dn, inline_inval_dn, sc_mid, ws_dn, c_batch, n_out, 0, n_out, false);
    return 0;
}

template <int GluOp>
static int run_moe_ffn_glu_i8_vendor_domain(freerknpu_device *device, int32_t domain, uint32_t cnt,
                                            const float *a, const freerknpu_weight *const *w_gate,
                                            const freerknpu_weight *const *w_up,
                                            const freerknpu_weight *const *w_down, float *const *outputs) {
    const uint32_t k_in = w_gate[0]->k, n_ff = w_gate[0]->n, n_out = w_down[0]->n;
    const uint32_t kp_in = int8_padded_depth(k_in);
    const uint32_t kp_dn = int8_padded_depth(n_ff);
    const uint32_t n_ff_p = align_up(n_ff), n_out_p = align_up(n_out);
    const uint64_t a_bytes = std::max(uint64_t(kp_in), uint64_t(cnt) * kp_dn);
    const uint64_t out_gu_bytes = uint64_t(2u * cnt) * n_ff_p * sizeof(int32_t);
    const uint64_t out_dn_bytes = uint64_t(cnt) * n_out_p * sizeof(int32_t);
    const uint64_t out_max = std::max(out_gu_bytes, out_dn_bytes);
    if (a_bytes > UINT32_MAX - page_bytes || out_max > UINT32_MAX - page_bytes)
        return -EOVERFLOW;

    buffer &in_buf = device->input_for(domain);
    buffer &out_buf = device->output_for(domain);
    if (int rc = device->prepare_write(in_buf, uint32_t(a_bytes), domain))
        return rc;
    if (int rc = device->reserve(out_buf, uint32_t(out_max), false, domain))
        return rc;
    if (int rc = device->sync(out_buf, true))
        return rc;

    float amax_in = 0.0f;
    if (!row_amax_finite(a, k_in, amax_in))
        return nonfinite_input;
    const float sc_in = (amax_in / 127.0f) > 1e-30f ? (amax_in / 127.0f) : 0.0f;
    const float inv_in = sc_in > 0.0f ? (1.0f / sc_in) : 0.0f;
    auto *a_base = static_cast<int8_t *>(in_buf.ptr);
    quantize_row_1d(a, k_in, kp_in, inv_in, a_base);
    const bool inline_cache = fast_cache_enabled;
    if (inline_cache) {
        for (uint32_t off = 0; off < kp_in; off += cache_line_bytes)
            cache_line_sync(a_base + off, true);
        CACHE_SYNC();
    } else {
        in_buf.active = kp_in;
        if (int rc = device->sync(in_buf, true))
            return rc;
    }

    auto submit_batch = [&](uint32_t per_core, uint32_t out_cols_p, uint32_t kp, auto get_task) -> int {
        const uint32_t cores = 3u;
        const uint32_t ntasks = per_core * cores;
        buffer &cmd_buf = device->commands.buf;
        buffer &tsk_buf = device->task_buf;
        if (int rc = device->reserve(cmd_buf, ntasks * command_bytes, false, domain))
            return rc;
        if (int rc = device->reserve(tsk_buf, ntasks * sizeof(vendor_task), true, domain))
            return rc;
        memset(device->commands.key, 0, sizeof(device->commands.key));
        auto *words = static_cast<uint64_t *>(cmd_buf.ptr);
        auto *descs = static_cast<vendor_task *>(tsk_buf.ptr);
        for (uint32_t ci = 0, tid = 0; ci < cores; ++ci) {
            const auto part = split_columns(out_cols_p, ci, cores);
            for (uint32_t j = 0; j < per_core; ++j, ++tid) {
                uint32_t lhs = 0, rhs = 0, dst = 0;
                get_task(j, part.start, lhs, rhs, dst);
                const uint32_t cmd_addr = cmd_buf.dma + tid * command_bytes;
                const uint32_t next_cmd = j + 1 < per_core ? cmd_addr + command_bytes : 0;
                if (!emit_int8_task(words + size_t(tid) * command_words, 1, part.width, kp, lhs, rhs, dst,
                                    next_cmd, false, false, 0, 0, 0, false))
                    return -EOVERFLOW;
                vendor_task &desc = descs[tid];
                desc.flags = 0;
                desc.op_idx = 0;
                desc.enable_mask = task_enable_mask;
                desc.int_mask = task_interrupt_mask;
                desc.int_clear = task_interrupt_clear;
                desc.int_status = 0;
                desc.regcfg_amount = vendor_task_words;
                desc.regcfg_offset = 0;
                desc.regcmd_addr = cmd_addr;
            }
        }
        if (int rc = device->sync(cmd_buf, true))
            return rc;
        if (int rc = device->sync(tsk_buf, true))
            return rc;
        vendor_submit submit{};
        submit.flags = submit_flags;
        submit.timeout = submit_timeout_ms;
        submit.task_number = ntasks;
        submit.task_obj_addr = tsk_buf.object;
        submit.iommu_domain_id = uint32_t(domain);
        submit.core_mask = 7u;
        submit.fence_fd = -1;
        for (uint32_t ci = 0; ci < cores; ++ci) {
            submit.subcore_task[2 + ci].task_start = ci * per_core;
            submit.subcore_task[2 + ci].task_number = per_core;
        }
        if (int rc = drm_ioctl(device->fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
            device->submit_failed = true;
            return rc;
        }
        if (device->profile)
            ++device->submissions;
        return 0;
    };

    // Stage 1: all active experts' gate and up projections in one 3-core submit.
    if (int rc = submit_batch(2u * cnt, n_ff_p, kp_in,
                              [&](uint32_t j, uint32_t col, uint32_t &lhs, uint32_t &rhs, uint32_t &dst) {
                                  const uint32_t ei = j >> 1;
                                  const freerknpu_weight *wt = (j & 1u) ? w_up[ei] : w_gate[ei];
                                  lhs = in_buf.dma;
                                  rhs = wt->strips[0].dma + col * kp_in;
                                  dst = out_buf.dma + uint32_t((size_t(j) * n_ff_p + col) * sizeof(int32_t));
                              }))
        return rc;

    if (inline_cache) {
        cache_range_sync(out_buf.ptr, uint32_t(out_gu_bytes), false);
    } else {
        out_buf.active = uint32_t(out_gu_bytes);
        if (int rc = device->sync(out_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out = static_cast<const int32_t *>(out_buf.ptr);
    float sc_mid[16]{};
    alignas(16) float act[int8_max_slice_k];
    for (uint32_t ei = 0; ei < cnt; ++ei) {
        const int32_t *pg = c_out + size_t(2u * ei + 0u) * n_ff_p;
        const int32_t *pu = c_out + size_t(2u * ei + 1u) * n_ff_p;
        const float *wg = w_gate[ei]->scales.empty() ? nullptr : w_gate[ei]->scales.data();
        const float *wu = w_up[ei]->scales.empty() ? nullptr : w_up[ei]->scales.data();
        float amax = 0.0f;
        uint32_t col = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t vsa = vdupq_n_f32(sc_in);
        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
        for (; col + 8 <= n_ff; col += 8) {
            const float32x4_t vwg0 = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
            const float32x4_t vwu0 = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
            const float32x4_t vwg1 = wg ? vld1q_f32(wg + col + 4) : vdupq_n_f32(1.0f);
            const float32x4_t vwu1 = wu ? vld1q_f32(wu + col + 4) : vdupq_n_f32(1.0f);
            float32x4_t r0 =
                glu_mul_f32x4<GluOp>(vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + col)), vmulq_f32(vsa, vwg0)),
                                     vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + col)), vwu0));
            float32x4_t r1 =
                glu_mul_f32x4<GluOp>(vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + col + 4)), vmulq_f32(vsa, vwg1)),
                                     vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + col + 4)), vwu1));
            vst1q_f32(act + col, r0);
            vst1q_f32(act + col + 4, r1);
            vm0 = vmaxq_f32(vm0, vabsq_f32(r0));
            vm1 = vmaxq_f32(vm1, vabsq_f32(r1));
        }
        amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#endif
        for (; col < n_ff; ++col) {
            float g = float(pg[col]) * (sc_in * (wg ? wg[col] : 1.0f));
            float u = float(pu[col]) * (wu ? wu[col] : 1.0f);
            float v = glu_mul_scalar<GluOp>(g, u);
            act[col] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float sc = (amax * sc_in) / 127.0f;
        const float inv = sc > 1e-30f ? (sc_in / sc) : 0.0f;
        sc_mid[ei] = sc > 1e-30f ? sc : 0.0f;
        int8_t *dst_row = a_base + size_t(ei) * kp_dn;
        quantize_row_1d(act, n_ff, kp_dn, inv, dst_row);
        if (inline_cache) {
            for (uint32_t off = 0; off < kp_dn; off += cache_line_bytes)
                cache_line_sync(dst_row + off, true);
        }
    }
    if (inline_cache) {
        CACHE_SYNC();
    } else {
        in_buf.active = uint32_t(size_t(cnt) * kp_dn);
        if (int rc = device->sync(in_buf, true))
            return rc;
    }

    // Stage 2: all active experts' down projections in one 3-core submit.
    if (int rc = submit_batch(
            cnt, n_out_p, kp_dn, [&](uint32_t ei, uint32_t col, uint32_t &lhs, uint32_t &rhs, uint32_t &dst) {
                lhs = in_buf.dma + uint32_t(size_t(ei) * kp_dn);
                rhs = w_down[ei]->strips[0].dma + col * kp_dn;
                dst = out_buf.dma + uint32_t((size_t(ei) * n_out_p + col) * sizeof(int32_t));
            }))
        return rc;

    if (inline_cache) {
        cache_range_sync(out_buf.ptr, uint32_t(out_dn_bytes), false);
    } else {
        out_buf.active = uint32_t(out_dn_bytes);
        if (int rc = device->sync(out_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out_dn = static_cast<const int32_t *>(out_buf.ptr);
    for (uint32_t ei = 0; ei < cnt; ++ei) {
        const int32_t *src = c_out_dn + size_t(ei) * n_out_p;
        const float *ws_dn = w_down[ei]->scales.empty() ? nullptr : w_down[ei]->scales.data();
        dequant_row_1d(&src, 1, &sc_mid[ei], ws_dn, outputs[ei], n_out, false);
    }
    return 0;
}

template <int GluOp>
static int run_moe_ffn_glu_batched_i8_vendor_domain(freerknpu_device *device, int32_t domain, uint32_t cnt,
                                                    const uint32_t *m_per_expert, const float *const *inputs,
                                                    const freerknpu_weight *const *w_gate,
                                                    const freerknpu_weight *const *w_up,
                                                    const freerknpu_weight *const *w_down,
                                                    float *const *outputs) {
    const uint32_t k_in = w_gate[0]->k, n_ff = w_gate[0]->n, n_out = w_down[0]->n;
    const uint32_t kp_in = int8_padded_depth(k_in);
    const uint32_t kp_dn = int8_padded_depth(n_ff);
    const uint32_t n_ff_p = align_up(n_ff), n_out_p = align_up(n_out);

    struct expert_meta {
        uint32_t m_orig, m_pad;
        bool use_sdk;
        uint32_t sh_in, sw_in, sdb_in;
        uint32_t sh_dn, sw_dn, sdb_dn;
        size_t a_in_off, a_dn_off;
        size_t c_gu_off, c_dn_off;
        uint32_t row_off;
    };

    std::vector<expert_meta> meta(cnt);
    size_t a_in_total = 0, a_dn_total = 0, c_gu_total = 0, c_dn_total = 0;
    uint32_t total_rows = 0;
    for (uint32_t ei = 0; ei < cnt; ++ei) {
        auto &em = meta[ei];
        em.m_orig = m_per_expert[ei];
        em.use_sdk = em.m_orig >= 2u;
        em.m_pad = em.use_sdk ? std::max<uint32_t>(8u, (em.m_orig + 3u) & ~3u) : 1u;
        em.sh_in = em.sw_in = em.sdb_in = 0;
        em.sh_dn = em.sw_dn = em.sdb_dn = 0;
        if (em.use_sdk) {
            if (!pick_int8_sdk_hw(em.m_pad, kp_in, em.sh_in, em.sw_in, em.sdb_in) ||
                !pick_int8_sdk_hw(em.m_pad, kp_dn, em.sh_dn, em.sw_dn, em.sdb_dn))
                return -EINVAL;
        }
        em.a_in_off = a_in_total;
        em.a_dn_off = a_dn_total;
        em.c_gu_off = c_gu_total;
        em.c_dn_off = c_dn_total;
        em.row_off = total_rows;
        a_in_total += size_t(em.m_pad) * kp_in;
        a_dn_total += size_t(em.m_pad) * kp_dn;
        c_gu_total += size_t(2u) * em.m_pad * n_ff_p;
        c_dn_total += size_t(em.m_pad) * n_out_p;
        total_rows += em.m_pad;
    }

    const uint64_t a_bytes = std::max(uint64_t(a_in_total), uint64_t(a_dn_total));
    const uint64_t out_gu_bytes = uint64_t(c_gu_total) * sizeof(int32_t);
    const uint64_t out_dn_bytes = uint64_t(c_dn_total) * sizeof(int32_t);
    const uint64_t out_max = std::max(out_gu_bytes, out_dn_bytes);
    if (a_bytes > UINT32_MAX - page_bytes || out_max > UINT32_MAX - page_bytes)
        return -EOVERFLOW;

    buffer &in_buf = device->input_for(domain);
    buffer &out_buf = device->output_for(domain);
    if (int rc = device->prepare_write(in_buf, uint32_t(a_bytes), domain))
        return rc;
    if (int rc = device->reserve(out_buf, uint32_t(out_max), false, domain))
        return rc;
    if (int rc = device->sync(out_buf, true))
        return rc;

    std::vector<float> sc_in(total_rows, 0.0f);
    std::vector<float> sc_mid(total_rows, 0.0f);
    auto *a_base = static_cast<int8_t *>(in_buf.ptr);
    const bool inline_cache = fast_cache_enabled;

    int bad_input = 0;
    FAST_OMP(omp parallel for num_threads(transfer_threads) schedule(dynamic, 1) reduction(| : bad_input) if (cnt > 1))
    for (uint32_t ei = 0; ei < cnt; ++ei) {
        const auto &em = meta[ei];
        const float *x_in = inputs[ei];
        float inv_rows[128]{};
        for (uint32_t r = 0; r < em.m_orig; ++r) {
            float amax = 0.0f;
            if (!row_amax_finite(x_in + size_t(r) * k_in, k_in, amax)) {
                bad_input = 1;
                break;
            }
            const float sc = (amax / 127.0f) > 1e-30f ? (amax / 127.0f) : 0.0f;
            sc_in[em.row_off + r] = sc;
            inv_rows[r] = sc > 0.0f ? (1.0f / sc) : 0.0f;
        }
        if (bad_input)
            continue;
        int8_t *dst_a = a_base + em.a_in_off;
        if (em.use_sdk) {
            for (uint32_t r0 = 0; r0 < em.m_pad; r0 += 4) {
                const float *ar[4];
                float inv4[4];
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t rr = r0 + l;
                    ar[l] = rr < em.m_orig ? (x_in + size_t(rr) * k_in) : x_in;
                    inv4[l] = rr < em.m_orig ? inv_rows[rr] : 0.0f;
                }
                quantize_4rows_sdk(ar, inv4, k_in, kp_in, em.m_pad, r0, dst_a, inline_cache);
            }
        } else {
            quantize_row_1d(x_in, k_in, kp_in, inv_rows[0], dst_a);
            if (inline_cache) {
                for (uint32_t off = 0; off < kp_in; off += cache_line_bytes)
                    cache_line_sync(dst_a + off, true);
            }
        }
    }
    if (bad_input)
        return nonfinite_input;
    if (inline_cache) {
        CACHE_SYNC();
    } else {
        in_buf.active = uint32_t(a_in_total);
        if (int rc = device->sync(in_buf, true))
            return rc;
    }

    auto submit_batch = [&](uint32_t per_core, uint32_t out_cols_p, uint32_t kp, auto get_task) -> int {
        const uint32_t cores = 3u;
        const uint32_t ntasks = per_core * cores;
        buffer &cmd_buf = device->commands.buf;
        buffer &tsk_buf = device->task_buf;
        if (int rc = device->reserve(cmd_buf, ntasks * command_bytes, false, domain))
            return rc;
        if (int rc = device->reserve(tsk_buf, ntasks * sizeof(vendor_task), true, domain))
            return rc;
        memset(device->commands.key, 0, sizeof(device->commands.key));
        auto *words = static_cast<uint64_t *>(cmd_buf.ptr);
        auto *descs = static_cast<vendor_task *>(tsk_buf.ptr);
        for (uint32_t ci = 0, tid = 0; ci < cores; ++ci) {
            const auto part = split_columns(out_cols_p, ci, cores);
            for (uint32_t j = 0; j < per_core; ++j, ++tid) {
                uint32_t m_t = 0, lhs = 0, rhs = 0, dst = 0, sh = 0, sw = 0, sdb = 0;
                bool sdk = false;
                get_task(j, part.start, m_t, sdk, sh, sw, sdb, lhs, rhs, dst);
                const uint32_t cmd_addr = cmd_buf.dma + tid * command_bytes;
                const uint32_t next_cmd = j + 1 < per_core ? cmd_addr + command_bytes : 0;
                if (!emit_int8_task(words + size_t(tid) * command_words, m_t, part.width, kp, lhs, rhs, dst,
                                    next_cmd, false, sdk, sh, sw, sdb, false))
                    return -EOVERFLOW;
                vendor_task &desc = descs[tid];
                desc.flags = 0;
                desc.op_idx = 0;
                desc.enable_mask = task_enable_mask;
                desc.int_mask = task_interrupt_mask;
                desc.int_clear = task_interrupt_clear;
                desc.int_status = 0;
                desc.regcfg_amount = vendor_task_words;
                desc.regcfg_offset = 0;
                desc.regcmd_addr = cmd_addr;
            }
        }
        if (int rc = device->sync(cmd_buf, true))
            return rc;
        if (int rc = device->sync(tsk_buf, true))
            return rc;
        vendor_submit submit{};
        submit.flags = submit_flags;
        submit.timeout = submit_timeout_ms;
        submit.task_number = ntasks;
        submit.task_obj_addr = tsk_buf.object;
        submit.iommu_domain_id = uint32_t(domain);
        submit.core_mask = 7u;
        submit.fence_fd = -1;
        for (uint32_t ci = 0; ci < cores; ++ci) {
            submit.subcore_task[2 + ci].task_start = ci * per_core;
            submit.subcore_task[2 + ci].task_number = per_core;
        }
        if (int rc = drm_ioctl(device->fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
            device->submit_failed = true;
            return rc;
        }
        if (device->profile)
            ++device->submissions;
        return 0;
    };

    // Stage 1: all active experts' gate and up projections in one 3-core submit.
    if (int rc = submit_batch(2u * cnt, n_ff_p, kp_in,
                              [&](uint32_t j, uint32_t col, uint32_t &m_t, bool &sdk, uint32_t &sh,
                                  uint32_t &sw, uint32_t &sdb, uint32_t &lhs, uint32_t &rhs, uint32_t &dst) {
                                  const uint32_t ei = j >> 1;
                                  const bool is_up = (j & 1u) != 0;
                                  const auto &em = meta[ei];
                                  const freerknpu_weight *wt = is_up ? w_up[ei] : w_gate[ei];
                                  m_t = em.m_pad;
                                  sdk = em.use_sdk;
                                  sh = em.sh_in;
                                  sw = em.sw_in;
                                  sdb = em.sdb_in;
                                  lhs = in_buf.dma + uint32_t(em.a_in_off);
                                  rhs = wt->strips[0].dma + col * kp_in;
                                  const size_t dst_el = em.c_gu_off +
                                                        (is_up ? size_t(em.m_pad) * n_ff_p : 0u) +
                                                        (sdk ? size_t(col) * em.m_pad : size_t(col));
                                  dst = out_buf.dma + uint32_t(dst_el * sizeof(int32_t));
                              }))
        return rc;

    if (!inline_cache) {
        out_buf.active = uint32_t(out_gu_bytes);
        if (int rc = device->sync(out_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out = static_cast<const int32_t *>(out_buf.ptr);
    FAST_OMP(omp parallel num_threads(transfer_threads) if (cnt > 1)) {
        alignas(16) float act4[4][int8_max_slice_k];
        FAST_OMP(omp for schedule(dynamic, 1))
        for (uint32_t ei = 0; ei < cnt; ++ei) {
            const auto &em = meta[ei];
            const int32_t *pg_base = c_out + em.c_gu_off;
            const int32_t *pu_base = pg_base + size_t(em.m_pad) * n_ff_p;
            const float *wg = w_gate[ei]->scales.empty() ? nullptr : w_gate[ei]->scales.data();
            const float *wu = w_up[ei]->scales.empty() ? nullptr : w_up[ei]->scales.data();
            int8_t *dst_a = a_base + em.a_dn_off;
            if (inline_cache) {
                cache_range_sync(const_cast<int32_t *>(pg_base),
                                 uint32_t(size_t(2u) * em.m_pad * n_ff_p * sizeof(int32_t)), false);
            }
            if (em.use_sdk) {
                for (uint32_t r0 = 0; r0 < em.m_pad; r0 += 4) {
                    const uint32_t r_valid = r0 < em.m_orig ? min_u32(4u, em.m_orig - r0) : 0u;
                    float mv[4] = {};
                    if (r_valid > 0) {
                        const float s0_in = sc_in[em.row_off + r0 + 0];
                        const float s1_in = sc_in[em.row_off + r0 + 1];
                        const float s2_in = sc_in[em.row_off + r0 + 2];
                        const float s3_in = sc_in[em.row_off + r0 + 3];
                        uint32_t col = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const float32x4_t vs0 = vdupq_n_f32(s0_in), vs1 = vdupq_n_f32(s1_in);
                        const float32x4_t vs2 = vdupq_n_f32(s2_in), vs3 = vdupq_n_f32(s3_in);
                        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                        float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
                        for (; col + 4 <= n_ff; col += 4) {
                            const float32x4_t vwg = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
                            const float32x4_t vwu = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
                            const size_t base_off = (size_t(col >> 2) * em.m_pad + r0) * 4;
                            const int32_t *pg = pg_base + base_off;
                            const int32_t *pu = pu_base + base_off;
                            float32x4_t r_0 = glu_mul_f32x4<GluOp>(
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 0)), vmulq_f32(vs0, vwg)),
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 0)), vmulq_f32(vs0, vwu)));
                            float32x4_t r_1 = glu_mul_f32x4<GluOp>(
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 4)), vmulq_f32(vs1, vwg)),
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 4)), vmulq_f32(vs1, vwu)));
                            float32x4_t r_2 = glu_mul_f32x4<GluOp>(
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 8)), vmulq_f32(vs2, vwg)),
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 8)), vmulq_f32(vs2, vwu)));
                            float32x4_t r_3 = glu_mul_f32x4<GluOp>(
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 12)), vmulq_f32(vs3, vwg)),
                                vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 12)), vmulq_f32(vs3, vwu)));
                            vst1q_f32(act4[0] + col, r_0);
                            vst1q_f32(act4[1] + col, r_1);
                            vst1q_f32(act4[2] + col, r_2);
                            vst1q_f32(act4[3] + col, r_3);
                            vm0 = vmaxq_f32(vm0, vabsq_f32(r_0));
                            vm1 = vmaxq_f32(vm1, vabsq_f32(r_1));
                            vm2 = vmaxq_f32(vm2, vabsq_f32(r_2));
                            vm3 = vmaxq_f32(vm3, vabsq_f32(r_3));
                        }
                        mv[0] = vmaxvq_f32(vm0);
                        mv[1] = vmaxvq_f32(vm1);
                        mv[2] = vmaxvq_f32(vm2);
                        mv[3] = vmaxvq_f32(vm3);
#endif
                        for (; col < n_ff; ++col) {
                            const size_t off_el = (size_t(col >> 2) * em.m_pad + r0) * 4 + (col & 3u);
                            const float wgc = wg ? wg[col] : 1.0f, wuc = wu ? wu[col] : 1.0f;
                            for (uint32_t l = 0; l < 4; ++l) {
                                const float sin_l = sc_in[em.row_off + r0 + l];
                                float g = float(pg_base[off_el + size_t(l) * 4]) * (sin_l * wgc);
                                float u = float(pu_base[off_el + size_t(l) * 4]) * (sin_l * wuc);
                                float v = glu_mul_scalar<GluOp>(g, u);
                                act4[l][col] = v;
                                mv[l] = std::max(mv[l], std::fabs(v));
                            }
                        }
                    } else {
                        memset(act4[0], 0, size_t(n_ff) * sizeof(float));
                    }
                    float inv_q[4]{};
                    const float *ar[4] = {act4[0], act4[1], act4[2], act4[3]};
                    for (uint32_t l = 0; l < 4; ++l) {
                        if (r0 + l >= em.m_orig) {
                            ar[l] = act4[0];
                            sc_mid[em.row_off + r0 + l] = 0.0f;
                            inv_q[l] = 0.0f;
                            continue;
                        }
                        const float sc = mv[l] / 127.0f;
                        if (sc > 1e-30f) {
                            sc_mid[em.row_off + r0 + l] = sc;
                            inv_q[l] = 1.0f / sc;
                        } else {
                            sc_mid[em.row_off + r0 + l] = 0.0f;
                            inv_q[l] = 0.0f;
                        }
                    }
                    quantize_4rows_sdk(ar, inv_q, n_ff, kp_dn, em.m_pad, r0, dst_a, inline_cache);
                }
            } else {
                const float sin0 = sc_in[em.row_off];
                float amax = 0.0f;
                uint32_t col = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vsa = vdupq_n_f32(sin0);
                float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                for (; col + 8 <= n_ff; col += 8) {
                    const float32x4_t vwg0 = wg ? vld1q_f32(wg + col) : vdupq_n_f32(1.0f);
                    const float32x4_t vwu0 = wu ? vld1q_f32(wu + col) : vdupq_n_f32(1.0f);
                    const float32x4_t vwg1 = wg ? vld1q_f32(wg + col + 4) : vdupq_n_f32(1.0f);
                    const float32x4_t vwu1 = wu ? vld1q_f32(wu + col + 4) : vdupq_n_f32(1.0f);
                    float32x4_t r0 = glu_mul_f32x4<GluOp>(
                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg_base + col)), vmulq_f32(vsa, vwg0)),
                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu_base + col)), vmulq_f32(vsa, vwu0)));
                    float32x4_t r1 = glu_mul_f32x4<GluOp>(
                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg_base + col + 4)), vmulq_f32(vsa, vwg1)),
                        vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu_base + col + 4)), vmulq_f32(vsa, vwu1)));
                    vst1q_f32(act4[0] + col, r0);
                    vst1q_f32(act4[0] + col + 4, r1);
                    vm0 = vmaxq_f32(vm0, vabsq_f32(r0));
                    vm1 = vmaxq_f32(vm1, vabsq_f32(r1));
                }
                amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#endif
                for (; col < n_ff; ++col) {
                    float g = float(pg_base[col]) * (sin0 * (wg ? wg[col] : 1.0f));
                    float u = float(pu_base[col]) * (sin0 * (wu ? wu[col] : 1.0f));
                    float v = glu_mul_scalar<GluOp>(g, u);
                    act4[0][col] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                const float sc = amax / 127.0f;
                const float inv = sc > 1e-30f ? (1.0f / sc) : 0.0f;
                sc_mid[em.row_off] = sc > 1e-30f ? sc : 0.0f;
                quantize_row_1d(act4[0], n_ff, kp_dn, inv, dst_a);
                if (inline_cache) {
                    for (uint32_t off = 0; off < kp_dn; off += cache_line_bytes)
                        cache_line_sync(dst_a + off, true);
                }
            }
        }
    }
    if (inline_cache) {
        CACHE_SYNC();
    } else {
        in_buf.active = uint32_t(a_dn_total);
        if (int rc = device->sync(in_buf, true))
            return rc;
    }

    // Stage 2: all active experts' down projections in one 3-core submit.
    if (int rc = submit_batch(cnt, n_out_p, kp_dn,
                              [&](uint32_t ei, uint32_t col, uint32_t &m_t, bool &sdk, uint32_t &sh,
                                  uint32_t &sw, uint32_t &sdb, uint32_t &lhs, uint32_t &rhs, uint32_t &dst) {
                                  const auto &em = meta[ei];
                                  m_t = em.m_pad;
                                  sdk = em.use_sdk;
                                  sh = em.sh_dn;
                                  sw = em.sw_dn;
                                  sdb = em.sdb_dn;
                                  lhs = in_buf.dma + uint32_t(em.a_dn_off);
                                  rhs = w_down[ei]->strips[0].dma + col * kp_dn;
                                  const size_t dst_el =
                                      em.c_dn_off + (sdk ? size_t(col) * em.m_pad : size_t(col));
                                  dst = out_buf.dma + uint32_t(dst_el * sizeof(int32_t));
                              }))
        return rc;

    if (!inline_cache) {
        out_buf.active = uint32_t(out_dn_bytes);
        if (int rc = device->sync(out_buf, false)) {
            device->submit_failed = true;
            return rc;
        }
    }

    const auto *c_out_dn = static_cast<const int32_t *>(out_buf.ptr);
    FAST_OMP(omp parallel for num_threads(transfer_threads) schedule(dynamic, 1) if (cnt > 1))
    for (uint32_t ei = 0; ei < cnt; ++ei) {
        const auto &em = meta[ei];
        const int32_t *src = c_out_dn + em.c_dn_off;
        const float *ws_dn = w_down[ei]->scales.empty() ? nullptr : w_down[ei]->scales.data();
        if (inline_cache) {
            cache_range_sync(const_cast<int32_t *>(src),
                             uint32_t(size_t(em.m_pad) * n_out_p * sizeof(int32_t)), false);
        }
        if (em.use_sdk) {
            for (uint32_t r = 0; r < em.m_orig; ++r) {
                const float sa = sc_mid[em.row_off + r];
                float *dst_r = outputs[ei] + size_t(r) * n_out;
                uint32_t col = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vsa = vdupq_n_f32(sa);
                for (; col + 4 <= n_out; col += 4) {
                    const float32x4_t vw = ws_dn ? vld1q_f32(ws_dn + col) : vdupq_n_f32(1.0f);
                    const int32_t *p = src + (size_t(col >> 2) * em.m_pad + r) * 4;
                    vst1q_f32(dst_r + col, vmulq_f32(vcvtq_f32_s32(vld1q_s32(p)), vmulq_f32(vsa, vw)));
                }
#endif
                for (; col < n_out; ++col) {
                    const size_t off_el = (size_t(col >> 2) * em.m_pad + r) * 4 + (col & 3u);
                    dst_r[col] = float(src[off_el]) * (sa * (ws_dn ? ws_dn[col] : 1.0f));
                }
            }
        } else {
            dequant_row_1d(&src, 1, &sc_mid[em.row_off], ws_dn, outputs[ei], n_out, false);
        }
    }
    return 0;
}

static int run_i8_rocket(freerknpu_device *device, uint32_t m_batch, uint32_t n, uint32_t k,
                         const float *a_batch, const int8_t *w, const freerknpu_weight *packed,
                         const float *w_scale, float *c_batch) {
    const uint32_t sk = int8_slice_k(k);
    const uint32_t nk = 1u + (k - 1u) / sk;
    const uint32_t strip_n = 12288u;
    const uint32_t n_strips = 1u + (n - 1u) / strip_n;
    const uint32_t stride = device->lanes(n);
    const uint32_t copies = device->shared_vm ? 1u : stride;
    std::vector<float> scales_a(m_batch);

    for (uint32_t ki = 0; ki < nk; ++ki) {
        const uint32_t k0 = ki * sk;
        const uint32_t kl = min_u32(sk, k - k0);
        const uint32_t kp = int8_padded_depth(kl);
        const uint32_t max_m = kp <= 2048u ? 128u : 64u;
        const uint32_t n_rtiles = (m_batch + max_m - 1u) / max_m;
        if (n_rtiles > max_rocket_tasks)
            return -EINVAL;
        bool use_sdk = true;
        for (uint32_t ri = 0; ri < n_rtiles && use_sdk; ++ri) {
            uint32_t sh, sw, sdb;
            if (!pick_int8_sdk_hw(min_u32(max_m, m_batch - ri * max_m), kp, sh, sw, sdb))
                use_sdk = false;
        }

        int8_t *inputs[3]{};
        for (uint32_t i = 0; i < copies; ++i) {
            auto &ctx = device->lane(i);
            if (int rc = ctx.prepare_write(ctx.input_buf, m_batch * kp))
                return rc;
            inputs[i] = static_cast<int8_t *>(ctx.input_buf.ptr);
        }
        int bad = 0;
        if (use_sdk) {
            for (uint32_t blk = 0; blk < m_batch / 4u; ++blk) {
                const uint32_t r_abs = blk * 4u, ri = r_abs / max_m, r0 = ri * max_m;
                const uint32_t mr = min_u32(max_m, m_batch - r0), rb = r_abs - r0;
                const float *xr[4];
                float inv[4];
                for (uint32_t l = 0; l < 4; ++l) {
                    xr[l] = a_batch + size_t(r_abs + l) * k + k0;
                    float amax = 0.0f;
                    if (!row_amax_finite(xr[l], kl, amax)) {
                        bad = 1;
                        break;
                    }
                    float sc = amax / 127.0f;
                    scales_a[r_abs + l] = sc > 1e-30f ? sc : 0.0f;
                    inv[l] = sc > 1e-30f ? 1.0f / sc : 0.0f;
                }
                if (bad)
                    break;
                quantize_4rows_sdk(xr, inv, kl, kp, mr, rb, inputs[0] + size_t(r0) * kp, false);
            }
        } else {
            for (uint32_t r = 0; r < m_batch; ++r) {
                const float *xr = a_batch + size_t(r) * k + k0;
                float amax = 0.0f;
                if (!row_amax_finite(xr, kl, amax)) {
                    bad = 1;
                    break;
                }
                float sc = amax / 127.0f;
                scales_a[r] = sc > 1e-30f ? sc : 0.0f;
                quantize_row_1d(xr, kl, kp, sc > 1e-30f ? 1.0f / sc : 0.0f, inputs[0] + size_t(r) * kp);
            }
        }
        if (bad)
            return nonfinite_input;
        for (uint32_t lane = 1; lane < copies; ++lane)
            memcpy(inputs[lane], inputs[0], size_t(m_batch) * kp);
        if (int rc = device->sync_inputs(stride, true))
            return rc;

        for (uint32_t s = 0; s < n_strips; ++s) {
            const uint32_t n0 = s * strip_n;
            const uint32_t chunk = min_u32(strip_n, n - n0);
            const uint32_t lanes = device->lanes(chunk);
            const uint32_t base = (ki * n_strips + s) * stride;
            column_range cols[3]{};
            rocket_job jobs[3]{};
            uint32_t queued = 0;
            int rc = 0;
            for (; queued < lanes; ++queued) {
                auto &ctx = device->lane(queued);
                cols[queued] = split_columns(chunk, queued, lanes);
                const uint32_t w_np = align_up(cols[queued].width);
                if (!packed) {
                    if ((rc = pack_weights_i8(ctx, ctx.weight_buf, cols[queued].width, kl, kp, k,
                                              w + size_t(n0 + cols[queued].start) * k + k0)))
                        break;
                }
                const auto &input = device->shared_vm ? device->input_buf : ctx.input_buf;
                const auto &weight = packed ? packed->strips[base + queued] : ctx.weight_buf;
                if ((rc = ctx.reserve(ctx.output_buf, m_batch * w_np * sizeof(int32_t))))
                    break;
                if ((rc = ctx.reserve(ctx.commands.buf, n_rtiles * command_bytes)))
                    break;
                if ((rc = ctx.sync(ctx.output_buf, true)))
                    break;
                if (ctx.commands.buf.device_owned && (rc = ctx.sync(ctx.commands.buf, false)))
                    break;
                memset(ctx.commands.key, 0, sizeof(ctx.commands.key));
                auto *words = static_cast<uint64_t *>(ctx.commands.buf.ptr);
                for (uint32_t ri = 0; ri < n_rtiles; ++ri) {
                    const uint32_t r0 = ri * max_m, mr = min_u32(max_m, m_batch - r0);
                    uint32_t sh = 0, sw = 0, sdb = 0;
                    if (use_sdk)
                        pick_int8_sdk_hw(mr, kp, sh, sw, sdb);
                    const uint32_t cmd_addr = ctx.commands.buf.dma + ri * command_bytes;
                    const uint32_t next_cmd =
                        device->chained && ri + 1 < n_rtiles ? cmd_addr + command_bytes : 0;
                    if (!emit_int8_task(words + size_t(ri) * command_words, mr, w_np, kp, input.dma + r0 * kp,
                                        weight.dma, ctx.output_buf.dma + r0 * w_np * sizeof(int32_t),
                                        next_cmd, true, use_sdk, sh, sw, sdb, false)) {
                        rc = -EOVERFLOW;
                        break;
                    }
                    ctx.commands.tasks[ri].regcmd = cmd_addr;
                    ctx.commands.tasks[ri].regcmd_count = command_words;
                }
                if (rc)
                    break;
                if ((rc = ctx.sync(ctx.commands.buf, true)))
                    break;
                ctx.input_handles[0] = ctx.commands.buf.handle;
                ctx.input_handles[1] = input.handle;
                ctx.input_handles[2] = weight.handle;
                jobs[queued].tasks = uintptr_t(ctx.commands.tasks);
                jobs[queued].in_bo_handles = uintptr_t(ctx.input_handles);
                jobs[queued].out_bo_handles = uintptr_t(&ctx.output_buf.handle);
                jobs[queued].task_count = n_rtiles;
                jobs[queued].task_struct_size = sizeof(rocket_task);
                jobs[queued].in_bo_handle_count = 3;
                jobs[queued].out_bo_handle_count = 1;
                if (!device->shared_vm) {
                    rocket_submit submit{uintptr_t(&jobs[queued]), 1, sizeof(rocket_job), 0};
                    if ((rc = drm_ioctl(ctx.fd, _IOW('d', 0x41, rocket_submit), &submit))) {
                        ctx.submit_failed = true;
                        break;
                    }
                    if (ctx.profile)
                        ++ctx.submissions;
                }
            }
            if (device->shared_vm) {
                if (rc)
                    return rc;
                rocket_submit submit{uintptr_t(jobs), lanes, sizeof(rocket_job),
                                     device->chained ? rocket_chain : 0};
                if (int err = drm_ioctl(device->fd, rocket_parallel, &submit)) {
                    for (uint32_t i = 0; i < 3; ++i)
                        device->lane(i).submit_failed = true;
                    return err;
                }
                if (device->profile)
                    for (uint32_t i = 0; i < lanes; ++i)
                        ++device->lane(i).submissions;
            }
            for (uint32_t i = 0; i < queued; ++i) {
                auto &ctx = device->lane(i);
                if (ctx.output_buf.device_owned) {
                    int wrc = ctx.sync(ctx.output_buf, false);
                    if (wrc) {
                        ctx.submit_failed = true;
                        if (!rc)
                            rc = wrc;
                        continue;
                    }
                }
                if (rc)
                    continue;
                const auto *c_out = static_cast<const int32_t *>(ctx.output_buf.ptr);
                const uint32_t c_start = n0 + cols[i].start, c_w = cols[i].width, w_np = align_up(c_w);
                const float *ws = packed
                                      ? (packed->scales.empty() ? nullptr : packed->scales.data() + c_start)
                                      : (w_scale ? w_scale + c_start : nullptr);
                if (use_sdk) {
                    for (uint32_t blk = 0; blk < m_batch / 4u; ++blk) {
                        const uint32_t r_abs = blk * 4u, ri = r_abs / max_m, r0 = ri * max_m;
                        const uint32_t mr = min_u32(max_m, m_batch - r0), rb = r_abs - r0;
                        float sa[4][4] = {
                            {scales_a[r_abs], scales_a[r_abs + 1], scales_a[r_abs + 2], scales_a[r_abs + 3]}};
                        float *drow[4] = {c_batch + size_t(r_abs) * n + c_start,
                                          c_batch + size_t(r_abs + 1) * n + c_start,
                                          c_batch + size_t(r_abs + 2) * n + c_start,
                                          c_batch + size_t(r_abs + 3) * n + c_start};
                        const int32_t *srcs[1] = {c_out + size_t(r0) * w_np};
                        dequant_4rows_sdk(srcs, 1, sa, ws, drow, mr, rb, c_w, ki > 0);
                    }
                } else {
                    for (uint32_t r = 0; r < m_batch; ++r) {
                        const int32_t *srcs[1] = {c_out + size_t(r) * w_np};
                        dequant_row_1d(srcs, 1, &scales_a[r], ws, c_batch + size_t(r) * n + c_start, c_w,
                                       ki > 0);
                    }
                }
            }
            if (rc)
                return rc;
        }
    }
    return 0;
}

static int multiply_i8(freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const float *a,
                       const int8_t *w, const freerknpu_weight *packed, const float *w_scale, float *c) {
    if (!device || !a || !c || !freerknpu_supports_matmul(m, n, k))
        return -EINVAL;
    if (!packed && w_scale) {
        for (uint32_t i = 0; i < n; ++i)
            if (!std::isfinite(w_scale[i]))
                return -ERANGE;
    }
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        if (device->lock_per_submit) {
            std::lock_guard<std::mutex> session_guard(vendor_session_lock);
            if (exclusive_sessions)
                return -EBUSY;
        }
        shared_submit_guard submit_guard;
        if (device->lock_per_submit) {
            if (int rc = submit_guard.acquire())
                return rc;
            if (int rc = lock_fd(device->fd, LOCK_EX))
                return rc;
        }
        int rc = 0;
        const uint32_t sk = int8_slice_k(k);
        const uint32_t max_kp = k > sk ? sk : int8_padded_depth(k);
        const uint32_t tile_m = max_kp <= 2048u ? 128u : 64u;
        const uint32_t batch_cap = device->use_rocket ? min_u32(512u, max_rocket_tasks * tile_m) : tile_m;
        for (uint32_t row = 0; row < m && !rc;) {
            uint32_t left = m - row;
            uint32_t mb = min_u32(left, batch_cap);
            // Keep SDK-eligible prefix separated from a tiny unaligned tail (<8 or odd).
            if (left > tile_m && (mb & 3u) != 0)
                mb &= ~3u;
            if (device->use_rocket)
                rc = run_i8_rocket(device, mb, n, k, a + size_t(row) * k, w, packed, w_scale,
                                   c + size_t(row) * n);
            else
                rc = run_i8_vendor(device, mb, n, k, a + size_t(row) * k, w, packed, w_scale,
                                   c + size_t(row) * n);
            row += mb;
        }
        int sync_rc = device->sync_inputs(device->lanes(n), false);
        if (sync_rc && rc >= 0)
            rc = sync_rc;
        if (device->lock_per_submit) {
            int unlock_rc = lock_fd(device->fd, LOCK_UN);
            if (!rc && unlock_rc)
                rc = unlock_rc;
        }
        device->failed = rc < 0;
        if (!rc && device->profile)
            ++device->matmuls;
        return rc == nonfinite_input ? -ERANGE : rc;
    } catch (...) {
        return -EIO;
    }
}

int freerknpu_matmul_i8(freerknpu_device *device, uint32_t m, uint32_t n, uint32_t k, const float *a,
                        const int8_t *w, const float *w_scale, float *c) {
    return !w || !valid_k(k) || !valid_n(n, k) ? -EINVAL
                                               : multiply_i8(device, m, n, k, a, w, nullptr, w_scale, c);
}

int freerknpu_matmul_prepared_i8(freerknpu_device *device, uint32_t m, const float *a,
                                 const freerknpu_weight *w, float *c) {
    return !w || w->dev != device || !w->int8 ? -EINVAL
                                              : multiply_i8(device, m, w->n, w->k, a, nullptr, w, nullptr, c);
}

int freerknpu_matmul_prepared_i8_multi(freerknpu_device *device, uint32_t m, const float *a, uint32_t count,
                                       const freerknpu_weight *const *weights, float *const *outputs) {
    if (!device || !a || !weights || !outputs || !count || count > 4u)
        return -EINVAL;
    if (count == 1u)
        return freerknpu_matmul_prepared_i8(device, m, a, weights[0], outputs[0]);
    const uint32_t k = weights[0] ? weights[0]->k : 0;
    uint64_t sum_np = 0;
    bool can_chain = !device->use_rocket;
    for (uint32_t i = 0; i < count; ++i) {
        const auto *w = weights[i];
        if (!w || w->dev != device || !w->int8 || w->k != k || !outputs[i] ||
            !freerknpu_supports_matmul(m, w->n, k))
            return -EINVAL;
        const uint32_t np = align_up(w->n);
        if (w->n > w->i8_strip_n || np < 96u || w->domain != weights[0]->domain)
            can_chain = false;
        sum_np += np;
    }
    const uint32_t sk = int8_slice_k(k);
    const uint32_t nk = 1u + (k - 1u) / sk;
    const uint32_t max_kp = k > sk ? sk : int8_padded_depth(k);
    const uint32_t tile_m = max_kp <= 2048u ? 128u : 64u;
    if (!can_chain || sum_np * nk * min_u32(m, tile_m) * sizeof(int32_t) > int8_max_output_bytes) {
        for (uint32_t i = 0; i < count; ++i) {
            if (int rc = freerknpu_matmul_prepared_i8(device, m, a, weights[i], outputs[i]))
                return rc;
        }
        return 0;
    }
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        if (device->lock_per_submit) {
            std::lock_guard<std::mutex> session_guard(vendor_session_lock);
            if (exclusive_sessions)
                return -EBUSY;
        }
        shared_submit_guard submit_guard;
        if (device->lock_per_submit) {
            if (int rc = submit_guard.acquire())
                return rc;
            if (int rc = lock_fd(device->fd, LOCK_EX))
                return rc;
        }
        int rc = 0;
        for (uint32_t row = 0; row < m && !rc;) {
            uint32_t left = m - row;
            uint32_t mb = min_u32(left, tile_m);
            if (left > tile_m && (mb & 3u) != 0)
                mb &= ~3u;
            float *out_row[4];
            for (uint32_t i = 0; i < count; ++i)
                out_row[i] = outputs[i] + size_t(row) * weights[i]->n;
            rc = run_i8_vendor_multi(device, mb, k, a + size_t(row) * k, count, weights, out_row);
            row += mb;
        }
        if (device->lock_per_submit) {
            int unlock_rc = lock_fd(device->fd, LOCK_UN);
            if (!rc && unlock_rc)
                rc = unlock_rc;
        }
        device->failed = rc < 0;
        if (!rc && device->profile)
            device->matmuls += count;
        return rc == nonfinite_input ? -ERANGE : rc;
    } catch (...) {
        return -EIO;
    }
}

int freerknpu_ffn_glu_i8(freerknpu_device *device, uint32_t m, const float *a, const freerknpu_weight *w_gate,
                         const freerknpu_weight *w_up, const freerknpu_weight *w_down, int glu_op, float *c) {
    if (!device || !a || !c || !w_gate || !w_up || !w_down || w_gate->dev != device || w_up->dev != device ||
        w_down->dev != device || !w_gate->int8 || !w_up->int8 || !w_down->int8 || w_gate->k != w_up->k ||
        w_gate->n != w_up->n || w_down->k != w_gate->n ||
        (glu_op != FREERKNPU_GLU_SWIGLU && glu_op != FREERKNPU_GLU_GEGLU &&
         glu_op != FREERKNPU_GLU_GEGLU_ERF) ||
        !freerknpu_supports_matmul(m, w_gate->n, w_gate->k) ||
        !freerknpu_supports_matmul(m, w_down->n, w_down->k))
        return -EINVAL;

    const uint32_t k_in = w_gate->k, n_ff = w_gate->n, n_out = w_down->n;
    const uint32_t sk_gu = int8_slice_k(k_in);
    const uint32_t nk_gu = 1u + (k_in - 1u) / sk_gu;
    const uint32_t kp_in = k_in > sk_gu ? sk_gu : int8_padded_depth(k_in);
    const uint32_t tile_m = kp_in <= 2048u ? 128u : 64u;
    const uint32_t sk_dn = int8_slice_k(n_ff);
    const uint32_t nk_dn = 1u + (n_ff - 1u) / sk_dn;
    const bool can_fuse =
        !device->use_rocket && w_gate->domain == w_up->domain && nk_gu <= int8_max_slices &&
        nk_dn <= int8_max_slices && n_ff <= w_gate->i8_strip_n && n_out <= w_down->i8_strip_n &&
        align_up(n_ff) >= 96u && align_up(n_out) >= 96u &&
        uint64_t(2u) * nk_gu * min_u32(m, tile_m) * align_up(n_ff) * sizeof(int32_t) <=
            int8_max_output_bytes &&
        uint64_t(nk_dn) * min_u32(m, tile_m) * align_up(n_out) * sizeof(int32_t) <= int8_max_output_bytes;

    auto run_fallback = [&](uint32_t row, uint32_t mb) -> int {
        std::vector<float> g(size_t(mb) * n_ff), u(size_t(mb) * n_ff);
        const freerknpu_weight *ws[2] = {w_gate, w_up};
        float *outs[2] = {g.data(), u.data()};
        if (int rc = freerknpu_matmul_prepared_i8_multi(device, mb, a + size_t(row) * k_in, 2, ws, outs))
            return rc;
        for (size_t idx = 0; idx < g.size(); ++idx)
            g[idx] = glu_op == FREERKNPU_GLU_GEGLU       ? geglu_mul_scalar(g[idx], u[idx])
                     : glu_op == FREERKNPU_GLU_GEGLU_ERF ? geglu_erf_mul_scalar(g[idx], u[idx])
                                                         : silu_mul_scalar(g[idx], u[idx]);
        return freerknpu_matmul_prepared_i8(device, mb, g.data(), w_down, c + size_t(row) * n_out);
    };

    if (!can_fuse) {
        try {
            return run_fallback(0, m);
        } catch (const std::bad_alloc &) {
            return -ENOMEM;
        }
    }

    try {
        uint32_t row = 0;
        while (row < m) {
            uint32_t left = m - row;
            uint32_t mb = min_u32(left, tile_m);
            if (left > tile_m && (mb & 3u) != 0)
                mb &= ~3u;
            uint32_t sh_t = 0, sw_t = 0, sdb_t = 0;
            const bool fused_batch = (mb == 1u) || pick_int8_sdk_hw(mb, kp_in, sh_t, sw_t, sdb_t);
            if (!fused_batch) {
                if (int rc = run_fallback(row, mb))
                    return rc;
                row += mb;
                continue;
            }
            int rc = 0;
            {
                std::lock_guard<std::mutex> guard(device->lock);
                if (device->failed)
                    return -EIO;
                if (device->lock_per_submit) {
                    std::lock_guard<std::mutex> session_guard(vendor_session_lock);
                    if (exclusive_sessions)
                        return -EBUSY;
                }
                shared_submit_guard submit_guard;
                if (device->lock_per_submit) {
                    if ((rc = submit_guard.acquire()) || (rc = lock_fd(device->fd, LOCK_EX)))
                        return rc;
                }
                rc = glu_op == FREERKNPU_GLU_GEGLU
                         ? run_ffn_glu_i8_vendor<FREERKNPU_GLU_GEGLU>(device, mb, a + size_t(row) * k_in,
                                                                      w_gate, w_up, w_down,
                                                                      c + size_t(row) * n_out)
                     : glu_op == FREERKNPU_GLU_GEGLU_ERF
                         ? run_ffn_glu_i8_vendor<FREERKNPU_GLU_GEGLU_ERF>(device, mb, a + size_t(row) * k_in,
                                                                          w_gate, w_up, w_down,
                                                                          c + size_t(row) * n_out)
                         : run_ffn_glu_i8_vendor<FREERKNPU_GLU_SWIGLU>(device, mb, a + size_t(row) * k_in,
                                                                       w_gate, w_up, w_down,
                                                                       c + size_t(row) * n_out);
                if (device->lock_per_submit) {
                    int unlock_rc = lock_fd(device->fd, LOCK_UN);
                    if (!rc && unlock_rc)
                        rc = unlock_rc;
                }
                device->failed = rc < 0;
                if (!rc && device->profile)
                    device->matmuls += 3;
            }
            if (rc)
                return rc == nonfinite_input ? -ERANGE : rc;
            row += mb;
        }
        return 0;
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        return -EIO;
    }
}

int freerknpu_ffn_swiglu_i8(freerknpu_device *device, uint32_t m, const float *a,
                            const freerknpu_weight *w_gate, const freerknpu_weight *w_up,
                            const freerknpu_weight *w_down, float *c) {
    return freerknpu_ffn_glu_i8(device, m, a, w_gate, w_up, w_down, FREERKNPU_GLU_SWIGLU, c);
}

int freerknpu_moe_ffn_glu_i8(freerknpu_device *device, uint32_t n_experts, const float *a,
                             const freerknpu_weight *const *w_gate, const freerknpu_weight *const *w_up,
                             const freerknpu_weight *const *w_down, int glu_op, float *const *outputs) {
    if (!device || !n_experts || !a || !w_gate || !w_up || !w_down || !outputs ||
        (glu_op != FREERKNPU_GLU_SWIGLU && glu_op != FREERKNPU_GLU_GEGLU &&
         glu_op != FREERKNPU_GLU_GEGLU_ERF))
        return -EINVAL;
    const uint32_t k_in = w_gate[0] ? w_gate[0]->k : 0;
    const uint32_t n_ff = w_gate[0] ? w_gate[0]->n : 0;
    const uint32_t n_out = w_down[0] ? w_down[0]->n : 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!w_gate[e] || !w_up[e] || !w_down[e] || !outputs[e] || w_gate[e]->dev != device ||
            w_up[e]->dev != device || w_down[e]->dev != device || !w_gate[e]->int8 || !w_up[e]->int8 ||
            !w_down[e]->int8 || w_gate[e]->k != k_in || w_up[e]->k != k_in || w_gate[e]->n != n_ff ||
            w_up[e]->n != n_ff || w_down[e]->k != n_ff || w_down[e]->n != n_out)
            return -EINVAL;
    }
    if (!freerknpu_supports_matmul(1, n_ff, k_in) || !freerknpu_supports_matmul(1, n_out, n_ff))
        return -EINVAL;

    const bool shape_ok = !device->use_rocket && k_in <= int8_max_slice_k && n_ff <= int8_max_slice_k &&
                          align_up(n_ff) >= 96u && align_up(n_out) >= 96u && align_up(n_out) <= 24384u;
    if (!shape_ok) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (int rc =
                    freerknpu_ffn_glu_i8(device, 1, a, w_gate[e], w_up[e], w_down[e], glu_op, outputs[e]))
                return rc;
        }
        return 0;
    }
    if (n_experts > 32u) {
        for (uint32_t base = 0; base < n_experts; base += 16u) {
            if (int rc = freerknpu_moe_ffn_glu_i8(device, min_u32(16u, n_experts - base), a, w_gate + base,
                                                  w_up + base, w_down + base, glu_op, outputs + base))
                return rc;
        }
        return 0;
    }

    // Group experts whose gate/up/down share one IOMMU domain into batches of up to 16.
    uint32_t done_mask = 0;
    for (uint32_t e0 = 0; e0 < n_experts; ++e0) {
        if (e0 < 32u && (done_mask & (1u << e0)))
            continue;
        const int32_t dom = w_gate[e0]->domain;
        const bool same_dom = w_up[e0]->domain == dom && w_down[e0]->domain == dom &&
                              n_ff <= w_gate[e0]->i8_strip_n && n_ff <= w_up[e0]->i8_strip_n &&
                              n_out <= w_down[e0]->i8_strip_n;
        if (!same_dom) {
            if (int rc =
                    freerknpu_ffn_glu_i8(device, 1, a, w_gate[e0], w_up[e0], w_down[e0], glu_op, outputs[e0]))
                return rc;
            if (e0 < 32u)
                done_mask |= 1u << e0;
            continue;
        }
        const freerknpu_weight *bg[16], *bu[16], *bd[16];
        float *bo[16];
        uint32_t cnt = 0;
        for (uint32_t e = e0; e < n_experts && cnt < 16u; ++e) {
            if (e < 32u && (done_mask & (1u << e)))
                continue;
            if (w_gate[e]->domain == dom && w_up[e]->domain == dom && w_down[e]->domain == dom &&
                n_ff <= w_gate[e]->i8_strip_n && n_ff <= w_up[e]->i8_strip_n &&
                n_out <= w_down[e]->i8_strip_n) {
                bg[cnt] = w_gate[e];
                bu[cnt] = w_up[e];
                bd[cnt] = w_down[e];
                bo[cnt] = outputs[e];
                ++cnt;
                if (e < 32u)
                    done_mask |= 1u << e;
            }
        }
        if (cnt == 1u) {
            if (int rc = freerknpu_ffn_glu_i8(device, 1, a, bg[0], bu[0], bd[0], glu_op, bo[0]))
                return rc;
            continue;
        }
        try {
            int rc = 0;
            {
                std::lock_guard<std::mutex> guard(device->lock);
                if (device->failed)
                    return -EIO;
                if (device->lock_per_submit) {
                    std::lock_guard<std::mutex> session_guard(vendor_session_lock);
                    if (exclusive_sessions)
                        return -EBUSY;
                }
                shared_submit_guard submit_guard;
                if (device->lock_per_submit) {
                    if ((rc = submit_guard.acquire()) || (rc = lock_fd(device->fd, LOCK_EX)))
                        return rc;
                }
                rc = glu_op == FREERKNPU_GLU_GEGLU ? run_moe_ffn_glu_i8_vendor_domain<FREERKNPU_GLU_GEGLU>(
                                                         device, dom, cnt, a, bg, bu, bd, bo)
                     : glu_op == FREERKNPU_GLU_GEGLU_ERF
                         ? run_moe_ffn_glu_i8_vendor_domain<FREERKNPU_GLU_GEGLU_ERF>(device, dom, cnt, a, bg,
                                                                                     bu, bd, bo)
                         : run_moe_ffn_glu_i8_vendor_domain<FREERKNPU_GLU_SWIGLU>(device, dom, cnt, a, bg, bu,
                                                                                  bd, bo);
                if (device->lock_per_submit) {
                    int unlock_rc = lock_fd(device->fd, LOCK_UN);
                    if (!rc && unlock_rc)
                        rc = unlock_rc;
                }
                device->failed = rc < 0;
                if (!rc && device->profile)
                    device->matmuls += 3u * cnt;
            }
            if (rc)
                return rc == nonfinite_input ? -ERANGE : rc;
        } catch (const std::bad_alloc &) {
            return -ENOMEM;
        } catch (...) {
            return -EIO;
        }
    }
    return 0;
}

int freerknpu_moe_ffn_glu_batched_i8(freerknpu_device *device, uint32_t n_experts,
                                     const uint32_t *m_per_expert, const float *const *inputs,
                                     const freerknpu_weight *const *w_gate,
                                     const freerknpu_weight *const *w_up,
                                     const freerknpu_weight *const *w_down, int glu_op,
                                     float *const *outputs) {
    if (!device || !n_experts || !m_per_expert || !inputs || !w_gate || !w_up || !w_down || !outputs ||
        (glu_op != FREERKNPU_GLU_SWIGLU && glu_op != FREERKNPU_GLU_GEGLU &&
         glu_op != FREERKNPU_GLU_GEGLU_ERF))
        return -EINVAL;
    const uint32_t k_in = w_gate[0] ? w_gate[0]->k : 0;
    const uint32_t n_ff = w_gate[0] ? w_gate[0]->n : 0;
    const uint32_t n_out = w_down[0] ? w_down[0]->n : 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (!m_per_expert[e] || !inputs[e] || !w_gate[e] || !w_up[e] || !w_down[e] || !outputs[e] ||
            w_gate[e]->dev != device || w_up[e]->dev != device || w_down[e]->dev != device ||
            !w_gate[e]->int8 || !w_up[e]->int8 || !w_down[e]->int8 || w_gate[e]->k != k_in ||
            w_up[e]->k != k_in || w_gate[e]->n != n_ff || w_up[e]->n != n_ff || w_down[e]->k != n_ff ||
            w_down[e]->n != n_out || !freerknpu_supports_matmul(m_per_expert[e], n_ff, k_in) ||
            !freerknpu_supports_matmul(m_per_expert[e], n_out, n_ff))
            return -EINVAL;
    }

    const uint32_t kp_in = int8_padded_depth(k_in);
    const uint32_t kp_dn = int8_padded_depth(n_ff);
    const uint32_t kp_max = std::max(kp_in, kp_dn);
    const uint32_t max_m = min_u32(128u, (262144u / kp_max) & ~3u);
    const uint32_t n_ff_p = align_up(n_ff), n_out_p = align_up(n_out);
    const bool shape_ok = !device->use_rocket && k_in <= int8_max_slice_k && n_ff <= int8_max_slice_k &&
                          n_ff_p >= 96u && n_out_p >= 96u && n_ff_p <= 12288u && n_out_p <= 12288u &&
                          split_columns(n_ff_p, 2, 3).width <= 4096u &&
                          split_columns(n_out_p, 2, 3).width <= 4096u && max_m >= 8u;
    if (!shape_ok) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (int rc = freerknpu_ffn_glu_i8(device, m_per_expert[e], inputs[e], w_gate[e], w_up[e],
                                              w_down[e], glu_op, outputs[e]))
                return rc;
        }
        return 0;
    }

    std::vector<uint8_t> done(n_experts, 0);
    for (uint32_t e0 = 0; e0 < n_experts; ++e0) {
        if (done[e0])
            continue;
        const int32_t dom = w_gate[e0]->domain;
        const auto can_batch = [&](uint32_t e) {
            return m_per_expert[e] <= max_m && w_gate[e]->domain == dom && w_up[e]->domain == dom &&
                   w_down[e]->domain == dom && n_ff <= w_gate[e]->i8_strip_n && n_ff <= w_up[e]->i8_strip_n &&
                   n_out <= w_down[e]->i8_strip_n;
        };
        if (!can_batch(e0)) {
            if (int rc = freerknpu_ffn_glu_i8(device, m_per_expert[e0], inputs[e0], w_gate[e0], w_up[e0],
                                              w_down[e0], glu_op, outputs[e0]))
                return rc;
            done[e0] = 1;
            continue;
        }
        uint32_t bm[64];
        const float *bi[64];
        const freerknpu_weight *bg[64], *bu[64], *bd[64];
        float *bo[64];
        uint32_t cnt = 0;
        uint64_t batch_rows = 0;
        const uint64_t row_out_bytes = uint64_t(std::max(2u * n_ff_p, n_out_p)) * sizeof(int32_t);
        for (uint32_t e = e0; e < n_experts && cnt < 64u; ++e) {
            if (done[e] || !can_batch(e))
                continue;
            const uint32_t mp =
                m_per_expert[e] >= 2u ? std::max<uint32_t>(8u, (m_per_expert[e] + 3u) & ~3u) : 1u;
            if (cnt > 0 && ((batch_rows + mp) * kp_max > 16u * 1024u * 1024u ||
                            (batch_rows + mp) * row_out_bytes > 32u * 1024u * 1024u))
                break;
            bm[cnt] = m_per_expert[e];
            bi[cnt] = inputs[e];
            bg[cnt] = w_gate[e];
            bu[cnt] = w_up[e];
            bd[cnt] = w_down[e];
            bo[cnt] = outputs[e];
            ++cnt;
            batch_rows += mp;
            done[e] = 1;
        }
        if (cnt == 1u) {
            if (int rc = freerknpu_ffn_glu_i8(device, bm[0], bi[0], bg[0], bu[0], bd[0], glu_op, bo[0]))
                return rc;
            continue;
        }
        try {
            int rc = 0;
            {
                std::lock_guard<std::mutex> guard(device->lock);
                if (device->failed)
                    return -EIO;
                if (device->lock_per_submit) {
                    std::lock_guard<std::mutex> session_guard(vendor_session_lock);
                    if (exclusive_sessions)
                        return -EBUSY;
                }
                shared_submit_guard submit_guard;
                if (device->lock_per_submit) {
                    if ((rc = submit_guard.acquire()) || (rc = lock_fd(device->fd, LOCK_EX)))
                        return rc;
                }
                rc = glu_op == FREERKNPU_GLU_GEGLU
                         ? run_moe_ffn_glu_batched_i8_vendor_domain<FREERKNPU_GLU_GEGLU>(device, dom, cnt, bm,
                                                                                         bi, bg, bu, bd, bo)
                     : glu_op == FREERKNPU_GLU_GEGLU_ERF
                         ? run_moe_ffn_glu_batched_i8_vendor_domain<FREERKNPU_GLU_GEGLU_ERF>(
                               device, dom, cnt, bm, bi, bg, bu, bd, bo)
                         : run_moe_ffn_glu_batched_i8_vendor_domain<FREERKNPU_GLU_SWIGLU>(
                               device, dom, cnt, bm, bi, bg, bu, bd, bo);
                if (device->lock_per_submit) {
                    int unlock_rc = lock_fd(device->fd, LOCK_UN);
                    if (!rc && unlock_rc)
                        rc = unlock_rc;
                }
                device->failed = rc < 0;
                if (!rc && device->profile)
                    device->matmuls += 3u * cnt;
            }
            if (rc)
                return rc == nonfinite_input ? -ERANGE : rc;
        } catch (const std::bad_alloc &) {
            return -ENOMEM;
        } catch (...) {
            return -EIO;
        }
    }
    return 0;
}

int freerknpu_weight_prepare_i8(freerknpu_device *device, uint32_t n, uint32_t k, const int8_t *w,
                                const float *w_scale, freerknpu_weight **out) {
    if (!out)
        return -EINVAL;
    *out = nullptr;
    if (!device || !w || !valid_k(k) || !valid_n(n, k))
        return -EINVAL;
    if (w_scale) {
        for (uint32_t i = 0; i < n; ++i)
            if (!std::isfinite(w_scale[i]))
                return -ERANGE;
    }
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        const uint32_t sk = int8_slice_k(k);
        const uint32_t nk = 1u + (k - 1u) / sk;
        const uint32_t strip_n = int8_bo_strip_n(device->use_rocket, k);
        const uint32_t n_strips = 1u + (n - 1u) / strip_n;
        const uint32_t stride = device->lanes(n);
        std::vector<buffer> strips(size_t(nk) * n_strips * stride);
        uint64_t total_weight_bytes = 0;
        if (!device->use_rocket) {
            for (uint32_t ki = 0; ki < nk; ++ki) {
                const uint32_t k0 = ki * sk;
                const uint32_t kl = min_u32(sk, k - k0);
                const uint32_t kp = int8_padded_depth(kl);
                for (uint32_t s = 0; s < n_strips; ++s) {
                    const uint32_t n0 = s * strip_n;
                    const uint32_t chunk = min_u32(strip_n, n - n0);
                    uint64_t bo_bytes = uint64_t(align_up(chunk)) * kp;
                    total_weight_bytes += (bo_bytes + page_bytes - 1) & ~uint64_t(page_bytes - 1);
                }
            }
        }
        const int32_t domain = device->use_rocket ? 0 : device->pick_domain(total_weight_bytes);
        if (domain < 0)
            return -ENOMEM;
        auto *weight =
            new (std::nothrow) freerknpu_weight{device, std::move(strips), n, k, device->weights, nullptr};
        if (!weight)
            return -ENOMEM;
        weight->domain = domain;
        weight->int8 = true;
        weight->i8_strip_n = strip_n;
        if (w_scale)
            weight->scales.assign(w_scale, w_scale + n);
        for (uint32_t ki = 0; ki < nk; ++ki) {
            const uint32_t k0 = ki * sk;
            const uint32_t kl = min_u32(sk, k - k0);
            const uint32_t kp = int8_padded_depth(kl);
            for (uint32_t s = 0; s < n_strips; ++s) {
                const uint32_t n0 = s * strip_n;
                const uint32_t chunk = min_u32(strip_n, n - n0);
                const uint32_t lanes = device->lanes(chunk);
                for (uint32_t i = 0; i < lanes; ++i) {
                    const auto part = split_columns(chunk, i, lanes);
                    const auto *src = w + size_t(n0 + part.start) * k + k0;
                    if (int rc =
                            pack_weights_i8(device->lane(i), weight->strips[(ki * n_strips + s) * stride + i],
                                            part.width, kl, kp, k, src, domain)) {
                        device->failed = rc < 0;
                        device->release_weight(weight);
                        return rc;
                    }
                }
            }
        }
        *out = device->weights = weight;
        return 0;
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        return -EIO;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Compute 64*exp(s-mx) in FP16 directly into NPU weight layout dst_blk[p*16 + l*32], returning 1/sum.
static __attribute__((target("arch=armv8.2-a+fp16"))) float
fa_exp2_row_direct_p(const float *rs, uint16_t *dst_blk, uint32_t l, uint32_t je, uint32_t p_lim, float mx) {
    // Shift exponent by +6 (x64) so 2^t stays normal FP16 down to s-mx = -13.86 (exp = 9.5e-7).
    // The x64 scale cancels in finish_o_cpu via inv = 1 / sum(64 * exp(s - mx)).
    const float32x4_t vlog2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_off = vdupq_n_f32(6.0f - mx * 1.4426950408889634f);
    const float32x4_t vcut_f = vdupq_n_f32(-14.0f);
    const float16x8_t vcut_h = vdupq_n_f16(float16_t(-14.0f));
    const float16x8_t vc0 = vdupq_n_f16(float16_t(1.0000462f));
    const float16x8_t vc1 = vdupq_n_f16(float16_t(0.6931472f));
    const float16x8_t vc2 = vdupq_n_f16(float16_t(0.2400758f));
    const float16x8_t vc3 = vdupq_n_f16(float16_t(0.0555041f));
    float32x4_t vsum_f0 = vdupq_n_f32(0.0f), vsum_f1 = vdupq_n_f32(0.0f);
    uint32_t c = 0;
    // Accumulate up to 256 elements in FP16 (max 256*64 = 16384 < 65504) before widening to FP32.
    while (c + 32u <= je) {
        const uint32_t blk_end = min_u32(je & ~31u, c + 256u);
        float16x8_t vsh0 = vdupq_n_f16(float16_t(0.0f)), vsh1 = vdupq_n_f16(float16_t(0.0f));
        for (; c < blk_end; c += 32u) {
            float32x4_t tf0 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 0), vlog2e), vcut_f);
            float32x4_t tf1 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 4), vlog2e), vcut_f);
            float32x4_t tf2 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 8), vlog2e), vcut_f);
            float32x4_t tf3 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 12), vlog2e), vcut_f);
            float16x8_t th0 = vcombine_f16(vcvt_f16_f32(tf0), vcvt_f16_f32(tf1));
            float16x8_t th1 = vcombine_f16(vcvt_f16_f32(tf2), vcvt_f16_f32(tf3));
            int16x8_t q0 = vcvtnq_s16_f16(th0), q1 = vcvtnq_s16_f16(th1);
            float16x8_t r0 = vsubq_f16(th0, vcvtq_f16_s16(q0));
            float16x8_t r1 = vsubq_f16(th1, vcvtq_f16_s16(q1));
            float16x8_t y0 = vfmaq_f16(vfmaq_f16(vc0, r0, vc1), vmulq_f16(r0, r0), vfmaq_f16(vc2, r0, vc3));
            float16x8_t y1 = vfmaq_f16(vfmaq_f16(vc0, r1, vc1), vmulq_f16(r1, r1), vfmaq_f16(vc2, r1, vc3));
            float16x8_t e0 = vreinterpretq_f16_u16(
                vandq_u16(vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_f16(y0), vshlq_n_s16(q0, 10))),
                          vcgtq_f16(th0, vcut_h)));
            float16x8_t e1 = vreinterpretq_f16_u16(
                vandq_u16(vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_f16(y1), vshlq_n_s16(q1, 10))),
                          vcgtq_f16(th1, vcut_h)));

            float32x4_t tf4 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 16), vlog2e), vcut_f);
            float32x4_t tf5 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 20), vlog2e), vcut_f);
            float32x4_t tf6 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 24), vlog2e), vcut_f);
            float32x4_t tf7 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + 28), vlog2e), vcut_f);
            float16x8_t th2 = vcombine_f16(vcvt_f16_f32(tf4), vcvt_f16_f32(tf5));
            float16x8_t th3 = vcombine_f16(vcvt_f16_f32(tf6), vcvt_f16_f32(tf7));
            int16x8_t q2 = vcvtnq_s16_f16(th2), q3 = vcvtnq_s16_f16(th3);
            float16x8_t r2 = vsubq_f16(th2, vcvtq_f16_s16(q2));
            float16x8_t r3 = vsubq_f16(th3, vcvtq_f16_s16(q3));
            float16x8_t y2 = vfmaq_f16(vfmaq_f16(vc0, r2, vc1), vmulq_f16(r2, r2), vfmaq_f16(vc2, r2, vc3));
            float16x8_t y3 = vfmaq_f16(vfmaq_f16(vc0, r3, vc1), vmulq_f16(r3, r3), vfmaq_f16(vc2, r3, vc3));
            float16x8_t e2 = vreinterpretq_f16_u16(
                vandq_u16(vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_f16(y2), vshlq_n_s16(q2, 10))),
                          vcgtq_f16(th2, vcut_h)));
            float16x8_t e3 = vreinterpretq_f16_u16(
                vandq_u16(vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_f16(y3), vshlq_n_s16(q3, 10))),
                          vcgtq_f16(th3, vcut_h)));

            uint16_t *out_p = dst_blk + size_t(c) * 16 + size_t(l) * 32;
            vst1q_u16(out_p + 0, vreinterpretq_u16_f16(e0));
            vst1q_u16(out_p + 8, vreinterpretq_u16_f16(e1));
            vst1q_u16(out_p + 16, vreinterpretq_u16_f16(e2));
            vst1q_u16(out_p + 24, vreinterpretq_u16_f16(e3));
            vsh0 = vaddq_f16(vsh0, vaddq_f16(e0, e2));
            vsh1 = vaddq_f16(vsh1, vaddq_f16(e1, e3));
        }
        vsum_f0 = vaddq_f32(vsum_f0, vcvt_f32_f16(vget_low_f16(vsh0)));
        vsum_f1 = vaddq_f32(vsum_f1, vcvt_f32_f16(vget_high_f16(vsh0)));
        vsum_f0 = vaddq_f32(vsum_f0, vcvt_f32_f16(vget_low_f16(vsh1)));
        vsum_f1 = vaddq_f32(vsum_f1, vcvt_f32_f16(vget_high_f16(vsh1)));
    }
    float sum = vaddvq_f32(vaddq_f32(vsum_f0, vsum_f1));
    if (c < je) {
        alignas(16) float16_t tmp[32] = {};
        const uint32_t rem = je - c;
        uint32_t k = 0;
        for (; k + 8u <= rem; k += 8u) {
            float32x4_t tf0 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + k + 0), vlog2e), vcut_f);
            float32x4_t tf1 = vmaxq_f32(vfmaq_f32(v_off, vld1q_f32(rs + c + k + 4), vlog2e), vcut_f);
            float16x8_t th0 = vcombine_f16(vcvt_f16_f32(tf0), vcvt_f16_f32(tf1));
            int16x8_t q0 = vcvtnq_s16_f16(th0);
            float16x8_t r0 = vsubq_f16(th0, vcvtq_f16_s16(q0));
            float16x8_t y0 = vfmaq_f16(vfmaq_f16(vc0, r0, vc1), vmulq_f16(r0, r0), vfmaq_f16(vc2, r0, vc3));
            float16x8_t e0 = vreinterpretq_f16_u16(
                vandq_u16(vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_f16(y0), vshlq_n_s16(q0, 10))),
                          vcgtq_f16(th0, vcut_h)));
            vst1q_f16(tmp + k, e0);
            sum += vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(e0)), vcvt_f32_f16(vget_high_f16(e0))));
        }
        for (; k < rem; ++k) {
            float d = rs[c + k] - mx;
            float e = (d > -13.86f) ? std::exp(d) * 64.0f : 0.0f;
            tmp[k] = float16_t(e);
            sum += e;
        }
        memcpy(dst_blk + size_t(c) * 16 + size_t(l) * 32, tmp, 32 * sizeof(uint16_t));
        c += 32u;
    }
    for (; c < p_lim; c += 32u) {
        uint16_t *out_p = dst_blk + size_t(c) * 16 + size_t(l) * 32;
        if (fast_dc_zva_enabled)
            cache_line_zero(out_p);
        else
            memset(out_p, 0, 32 * sizeof(uint16_t));
    }
    return (sum > 0.0f) ? (1.0f / sum) : 0.0f;
}

static inline float32x4_t fa_fast_tanh_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t e = fast_exp2_f32x4(vmulq_f32(vabsq_f32(x), vdupq_n_f32(-2.8853900817779268f)));
    float32x4_t d = vaddq_f32(one, e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    float32x4_t t = vmulq_f32(vsubq_f32(one, e), r);
    return vbslq_f32(vcltq_f32(x, zero), vnegq_f32(t), t);
}
#endif

static int flash_attn_f16_impl(freerknpu_device *device, uint32_t n_kv, uint32_t gh, uint32_t n_q,
                               uint32_t dk, uint32_t dv, uint32_t j_len, const uint16_t *q_f16,
                               const float *q_f32, uint32_t q_h_stride, uint32_t q_q_stride, float q_scale,
                               const uint16_t *k, uint32_t k_h_stride, uint32_t k_tok_stride,
                               const uint16_t *vt, const uint16_t *v_raw, uint32_t v_h_stride,
                               uint32_t v_tok_stride, const uint16_t *mask, uint32_t mask_stride,
                               int32_t causal_base, float logit_softcap, float *out, uint32_t out_h_stride,
                               uint32_t out_q_stride) {
    if (!device || (!q_f16 && !q_f32) || !k || (!vt && !v_raw) || !out || !n_kv || !gh || !n_q || !dk ||
        !dv || !j_len)
        return -EINVAL;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (device->use_rocket || !fast_cache_enabled || dk > max_slice_k || dv > 512 || j_len > 4096 ||
        (dv & 3u) != 0 || !valid_k(dk) || !valid_n(j_len, dk))
        return -ENOTSUP;
    const size_t h_stride = out_h_stride ? size_t(out_h_stride) : size_t(n_q) * dv;
    const size_t q_stride = out_q_stride ? size_t(out_q_stride) : size_t(dv);
    const size_t q_kv_elems = size_t(gh) * n_q * dk;
    const size_t k_h_step = k_h_stride ? size_t(k_h_stride) : size_t(j_len) * dk;
    const uint32_t k_t_step = k_tok_stride ? k_tok_stride : dk;
    const size_t vt_kv_elems = size_t(dv) * j_len;
    const size_t v_h_step = v_h_stride ? size_t(v_h_stride) : size_t(j_len) * dv;
    const uint32_t v_t_step = v_tok_stride ? v_tok_stride : dv;
    const uint32_t kp_k = align_up(dk);
    const uint32_t np_k = align_up(j_len);
    const auto plan_vt_raw = plan_rows(dv, np_k);
    if (!plan_vt_raw.rows || plan_vt_raw.rows != dv)
        return -ENOTSUP;
    // Keep vt_tile <= max_task_rows so every prefix kp_vt <= np_k remains valid in plan_task.
    const uint32_t vt_tile = plan_vt_raw.tile > max_task_rows ? (plan_vt_raw.tile / 2u) : plan_vt_raw.tile;
    const uint32_t vt_tiles = (dv + vt_tile - 1u) / vt_tile;
    if (!plan_task(vt_tile, np_k).passes || vt_tiles > max_rocket_tasks)
        return -ENOTSUP;
    try {
        std::lock_guard<std::mutex> guard(device->lock);
        if (device->failed)
            return -EIO;
        if (device->lock_per_submit) {
            std::lock_guard<std::mutex> session_guard(vendor_session_lock);
            if (exclusive_sessions)
                return -EBUSY;
        }
        shared_submit_guard submit_guard;
        if (device->lock_per_submit) {
            if (int rc = submit_guard.acquire())
                return rc;
            if (int rc = lock_fd(device->fd, LOCK_EX))
                return rc;
        }
        int rc = 0;
        auto &ctx = device->lane(0);

        // 384 rows = 12 CNA banks (4/4/4 across 3 NPU cores) and 24 16-row blocks (6/6/6/6 across 4 CPU
        // threads). Balance block sizes when n_q spans multiple blocks to avoid tiny tail blocks.
        const uint32_t max_bq = std::max<uint32_t>(1u, 384u / gh);
        uint32_t bq_step = std::min<uint32_t>(n_q, max_bq);
        if (n_q > bq_step) {
            const uint32_t nb_est = (n_q + bq_step - 1u) / bq_step;
            uint32_t bal = (n_q + nb_est - 1u) / nb_est;
            const uint32_t step_q = gh < 16u ? (16u / std::gcd(gh, 16u)) : 1u;
            bal = ((bal + step_q - 1u) / step_q) * step_q;
            if (bal <= max_bq)
                bq_step = bal;
        }
        std::vector<uint32_t> q_jend(n_q);
        std::vector<uint8_t> q_zero_mask(n_q);
        if (!rc) {
            if (causal_base >= 0) {
                for (uint32_t qi = 0; qi < n_q; ++qi)
                    q_jend[qi] = min_u32(j_len, uint32_t(causal_base) + qi + 1u);
                std::fill(q_zero_mask.begin(), q_zero_mask.end(), uint8_t(1));
            } else if (mask) {
                FAST_OMP(omp parallel for num_threads(transfer_threads) if (size_t(n_q) * j_len >= 32768))
                for (uint32_t qi = 0; qi < n_q; ++qi) {
                    const uint16x8_t vneginf = vdupq_n_u16(0xfc00u);
                    const uint16_t *mu = mask + size_t(qi) * mask_stride;
                    int32_t c = int32_t(j_len);
                    while (c >= 32) {
                        uint16x8_t e0 = vceqq_u16(vld1q_u16(mu + c - 32), vneginf);
                        uint16x8_t e1 = vceqq_u16(vld1q_u16(mu + c - 24), vneginf);
                        uint16x8_t e2 = vceqq_u16(vld1q_u16(mu + c - 16), vneginf);
                        uint16x8_t e3 = vceqq_u16(vld1q_u16(mu + c - 8), vneginf);
                        if (vminvq_u16(vandq_u16(vandq_u16(e0, e1), vandq_u16(e2, e3))) == 0xffffu) {
                            c -= 32;
                            continue;
                        }
                        break;
                    }
                    while (c >= 8) {
                        if (vminvq_u16(vceqq_u16(vld1q_u16(mu + c - 8), vneginf)) == 0xffffu) {
                            c -= 8;
                            continue;
                        }
                        break;
                    }
                    int32_t hi_q = -1;
                    for (--c; c >= 0; --c) {
                        if (mu[c] != 0xfc00u && float(reinterpret_cast<const float16_t *>(mu)[c]) > -1e30f) {
                            hi_q = c;
                            break;
                        }
                    }
                    q_jend[qi] = uint32_t(hi_q + 1);
                    uint8_t is_zero = 1;
                    if (hi_q >= 0) {
                        uint16x8_t o0 = vdupq_n_u16(0), o1 = vdupq_n_u16(0);
                        uint16x8_t o2 = vdupq_n_u16(0), o3 = vdupq_n_u16(0);
                        uint32_t k_idx = 0;
                        const uint32_t lim = uint32_t(hi_q + 1);
                        for (; k_idx + 32 <= lim; k_idx += 32) {
                            o0 = vorrq_u16(o0, vld1q_u16(mu + k_idx + 0));
                            o1 = vorrq_u16(o1, vld1q_u16(mu + k_idx + 8));
                            o2 = vorrq_u16(o2, vld1q_u16(mu + k_idx + 16));
                            o3 = vorrq_u16(o3, vld1q_u16(mu + k_idx + 24));
                        }
                        o0 = vorrq_u16(vorrq_u16(o0, o1), vorrq_u16(o2, o3));
                        for (; k_idx + 8 <= lim; k_idx += 8)
                            o0 = vorrq_u16(o0, vld1q_u16(mu + k_idx));
                        uint16_t acc = vmaxvq_u16(o0);
                        for (; k_idx < lim; ++k_idx)
                            acc |= mu[k_idx];
                        is_zero = (acc == 0) ? 1u : 0u;
                    }
                    q_zero_mask[qi] = is_zero;
                }
            } else {
                std::fill(q_jend.begin(), q_jend.end(), j_len);
                std::fill(q_zero_mask.begin(), q_zero_mask.end(), uint8_t(1));
            }
        }

        struct fa_block {
            uint32_t iq0, bq, m_mat, np_p, j_blk, np_k_blk;
            row_plan plan_q;
        };

        std::vector<fa_block> blocks;
        uint32_t max_m_mat = 0, max_np_p = 0, max_np_k_blk = 0, max_tiles = vt_tiles;
        for (uint32_t iq0 = 0; iq0 < n_q && !rc; iq0 += bq_step) {
            const uint32_t bq = min_u32(bq_step, n_q - iq0);
            uint32_t j_blk = 0;
            for (uint32_t qi = 0; qi < bq; ++qi) {
                if (q_jend[iq0 + qi] > j_blk)
                    j_blk = q_jend[iq0 + qi];
            }
            if (!j_blk) {
                for (uint32_t h = 0; h < n_kv; ++h)
                    for (uint32_t u = 0; u < gh; ++u)
                        for (uint32_t qi = 0; qi < bq; ++qi)
                            memset(out + size_t(h * gh + u) * h_stride + size_t(iq0 + qi) * q_stride, 0,
                                   size_t(dv) * sizeof(float));
                continue;
            }
            const uint32_t m_mat = gh * bq;
            const uint32_t np_p = align_up(m_mat);
            const uint32_t np_k_blk = align_up(j_blk);
            const auto plan_q = plan_rows(m_mat, kp_k);
            if (!plan_q.rows || plan_q.rows != m_mat) {
                rc = -ENOTSUP;
                break;
            }
            max_m_mat = std::max(max_m_mat, m_mat);
            max_np_p = std::max(max_np_p, np_p);
            max_np_k_blk = std::max(max_np_k_blk, np_k_blk);
            max_tiles = std::max(max_tiles, plan_q.tiles);
            blocks.push_back({iq0, bq, m_mat, np_p, j_blk, np_k_blk, plan_q});
        }

        const uint32_t n_blocks = uint32_t(blocks.size());
        const uint32_t n_slots = n_blocks >= 2 ? 2u : 1u;
        const uint32_t n_kv_slots = (n_kv >= 2 && n_blocks >= 2) ? (n_blocks == 2 ? 3u : 2u) : 1u;
        if (!rc && n_blocks > 0) {
            // Pre-reserve all ping-pong and command BOs (large enough for chained vtpt+qkt submit).
            const uint32_t max_pair_tasks = 3u * (vt_tiles + max_tiles);
            if (!rc)
                rc = ctx.reserve(ctx.commands.buf, max_pair_tasks * command_bytes, false, 0);
            if (!rc)
                rc = ctx.reserve(ctx.task_buf, max_pair_tasks * sizeof(vendor_task), true, 0);
            for (uint32_t s = 0; s < n_kv_slots && !rc; ++s) {
                if (!rc)
                    rc = ctx.prepare_write(ctx.fa_k_buf[s], np_k * kp_k * 2, 0);
                if (!rc)
                    rc = ctx.prepare_write(ctx.fa_vt_buf[s], dv * np_k * 2, 0);
            }
            for (uint32_t s = 0; s < n_slots && !rc; ++s) {
                if (!rc)
                    rc = ctx.prepare_write(ctx.fa_in_buf[s], max_m_mat * kp_k * 2, 0);
                if (!rc)
                    rc = ctx.reserve(ctx.fa_s_buf[s], max_m_mat * max_np_k_blk * 4, false, 0);
                if (!rc)
                    rc = ctx.sync(ctx.fa_s_buf[s], true);
                if (!rc)
                    rc = ctx.prepare_write(ctx.fa_p_buf[s], max_np_p * max_np_k_blk * 2, 0);
                if (!rc)
                    rc = ctx.reserve(ctx.fa_o_buf[s], dv * max_np_p * 4, false, 0);
                if (!rc)
                    rc = ctx.sync(ctx.fa_o_buf[s], true);
            }
        }

        const float32x4_t vsoft = vdupq_n_f32(logit_softcap);
        const float32x4_t vninf = vdupq_n_f32(-INFINITY);
        const float32x4_t vmthr = vdupq_n_f32(-1e30f);
        const float32x4_t vqscale = vdupq_n_f32(q_scale);
        // Pre-allocate per-thread row_f scratch and double-buffered 1/sum slots outside the pipeline loop.
        const uint32_t rf_stride = max_np_k_blk + 16u;
        std::vector<float> row_f_pool(size_t(transfer_threads) * 4u * rf_stride);
        std::vector<float> inv_pool(size_t(n_slots) * max_m_mat, 0.0f);

        auto pack_kv_head = [&](uint32_t h, uint32_t kv_slot) -> int {
            int r = ctx.pack_weights(ctx.fa_k_buf[kv_slot], j_len, dk, k_t_step, k + size_t(h) * k_h_step, 0);
            if (r)
                return r;
            ctx.fa_vt_buf[kv_slot].active = dv * np_k * 2;
            auto *vt_dst = static_cast<uint16_t *>(ctx.fa_vt_buf[kv_slot].ptr);
            if (!v_raw) {
                const uint16_t *vth = vt + size_t(h) * vt_kv_elems;
                int v_bad = 0;
                const uint32_t n_p8 = np_k >> 3;
                const uint32_t n_p32 = (n_p8 + 3u) >> 2;
                // Pack 32 columns (1 full 64B cache line per row) at a time with inline cache clean.
                FAST_OMP(omp parallel num_threads(transfer_threads) if (size_t(dv) * np_k >=
                                                                        parallel_input_elements)) {
                    FAST_OMP(omp for reduction(|:v_bad))
                    for (uint32_t p4 = 0; p4 < n_p32; ++p4) {
                        const uint32_t p0 = p4 << 2;
                        const uint32_t np_here = min_u32(4u, n_p8 - p0);
                        const uint32_t jj = p0 << 3;
                        const uint16x8_t mask_abs = vdupq_n_u16(0x7fffu);
                        uint16x8_t mx = vdupq_n_u16(0);
                        u16x8 max_abs_bits = {};
                        for (uint32_t r0 = 0; r0 < dv; r0 += vt_tile) {
                            const uint32_t rows = min_u32(vt_tile, dv - r0);
                            uint16_t *tile_base = vt_dst + size_t(r0) * np_k + size_t(8) * p0 * rows;
                            if (np_here == 4u && jj + 32u <= j_len) {
                                uint16_t *dst0 = tile_base;
                                uint16_t *dst1 = tile_base + size_t(8) * rows;
                                uint16_t *dst2 = tile_base + size_t(16) * rows;
                                uint16_t *dst3 = tile_base + size_t(24) * rows;
                                for (uint32_t i = 0; i < rows; ++i) {
                                    const uint16_t *src = vth + size_t(r0 + i) * j_len + jj;
                                    uint16x8_t a0 = vld1q_u16(src + 0);
                                    uint16x8_t a1 = vld1q_u16(src + 8);
                                    uint16x8_t a2 = vld1q_u16(src + 16);
                                    uint16x8_t a3 = vld1q_u16(src + 24);
                                    vst1q_u16(dst0 + 8 * i, a0);
                                    vst1q_u16(dst1 + 8 * i, a1);
                                    vst1q_u16(dst2 + 8 * i, a2);
                                    vst1q_u16(dst3 + 8 * i, a3);
                                    mx = vmaxq_u16(mx, vandq_u16(a0, mask_abs));
                                    mx = vmaxq_u16(mx, vandq_u16(a1, mask_abs));
                                    mx = vmaxq_u16(mx, vandq_u16(a2, mask_abs));
                                    mx = vmaxq_u16(mx, vandq_u16(a3, mask_abs));
                                }
                            } else {
                                for (uint32_t q4 = 0; q4 < np_here; ++q4) {
                                    const uint32_t col = jj + q4 * 8u;
                                    uint16_t *dst_q = tile_base + size_t(8) * q4 * rows;
                                    if (col + 8u <= j_len) {
                                        for (uint32_t i = 0; i < rows; ++i) {
                                            uint16x8_t a = vld1q_u16(vth + size_t(r0 + i) * j_len + col);
                                            vst1q_u16(dst_q + 8 * i, a);
                                            mx = vmaxq_u16(mx, vandq_u16(a, mask_abs));
                                        }
                                    } else {
                                        for (uint32_t i = 0; i < rows; ++i) {
                                            uint16_t tmp[8] = {};
                                            if (col < j_len)
                                                memcpy(tmp, vth + size_t(r0 + i) * j_len + col,
                                                       (j_len - col) * sizeof(uint16_t));
                                            copy_fp16x8(dst_q + 8 * i, tmp, max_abs_bits);
                                        }
                                    }
                                }
                            }
                            const uint32_t flush_bytes = np_here * rows * 16u;
                            for (uint32_t off = 0; off < flush_bytes; off += cache_line_bytes)
                                cache_line_sync(reinterpret_cast<char *>(tile_base) + off, true);
                        }
                        u16x8 mx_v;
                        vst1q_u16(reinterpret_cast<uint16_t *>(&mx_v), mx);
                        max_abs_bits = max_abs_bits > mx_v ? max_abs_bits : mx_v;
                        v_bad |= has_nonfinite_fp16(max_abs_bits);
                    }
                    CACHE_SYNC();
                }
                return v_bad ? nonfinite_input : 0;
            }
            // Directly transpose V[h, j, d] into fa_vt_buf's tiled NPU input layout with inline cache clean.
            const uint16_t *vh = v_raw + size_t(h) * v_h_step;
            int v_bad = 0;
            const uint32_t n_p8 = np_k >> 3;
            FAST_OMP(omp parallel num_threads(transfer_threads) if (size_t(dv) * np_k >=
                                                                    parallel_input_elements)) {
                FAST_OMP(omp for reduction(|:v_bad))
                for (uint32_t p = 0; p < n_p8; ++p) {
                    const uint32_t jj = p << 3;
                    u16x8 max_abs_bits = {};
                    if (jj + 8 <= j_len) {
                        const uint16_t *vr0 = vh + size_t(jj + 0) * v_t_step;
                        const uint16_t *vr1 = vh + size_t(jj + 1) * v_t_step;
                        const uint16_t *vr2 = vh + size_t(jj + 2) * v_t_step;
                        const uint16_t *vr3 = vh + size_t(jj + 3) * v_t_step;
                        const uint16_t *vr4 = vh + size_t(jj + 4) * v_t_step;
                        const uint16_t *vr5 = vh + size_t(jj + 5) * v_t_step;
                        const uint16_t *vr6 = vh + size_t(jj + 6) * v_t_step;
                        const uint16_t *vr7 = vh + size_t(jj + 7) * v_t_step;
                        for (uint32_t r0 = 0; r0 < dv; r0 += vt_tile) {
                            const uint32_t rows = min_u32(vt_tile, dv - r0);
                            uint16_t *tile_p = vt_dst + size_t(r0) * np_k + size_t(8) * p * rows;
                            uint32_t i = 0;
                            for (; i + 8 <= rows; i += 8) {
                                const uint32_t d = r0 + i;
                                uint16x8_t a0 = vld1q_u16(vr0 + d), a1 = vld1q_u16(vr1 + d);
                                uint16x8_t a2 = vld1q_u16(vr2 + d), a3 = vld1q_u16(vr3 + d);
                                uint16x8_t a4 = vld1q_u16(vr4 + d), a5 = vld1q_u16(vr5 + d);
                                uint16x8_t a6 = vld1q_u16(vr6 + d), a7 = vld1q_u16(vr7 + d);
                                uint16x8_t t0 = vtrn1q_u16(a0, a1), t1 = vtrn2q_u16(a0, a1);
                                uint16x8_t t2 = vtrn1q_u16(a2, a3), t3 = vtrn2q_u16(a2, a3);
                                uint16x8_t t4 = vtrn1q_u16(a4, a5), t5 = vtrn2q_u16(a4, a5);
                                uint16x8_t t6 = vtrn1q_u16(a6, a7), t7 = vtrn2q_u16(a6, a7);
                                uint32x4_t u0 =
                                    vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
                                uint32x4_t u2 =
                                    vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
                                uint32x4_t u1 =
                                    vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
                                uint32x4_t u3 =
                                    vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
                                uint32x4_t u4 =
                                    vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
                                uint32x4_t u6 =
                                    vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
                                uint32x4_t u5 =
                                    vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
                                uint32x4_t u7 =
                                    vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
                                uint16x8_t c[8] = {
                                    vreinterpretq_u16_u64(
                                        vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))),
                                    vreinterpretq_u16_u64(
                                        vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))),
                                    vreinterpretq_u16_u64(
                                        vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))),
                                    vreinterpretq_u16_u64(
                                        vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))),
                                    vreinterpretq_u16_u64(
                                        vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4))),
                                    vreinterpretq_u16_u64(
                                        vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5))),
                                    vreinterpretq_u16_u64(
                                        vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6))),
                                    vreinterpretq_u16_u64(
                                        vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7))),
                                };
                                const uint16x8_t mask_abs = vdupq_n_u16(0x7fffu);
                                uint16x8_t mx = vandq_u16(c[0], mask_abs);
                                for (uint32_t k8 = 0; k8 < 8; ++k8) {
                                    vst1q_u16(tile_p + size_t(i + k8) * 8, c[k8]);
                                    mx = vmaxq_u16(mx, vandq_u16(c[k8], mask_abs));
                                }
                                u16x8 mx_v;
                                vst1q_u16(reinterpret_cast<uint16_t *>(&mx_v), mx);
                                max_abs_bits = max_abs_bits > mx_v ? max_abs_bits : mx_v;
                            }
                            for (; i < rows; ++i) {
                                const uint32_t d = r0 + i;
                                uint16_t tmp[8] = {vr0[d], vr1[d], vr2[d], vr3[d],
                                                   vr4[d], vr5[d], vr6[d], vr7[d]};
                                copy_fp16x8(tile_p + size_t(i) * 8, tmp, max_abs_bits);
                            }
                            for (uint32_t off = 0; off < rows * 16u; off += cache_line_bytes)
                                cache_line_sync(reinterpret_cast<char *>(tile_p) + off, true);
                        }
                    } else if (jj < j_len) {
                        const uint32_t rem = j_len - jj;
                        for (uint32_t r0 = 0; r0 < dv; r0 += vt_tile) {
                            const uint32_t rows = min_u32(vt_tile, dv - r0);
                            uint16_t *tile_p = vt_dst + size_t(r0) * np_k + size_t(8) * p * rows;
                            for (uint32_t i = 0; i < rows; ++i) {
                                uint16_t tmp[8] = {};
                                for (uint32_t t = 0; t < rem; ++t)
                                    tmp[t] = vh[size_t(jj + t) * v_t_step + (r0 + i)];
                                copy_fp16x8(tile_p + size_t(i) * 8, tmp, max_abs_bits);
                            }
                            for (uint32_t off = 0; off < rows * 16u; off += cache_line_bytes)
                                cache_line_sync(reinterpret_cast<char *>(tile_p) + off, true);
                        }
                    } else {
                        for (uint32_t r0 = 0; r0 < dv; r0 += vt_tile) {
                            const uint32_t rows = min_u32(vt_tile, dv - r0);
                            uint16_t *tile_p = vt_dst + size_t(r0) * np_k + size_t(8) * p * rows;
                            memset(tile_p, 0, size_t(rows) * 16u);
                            for (uint32_t off = 0; off < rows * 16u; off += cache_line_bytes)
                                cache_line_sync(reinterpret_cast<char *>(tile_p) + off, true);
                        }
                    }
                    v_bad |= has_nonfinite_fp16(max_abs_bits);
                }
                CACHE_SYNC();
            }
            return v_bad ? nonfinite_input : 0;
        };

        auto pack_q_block = [&](uint32_t h, const fa_block &blk, buffer &in_buf) -> int {
            in_buf.active = blk.m_mat * kp_k * 2;
            auto *q_in = static_cast<uint16_t *>(in_buf.ptr);
            int q_bad = 0;
            if (q_f32) {
                const float *qh = q_f32 + size_t(h * gh) * q_h_stride;
                FAST_OMP(omp parallel for num_threads(transfer_threads) reduction(|:q_bad) if(blk.m_mat * kp_k >= parallel_input_elements))
                for (uint32_t p = 0; p < kp_k / 8; ++p) {
                    u16x8 max_abs_bits = {};
                    const uint16x8_t mask_abs = vdupq_n_u16(0x7fffu);
                    uint16x8_t mx = vdupq_n_u16(0);
                    for (uint32_t r0 = 0; r0 < blk.m_mat; r0 += blk.plan_q.tile) {
                        const uint32_t rows = min_u32(blk.plan_q.tile, blk.m_mat - r0);
                        const uint32_t offset = r0 * kp_k + 8 * p * rows;
                        if ((p + 1) * 8 <= dk) {
                            for (uint32_t i = 0; i < rows; ++i) {
                                const uint32_t r = r0 + i;
                                const uint32_t u = r / blk.bq, qi = r % blk.bq;
                                const float *src =
                                    qh + size_t(u) * q_h_stride + size_t(blk.iq0 + qi) * q_q_stride + p * 8;
                                float32x4_t v0 = vmulq_f32(vld1q_f32(src + 0), vqscale);
                                float32x4_t v1 = vmulq_f32(vld1q_f32(src + 4), vqscale);
                                uint16x8_t h8 =
                                    vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
                                vst1q_u16(q_in + offset + 8 * i, h8);
                                mx = vmaxq_u16(mx, vandq_u16(h8, mask_abs));
                            }
                        } else {
                            for (uint32_t i = 0; i < rows; ++i) {
                                const uint32_t r = r0 + i;
                                const uint32_t u = r / blk.bq, qi = r % blk.bq;
                                uint16_t tmp[8] = {};
                                if (p * 8 < dk) {
                                    const float *src = qh + size_t(u) * q_h_stride +
                                                       size_t(blk.iq0 + qi) * q_q_stride + p * 8;
                                    for (uint32_t c = 0; p * 8 + c < dk; ++c) {
                                        float16_t fh = float16_t(src[c] * q_scale);
                                        memcpy(&tmp[c], &fh, sizeof(uint16_t));
                                    }
                                }
                                copy_fp16x8(q_in + offset + 8 * i, tmp, max_abs_bits);
                            }
                        }
                    }
                    u16x8 mx_v;
                    vst1q_u16(reinterpret_cast<uint16_t *>(&mx_v), mx);
                    max_abs_bits = max_abs_bits > mx_v ? max_abs_bits : mx_v;
                    q_bad |= has_nonfinite_fp16(max_abs_bits);
                }
            } else {
                const uint16_t *qh = q_f16 + size_t(h) * q_kv_elems;
                FAST_OMP(omp parallel for num_threads(transfer_threads) reduction(|:q_bad) if(blk.m_mat * kp_k >= parallel_input_elements))
                for (uint32_t p = 0; p < kp_k / 8; ++p) {
                    u16x8 max_abs_bits = {};
                    for (uint32_t r0 = 0; r0 < blk.m_mat; r0 += blk.plan_q.tile) {
                        const uint32_t rows = min_u32(blk.plan_q.tile, blk.m_mat - r0);
                        const uint32_t offset = r0 * kp_k + 8 * p * rows;
                        if ((p + 1) * 8 <= dk) {
                            for (uint32_t i = 0; i < rows; ++i) {
                                const uint32_t r = r0 + i;
                                const uint32_t u = r / blk.bq, qi = r % blk.bq;
                                const uint16_t *src = qh + (size_t(u) * n_q + blk.iq0 + qi) * dk + p * 8;
                                copy_fp16x8(q_in + offset + 8 * i, src, max_abs_bits);
                            }
                        } else {
                            for (uint32_t i = 0; i < rows; ++i) {
                                const uint32_t r = r0 + i;
                                const uint32_t u = r / blk.bq, qi = r % blk.bq;
                                uint16_t tmp[8] = {};
                                if (p * 8 < dk)
                                    memcpy(tmp, qh + (size_t(u) * n_q + blk.iq0 + qi) * dk + p * 8,
                                           (dk - p * 8) * sizeof(uint16_t));
                                copy_fp16x8(q_in + offset + 8 * i, tmp, max_abs_bits);
                            }
                        }
                    }
                    q_bad |= has_nonfinite_fp16(max_abs_bits);
                }
            }
            if (q_bad)
                return nonfinite_input;
            return ctx.sync(in_buf, true);
        };

        auto run_fa_npu_pair = [&](bool do_vtpt, uint32_t kv_prv, const fa_block *blk_prv,
                                   const buffer *p_buf, buffer *o_buf, bool do_qkt, uint32_t kv_nxt,
                                   const fa_block *blk_nxt, const buffer *in_buf, buffer *s_buf) -> int {
            struct fa_task_spec {
                uint32_t rows, bank_width, kp, in_dma, w_dma, out_dma;
            };
            fa_task_spec cb[3][2 * max_rocket_tasks];
            uint32_t cnt[3] = {0, 0, 0};
            uint32_t cores = 0;

            if (do_vtpt) {
                o_buf->active = dv * blk_prv->np_p * 4;
                const uint32_t cvt = core_count(blk_prv->np_p);
                cores = std::max(cores, cvt);
                const uint32_t kp_vt = blk_prv->np_k_blk;
                for (uint32_t ci = 0; ci < cvt; ++ci) {
                    const auto [bank_start, bank_width] = split_columns(blk_prv->np_p, ci, cvt);
                    for (uint32_t t = 0; t < vt_tiles; ++t) {
                        const uint32_t row = t * vt_tile;
                        const uint32_t rows = min_u32(vt_tile, dv - row);
                        cb[ci][cnt[ci]++] = {
                            rows,
                            bank_width,
                            kp_vt,
                            ctx.fa_vt_buf[kv_prv].dma + row * np_k * 2,
                            p_buf->dma + bank_start * kp_vt * 2,
                            o_buf->dma + row * blk_prv->np_p * 4 + bank_start * rows * 4,
                        };
                    }
                }
            }
            if (do_qkt) {
                s_buf->active = blk_nxt->m_mat * blk_nxt->np_k_blk * 4;
                const uint32_t cq = core_count(blk_nxt->np_k_blk);
                cores = std::max(cores, cq);
                const uint32_t q_tile = blk_nxt->plan_q.tile;
                const uint32_t q_tiles = blk_nxt->plan_q.tiles;
                for (uint32_t ci = 0; ci < cq; ++ci) {
                    const auto [bank_start, bank_width] = split_columns(blk_nxt->np_k_blk, ci, cq);
                    for (uint32_t t = 0; t < q_tiles; ++t) {
                        const uint32_t row = t * q_tile;
                        const uint32_t rows = min_u32(q_tile, blk_nxt->m_mat - row);
                        cb[ci][cnt[ci]++] = {
                            rows,
                            bank_width,
                            kp_k,
                            in_buf->dma + row * kp_k * 2,
                            ctx.fa_k_buf[kv_nxt].dma + bank_start * kp_k * 2,
                            s_buf->dma + row * blk_nxt->np_k_blk * 4 + bank_start * rows * 4,
                        };
                    }
                }
            }
            if (!cores)
                return 0;

            auto *words = static_cast<uint64_t *>(ctx.commands.buf.ptr);
            auto *descs = static_cast<vendor_task *>(ctx.task_buf.ptr);
            vendor_submit submit{};
            submit.flags = submit_flags;
            submit.timeout = submit_timeout_ms;
            submit.task_obj_addr = ctx.task_buf.object;
            submit.iommu_domain_id = 0;
            submit.core_mask = (1u << cores) - 1u;
            submit.fence_fd = -1;
            uint32_t tid = 0;
            for (uint32_t ci = 0; ci < cores; ++ci) {
                const uint32_t slot = (cores == 3 ? 2 : 0) + ci;
                submit.subcore_task[slot].task_start = tid;
                submit.subcore_task[slot].task_number = cnt[ci];
                for (uint32_t j = 0; j < cnt[ci]; ++j, ++tid) {
                    const auto &ts = cb[ci][j];
                    const uint32_t cmd_addr = ctx.commands.buf.dma + tid * command_bytes;
                    const uint32_t next_cmd = j + 1 < cnt[ci] ? cmd_addr + command_bytes : 0;
                    if (!emit_task(words + size_t(tid) * command_words, ts.rows, ts.bank_width, ts.kp,
                                   ts.in_dma, ts.w_dma, ts.out_dma, next_cmd, false))
                        return -EOVERFLOW;
                    vendor_task &desc = descs[tid];
                    desc.flags = 0;
                    desc.op_idx = 0;
                    desc.enable_mask = task_enable_mask;
                    desc.int_mask = task_interrupt_mask;
                    desc.int_clear = task_interrupt_clear;
                    desc.int_status = 0;
                    desc.regcfg_amount = vendor_task_words;
                    desc.regcfg_offset = 0;
                    desc.regcmd_addr = cmd_addr;
                }
            }
            submit.task_number = tid;
            ctx.commands.buf.active = tid * command_bytes;
            ctx.task_buf.active = tid * uint32_t(sizeof(vendor_task));
            if (int rc_s = ctx.sync(ctx.commands.buf, true))
                return rc_s;
            if (int rc_s = ctx.sync(ctx.task_buf, true))
                return rc_s;
            if (int rc_s = drm_ioctl(ctx.fd, _IOWR('d', 0x41, vendor_submit), &submit)) {
                ctx.submit_failed = true;
                return rc_s;
            }
            if (ctx.profile)
                ++ctx.submissions;
            return 0;
        };

        auto run_qkt_npu = [&](uint32_t kv_slot, const fa_block &blk, const buffer &in_buf,
                               buffer &s_buf) -> int {
            return run_fa_npu_pair(false, 0, nullptr, nullptr, nullptr, true, kv_slot, &blk, &in_buf, &s_buf);
        };

        auto run_vtpt_npu = [&](uint32_t kv_slot, const fa_block &blk, const buffer &p_buf,
                                buffer &o_buf) -> int {
            return run_fa_npu_pair(true, kv_slot, &blk, &p_buf, &o_buf, false, 0, nullptr, nullptr, nullptr);
        };

        auto run_softmax_cpu = [&](const fa_block &blk, buffer &s_buf, buffer &p_buf, float *inv_out) -> int {
            const uint32_t iq0 = blk.iq0;
            const uint32_t bq = blk.bq;
            const uint32_t m_mat = blk.m_mat;
            const uint32_t np_p = blk.np_p;
            const uint32_t np_k_blk = blk.np_k_blk;
            const uint32_t kp_vt = np_k_blk;
            const auto plan_q = blk.plan_q;
            p_buf.active = np_p * kp_vt * 2;
            const auto *s_out = static_cast<const float *>(s_buf.ptr);
            auto *p_dst = static_cast<uint16_t *>(p_buf.ptr);
            const uint32_t n_r16 = np_p >> 4;
            const uint32_t s_lines = (s_buf.active + cache_line_bytes - 1u) / cache_line_bytes;
            FAST_OMP(omp parallel num_threads(transfer_threads)) {
                // Fuse s_buf cache invalidation into the softmax OMP team to avoid an extra fork-join.
#ifdef _OPENMP
                const uint32_t tid = uint32_t(omp_get_thread_num());
                const uint32_t nth = uint32_t(omp_get_num_threads());
#else
                const uint32_t tid = 0, nth = 1;
#endif
                const uint32_t lb = s_lines * tid / nth;
                const uint32_t le = s_lines * (tid + 1u) / nth;
                if (le > lb)
                    cache_range_sync(static_cast<char *>(s_buf.ptr) + size_t(lb) * cache_line_bytes,
                                     (le - lb) * cache_line_bytes, false);
                FAST_OMP(omp barrier)
                float *rf_base = row_f_pool.data() + size_t(tid) * 4u * rf_stride;
                float *row_f[4] = {
                    rf_base + size_t(0) * rf_stride,
                    rf_base + size_t(1) * rf_stride,
                    rf_base + size_t(2) * rf_stride,
                    rf_base + size_t(3) * rf_stride,
                };
                FAST_OMP(omp for)
                for (uint32_t b16 = 0; b16 < n_r16; ++b16) {
                    const uint32_t r0 = b16 << 4;
                    uint16_t *dst_blk = p_dst + size_t(r0) * kp_vt;
                    uint32_t p_end_max = 0;
                    for (uint32_t l = 0; l < 16u && r0 + l < m_mat; ++l) {
                        const uint32_t je = q_jend[iq0 + ((r0 + l) % bq)];
                        const uint32_t je32 = (je + 31u) & ~31u;
                        if (je32 > p_end_max)
                            p_end_max = je32;
                    }
                    if (p_end_max > kp_vt)
                        p_end_max = kp_vt;

                    for (uint32_t l0 = 0; l0 < 16; l0 += 4) {
                        const uint32_t r_base = r0 + l0;
                        const uint32_t n_valid = r_base < m_mat ? min_u32(4u, m_mat - r_base) : 0u;
                        if (!n_valid) {
                            for (uint32_t k4 = 0; k4 < 4u; ++k4) {
                                for (uint32_t c = 0; c < p_end_max; c += 32u)
                                    memset(dst_blk + size_t(c) * 16 + size_t(l0 + k4) * 32, 0,
                                           32 * sizeof(uint16_t));
                            }
                            continue;
                        }

                        uint32_t r_jend[4] = {0, 0, 0, 0};
                        uint8_t r_zmask[4] = {1, 1, 1, 1};
                        const float16_t *mq[4] = {};
                        uint32_t quad_jmax = 0;
                        bool all_zero_mask = true;
                        for (uint32_t k4 = 0; k4 < n_valid; ++k4) {
                            const uint32_t qi = (r_base + k4) % bq;
                            r_jend[k4] = q_jend[iq0 + qi];
                            r_zmask[k4] = q_zero_mask[iq0 + qi];
                            if (r_jend[k4] > quad_jmax)
                                quad_jmax = r_jend[k4];
                            if (!r_zmask[k4]) {
                                all_zero_mask = false;
                                mq[k4] = reinterpret_cast<const float16_t *>(mask +
                                                                             size_t(iq0 + qi) * mask_stride);
                            }
                        }

                        const bool quad_same_tile =
                            (n_valid == 4) && ((r_base / plan_q.tile) == ((r_base + 3) / plan_q.tile));
                        float mx_arr[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                        if (quad_same_tile && quad_jmax > 0) {
                            const uint32_t tile_idx = r_base / plan_q.tile;
                            const uint32_t t_row0 = tile_idx * plan_q.tile;
                            const uint32_t t_rows = min_u32(plan_q.tile, m_mat - t_row0);
                            const uint32_t ri0 = r_base - t_row0;
                            const float *tile_base = s_out + size_t(t_row0) * np_k_blk;
                            float32x4_t vmx[4] = {vninf, vninf, vninf, vninf};
                            float mx_tail[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                            const uint32_t quad_jmin =
                                std::min(std::min(r_jend[0], r_jend[1]), std::min(r_jend[2], r_jend[3]));
                            const uint32_t fast_end =
                                (all_zero_mask && logit_softcap == 0.0f) ? (quad_jmin & ~15u) : 0u;
                            for (uint32_t strip = 0; strip < fast_end; strip += 16) {
                                const float *src = tile_base + size_t(strip) * t_rows + 4 * ri0;
                                const size_t g_step = size_t(4) * t_rows;
                                if (strip + 32 < quad_jmax) {
                                    const float *pf = src + size_t(32) * t_rows;
                                    __builtin_prefetch(pf + 0 * g_step, 0, 0);
                                    __builtin_prefetch(pf + 1 * g_step, 0, 0);
                                    __builtin_prefetch(pf + 2 * g_step, 0, 0);
                                    __builtin_prefetch(pf + 3 * g_step, 0, 0);
                                }
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t col = strip + g * 4;
                                    const float *cl = src + g * g_step;
                                    float32x4_t s0 = vld1q_f32(cl + 0);
                                    float32x4_t s1 = vld1q_f32(cl + 4);
                                    float32x4_t s2 = vld1q_f32(cl + 8);
                                    float32x4_t s3 = vld1q_f32(cl + 12);
                                    vst1q_f32(row_f[0] + col, s0);
                                    vst1q_f32(row_f[1] + col, s1);
                                    vst1q_f32(row_f[2] + col, s2);
                                    vst1q_f32(row_f[3] + col, s3);
                                    vmx[0] = vmaxq_f32(vmx[0], s0);
                                    vmx[1] = vmaxq_f32(vmx[1], s1);
                                    vmx[2] = vmaxq_f32(vmx[2], s2);
                                    vmx[3] = vmaxq_f32(vmx[3], s3);
                                }
                            }
                            for (uint32_t strip = fast_end; strip < quad_jmax; strip += 16) {
                                const float *src = tile_base + size_t(strip) * t_rows;
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t col = strip + g * 4;
                                    if (col >= quad_jmax)
                                        break;
                                    const float *cl = src + 4 * (ri0 + g * t_rows);
                                    if (col + 16 < quad_jmax)
                                        __builtin_prefetch(cl + 16 * t_rows, 0, 0);
                                    float32x4_t sv0 = vld1q_f32(cl + 0);
                                    float32x4_t sv1 = vld1q_f32(cl + 4);
                                    float32x4_t sv2 = vld1q_f32(cl + 8);
                                    float32x4_t sv3 = vld1q_f32(cl + 12);
                                    float32x4_t svs[4] = {sv0, sv1, sv2, sv3};
                                    if (logit_softcap != 0.0f) {
                                        for (int k4 = 0; k4 < 4; ++k4)
                                            svs[k4] = vmulq_f32(vsoft, fa_fast_tanh_f32x4(svs[k4]));
                                    }
                                    if (all_zero_mask && col + 4 <= quad_jmin) {
                                        vst1q_f32(row_f[0] + col, svs[0]);
                                        vst1q_f32(row_f[1] + col, svs[1]);
                                        vst1q_f32(row_f[2] + col, svs[2]);
                                        vst1q_f32(row_f[3] + col, svs[3]);
                                        vmx[0] = vmaxq_f32(vmx[0], svs[0]);
                                        vmx[1] = vmaxq_f32(vmx[1], svs[1]);
                                        vmx[2] = vmaxq_f32(vmx[2], svs[2]);
                                        vmx[3] = vmaxq_f32(vmx[3], svs[3]);
                                    } else {
                                        for (int k4 = 0; k4 < 4; ++k4) {
                                            const uint32_t je = r_jend[k4];
                                            if (col >= je)
                                                continue;
                                            if (col + 4 <= je) {
                                                float32x4_t sv = svs[k4];
                                                if (mq[k4]) {
                                                    float32x4_t mv = vcvt_f32_f16(vld1_f16(mq[k4] + col));
                                                    sv = vbslq_f32(vcleq_f32(mv, vmthr), vninf,
                                                                   vaddq_f32(sv, mv));
                                                }
                                                vst1q_f32(row_f[k4] + col, sv);
                                                vmx[k4] = vmaxq_f32(vmx[k4], sv);
                                            } else {
                                                alignas(16) float tmp[4];
                                                vst1q_f32(tmp, svs[k4]);
                                                for (uint32_t c4 = 0; col + c4 < je; ++c4) {
                                                    float v = tmp[c4];
                                                    if (mq[k4]) {
                                                        float mv = float(mq[k4][col + c4]);
                                                        v = (mv <= -1e30f) ? -INFINITY : (v + mv);
                                                    }
                                                    row_f[k4][col + c4] = v;
                                                    if (v > mx_tail[k4])
                                                        mx_tail[k4] = v;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (int k4 = 0; k4 < 4; ++k4)
                                mx_arr[k4] = std::max(vmaxvq_f32(vmx[k4]), mx_tail[k4]);
                        } else if (quad_jmax > 0) {
                            for (uint32_t k4 = 0; k4 < n_valid; ++k4) {
                                const uint32_t je = r_jend[k4];
                                if (!je)
                                    continue;
                                const uint32_t r = r_base + k4;
                                const uint32_t tile_idx = r / plan_q.tile;
                                const uint32_t t_row0 = tile_idx * plan_q.tile;
                                const uint32_t t_rows = min_u32(plan_q.tile, m_mat - t_row0);
                                const uint32_t ri = r - t_row0;
                                const float *tile_base = s_out + size_t(t_row0) * np_k_blk;
                                float32x4_t vmx = vninf;
                                float mx_tail = -INFINITY;
                                for (uint32_t strip = 0; strip < je; strip += 16) {
                                    const float *src = tile_base + size_t(strip) * t_rows;
                                    for (uint32_t g = 0; g < 4; ++g) {
                                        const uint32_t col = strip + g * 4;
                                        if (col >= je)
                                            break;
                                        float32x4_t sv = vld1q_f32(src + 4 * (ri + g * t_rows));
                                        if (logit_softcap != 0.0f)
                                            sv = vmulq_f32(vsoft, fa_fast_tanh_f32x4(sv));
                                        if (col + 4 <= je) {
                                            if (mq[k4]) {
                                                float32x4_t mv = vcvt_f32_f16(vld1_f16(mq[k4] + col));
                                                sv =
                                                    vbslq_f32(vcleq_f32(mv, vmthr), vninf, vaddq_f32(sv, mv));
                                            }
                                            vst1q_f32(row_f[k4] + col, sv);
                                            vmx = vmaxq_f32(vmx, sv);
                                        } else {
                                            alignas(16) float tmp[4];
                                            vst1q_f32(tmp, sv);
                                            for (uint32_t c4 = 0; col + c4 < je; ++c4) {
                                                float v = tmp[c4];
                                                if (mq[k4]) {
                                                    float mv = float(mq[k4][col + c4]);
                                                    v = (mv <= -1e30f) ? -INFINITY : (v + mv);
                                                }
                                                row_f[k4][col + c4] = v;
                                                if (v > mx_tail)
                                                    mx_tail = v;
                                            }
                                        }
                                    }
                                }
                                mx_arr[k4] = std::max(vmaxvq_f32(vmx), mx_tail);
                            }
                        }

                        for (uint32_t k4 = 0; k4 < n_valid; ++k4) {
                            const uint32_t je = r_jend[k4];
                            const float mx = mx_arr[k4];
                            if (!je || !std::isfinite(mx)) {
                                inv_out[r_base + k4] = 0.0f;
                                for (uint32_t c = 0; c < p_end_max; c += 32u)
                                    memset(dst_blk + size_t(c) * 16 + size_t(l0 + k4) * 32, 0,
                                           32 * sizeof(uint16_t));
                            } else {
                                inv_out[r_base + k4] =
                                    fa_exp2_row_direct_p(row_f[k4], dst_blk, l0 + k4, je, p_end_max, mx);
                            }
                        }
                        for (uint32_t k4 = n_valid; k4 < 4u; ++k4) {
                            for (uint32_t c = 0; c < p_end_max; c += 32u)
                                memset(dst_blk + size_t(c) * 16 + size_t(l0 + k4) * 32, 0,
                                       32 * sizeof(uint16_t));
                        }
                    }

                    if (p_end_max < kp_vt) {
                        if (fast_dc_zva_enabled) {
                            char *zp = reinterpret_cast<char *>(dst_blk + size_t(p_end_max) * 16);
                            const size_t zbytes = size_t(kp_vt - p_end_max) * 16 * sizeof(uint16_t);
                            for (size_t off = 0; off < zbytes; off += cache_line_bytes)
                                cache_line_zero(zp + off);
                        } else {
                            memset(dst_blk + size_t(p_end_max) * 16, 0,
                                   size_t(kp_vt - p_end_max) * 16 * sizeof(uint16_t));
                        }
                    }
                    const size_t blk_bytes = size_t(kp_vt) * 16 * sizeof(uint16_t);
                    for (size_t off = 0; off < blk_bytes; off += cache_line_bytes)
                        cache_line_sync(reinterpret_cast<char *>(dst_blk) + off, true);
                }
                CACHE_SYNC();
            }
            return 0;
        };

        auto finish_o_cpu = [&](uint32_t h, const fa_block &blk, buffer &o_buf, const float *inv_in) -> int {
            float *out_h = out + size_t(h * gh) * h_stride;
            const uint32_t iq0 = blk.iq0;
            const uint32_t bq = blk.bq;
            const uint32_t m_mat = blk.m_mat;
            const uint32_t np_p = blk.np_p;
            const uint32_t n_strips = (m_mat + 15u) >> 4;
            auto *o_out = static_cast<float *>(o_buf.ptr);
            // Direct 4-thread parallel unpack + 4x4 NEON transpose + 1/sum scaling into out.
            FAST_OMP(omp parallel for num_threads(transfer_threads))
            for (uint32_t idx = 0; idx < vt_tiles * n_strips; ++idx) {
                const uint32_t t = idx / n_strips;
                const uint32_t strip = (idx % n_strips) * 16u;
                const uint32_t d_row0 = t * vt_tile;
                const uint32_t d_rows = min_u32(vt_tile, dv - d_row0);
                float *tile_base = o_out + size_t(d_row0) * np_p + size_t(strip) * d_rows;
                cache_range_sync(tile_base, cache_line_bytes * d_rows, false);
                for (uint32_t g = 0; g < 4; ++g) {
                    const uint32_t r = strip + g * 4u;
                    if (r >= m_mat)
                        break;
                    const float *src = tile_base + size_t(g) * 4u * d_rows;
                    if (r + 4 <= m_mat) {
                        float *dp[4];
                        const float s0 = inv_in[r + 0], s1 = inv_in[r + 1];
                        const float s2 = inv_in[r + 2], s3 = inv_in[r + 3];
                        const float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
                        const float32x4_t vs2 = vdupq_n_f32(s2), vs3 = vdupq_n_f32(s3);
                        for (uint32_t k4 = 0; k4 < 4; ++k4) {
                            const uint32_t rk = r + k4;
                            dp[k4] = out_h + size_t(rk / bq) * h_stride + size_t(iq0 + (rk % bq)) * q_stride +
                                     d_row0;
                        }
                        // Transpose into L1-local buffer first to avoid 8 KiB strided L1D set-aliasing on
                        // dst.
                        alignas(64) float tmp_o[4][max_task_rows];
                        uint32_t i = 0;
                        for (; i + 4 <= d_rows; i += 4) {
                            float32x4_t a0 = vld1q_f32(src + 4 * (i + 0));
                            float32x4_t a1 = vld1q_f32(src + 4 * (i + 1));
                            float32x4_t a2 = vld1q_f32(src + 4 * (i + 2));
                            float32x4_t a3 = vld1q_f32(src + 4 * (i + 3));
                            float32x4_t t0v = vtrn1q_f32(a0, a1), t1v = vtrn2q_f32(a0, a1);
                            float32x4_t t2v = vtrn1q_f32(a2, a3), t3v = vtrn2q_f32(a2, a3);
                            vst1q_f32(tmp_o[0] + i,
                                      vmulq_f32(vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0v),
                                                                                 vreinterpretq_f64_f32(t2v))),
                                                vs0));
                            vst1q_f32(tmp_o[1] + i,
                                      vmulq_f32(vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1v),
                                                                                 vreinterpretq_f64_f32(t3v))),
                                                vs1));
                            vst1q_f32(tmp_o[2] + i,
                                      vmulq_f32(vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0v),
                                                                                 vreinterpretq_f64_f32(t2v))),
                                                vs2));
                            vst1q_f32(tmp_o[3] + i,
                                      vmulq_f32(vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1v),
                                                                                 vreinterpretq_f64_f32(t3v))),
                                                vs3));
                        }
                        for (; i < d_rows; ++i) {
                            tmp_o[0][i] = src[4 * i + 0] * s0;
                            tmp_o[1][i] = src[4 * i + 1] * s1;
                            tmp_o[2][i] = src[4 * i + 2] * s2;
                            tmp_o[3][i] = src[4 * i + 3] * s3;
                        }
                        for (uint32_t k4 = 0; k4 < 4; ++k4)
                            memcpy(dp[k4], tmp_o[k4], size_t(d_rows) * sizeof(float));
                    } else {
                        const uint32_t nv = m_mat - r;
                        for (uint32_t k4 = 0; k4 < nv; ++k4) {
                            const uint32_t rk = r + k4;
                            const float sc = inv_in[rk];
                            float *dst_r = out_h + size_t(rk / bq) * h_stride +
                                           size_t(iq0 + (rk % bq)) * q_stride + d_row0;
                            for (uint32_t i = 0; i < d_rows; ++i)
                                dst_r[i] = src[4 * i + k4] * sc;
                        }
                    }
                }
            }
            return 0;
        };

        if (!rc && n_blocks == 1) {
            float *inv0 = inv_pool.data();
            for (uint32_t h = 0; h < n_kv && !rc; ++h) {
                if (!rc)
                    rc = pack_kv_head(h, 0);
                if (!rc)
                    rc = pack_q_block(h, blocks[0], ctx.fa_in_buf[0]);
                if (!rc)
                    rc = run_qkt_npu(0, blocks[0], ctx.fa_in_buf[0], ctx.fa_s_buf[0]);
                if (!rc)
                    rc = run_softmax_cpu(blocks[0], ctx.fa_s_buf[0], ctx.fa_p_buf[0], inv0);
                if (!rc)
                    rc = run_vtpt_npu(0, blocks[0], ctx.fa_p_buf[0], ctx.fa_o_buf[0]);
                if (!rc)
                    rc = finish_o_cpu(h, blocks[0], ctx.fa_o_buf[0], inv0);
            }
        } else if (!rc && n_blocks >= 2) {
            // Continuous double-buffered NPU || CPU pipeline across all n_kv * n_blocks items.
            const uint32_t n_total = n_kv * n_blocks;
            if (!rc)
                rc = pack_kv_head(0, 0);
            if (!rc)
                rc = pack_q_block(0, blocks[0], ctx.fa_in_buf[0]);
            if (!rc) {
                // Overlap prologue Q[0]*K^T on NPU with packing Q[1] on CPU.
                device->fa_worker.dispatch(
                    [&]() -> int { return run_qkt_npu(0, blocks[0], ctx.fa_in_buf[0], ctx.fa_s_buf[0]); });
                int crc = pack_q_block(1u / n_blocks, blocks[1u % n_blocks], ctx.fa_in_buf[1]);
                int nrc = device->fa_worker.wait();
                rc = crc ? crc : nrc;
            }

            for (uint32_t idx = 0; idx < n_total && !rc; ++idx) {
                const uint32_t cur = idx & 1u;
                const uint32_t oth = cur ^ 1u;
                const uint32_t bi = idx % n_blocks;
                const bool do_vtpt = (idx > 0);
                const bool do_qkt = (idx + 1 < n_total);
                const uint32_t h_prv = do_vtpt ? ((idx - 1u) / n_blocks) : 0u;
                const uint32_t b_prv = do_vtpt ? ((idx - 1u) % n_blocks) : 0u;
                const uint32_t h_nxt = do_qkt ? ((idx + 1u) / n_blocks) : 0u;
                const uint32_t b_nxt = do_qkt ? ((idx + 1u) % n_blocks) : 0u;

                if (do_vtpt || do_qkt) {
                    const uint32_t kv_prv = h_prv % n_kv_slots;
                    const uint32_t kv_nxt = h_nxt % n_kv_slots;
                    device->fa_worker.dispatch(
                        [&, oth, do_vtpt, do_qkt, b_prv, b_nxt, kv_prv, kv_nxt]() -> int {
                            return run_fa_npu_pair(do_vtpt, kv_prv, do_vtpt ? &blocks[b_prv] : nullptr,
                                                   &ctx.fa_p_buf[oth], &ctx.fa_o_buf[oth], do_qkt, kv_nxt,
                                                   do_qkt ? &blocks[b_nxt] : nullptr, &ctx.fa_in_buf[oth],
                                                   &ctx.fa_s_buf[oth]);
                        });
                }
                int crc = 0;
                float *inv_cur = inv_pool.data() + size_t(cur) * max_m_mat;
                if (idx >= 2)
                    crc = finish_o_cpu((idx - 2u) / n_blocks, blocks[(idx - 2u) % n_blocks],
                                       ctx.fa_o_buf[cur], inv_cur);
                if (!crc)
                    crc = run_softmax_cpu(blocks[bi], ctx.fa_s_buf[cur], ctx.fa_p_buf[cur], inv_cur);
                if (!crc && idx + 2u < n_total)
                    crc = pack_q_block((idx + 2u) / n_blocks, blocks[(idx + 2u) % n_blocks],
                                       ctx.fa_in_buf[cur]);
                // Overlap packing KV head h+1 into its disjoint slot (n_kv_slots=3 when n_blocks==2).
                if (!crc && idx + 2u < n_total && ((idx + 2u) % n_blocks) == 0) {
                    const uint32_t h_ahead = (idx + 2u) / n_blocks;
                    crc = pack_kv_head(h_ahead, h_ahead % n_kv_slots);
                }
                int nrc = (do_vtpt || do_qkt) ? device->fa_worker.wait() : 0;
                rc = crc ? crc : nrc;
            }
            if (!rc) {
                const uint32_t last = n_total - 1u;
                const uint32_t last_slot = last & 1u;
                const uint32_t prev_slot = last_slot ^ 1u;
                const uint32_t h_last = last / n_blocks;
                const uint32_t b_last = last % n_blocks;
                device->fa_worker.dispatch([&, h_last, b_last, last_slot]() -> int {
                    return run_vtpt_npu(h_last % n_kv_slots, blocks[b_last], ctx.fa_p_buf[last_slot],
                                        ctx.fa_o_buf[last_slot]);
                });
                int crc =
                    finish_o_cpu((last - 1u) / n_blocks, blocks[(last - 1u) % n_blocks],
                                 ctx.fa_o_buf[prev_slot], inv_pool.data() + size_t(prev_slot) * max_m_mat);
                int nrc = device->fa_worker.wait();
                rc = crc ? crc : nrc;
                if (!rc)
                    rc = finish_o_cpu(h_last, blocks[b_last], ctx.fa_o_buf[last_slot],
                                      inv_pool.data() + size_t(last_slot) * max_m_mat);
            }
        }
        memset(ctx.commands.key, 0, sizeof(ctx.commands.key));
        if (device->lock_per_submit) {
            int unlock_rc = lock_fd(device->fd, LOCK_UN);
            if (!rc && unlock_rc)
                rc = unlock_rc;
        }
        device->failed = rc < 0 && rc != -ENOTSUP;
        if (!rc && device->profile)
            device->matmuls += 2u * n_kv;
        return rc == nonfinite_input ? -ERANGE : rc;
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        return -EIO;
    }
#else
    (void)q_h_stride;
    (void)q_q_stride;
    (void)q_scale;
    (void)k_h_stride;
    (void)k_tok_stride;
    (void)v_h_stride;
    (void)v_tok_stride;
    (void)mask;
    (void)mask_stride;
    (void)causal_base;
    (void)logit_softcap;
    (void)out_h_stride;
    (void)out_q_stride;
    return -ENOTSUP;
#endif
}

int freerknpu_flash_attn_f16(freerknpu_device *device, uint32_t n_kv, uint32_t gh, uint32_t n_q, uint32_t dk,
                             uint32_t dv, uint32_t j_len, const uint16_t *q, const uint16_t *k,
                             const uint16_t *vt, const uint16_t *mask, uint32_t mask_stride,
                             int32_t causal_base, float logit_softcap, float *out, uint32_t out_h_stride,
                             uint32_t out_q_stride) {
    if (!q || !vt)
        return -EINVAL;
    return flash_attn_f16_impl(device, n_kv, gh, n_q, dk, dv, j_len, q, nullptr, 0, 0, 1.0f, k, 0, 0, vt,
                               nullptr, 0, 0, mask, mask_stride, causal_base, logit_softcap, out,
                               out_h_stride, out_q_stride);
}

int freerknpu_flash_attn_strided(freerknpu_device *device, uint32_t n_kv, uint32_t gh, uint32_t n_q,
                                 uint32_t dk, uint32_t dv, uint32_t j_len, const float *q_f32,
                                 uint32_t q_h_stride, uint32_t q_q_stride, float q_scale, const uint16_t *k,
                                 uint32_t k_h_stride, uint32_t k_tok_stride, const uint16_t *v,
                                 uint32_t v_h_stride, uint32_t v_tok_stride, const uint16_t *mask,
                                 uint32_t mask_stride, int32_t causal_base, float logit_softcap, float *out,
                                 uint32_t out_h_stride, uint32_t out_q_stride) {
    if (!q_f32 || !v || !q_h_stride || !q_q_stride || !k_tok_stride || !v_tok_stride ||
        (n_kv > 1 && (!k_h_stride || !v_h_stride)) || !std::isfinite(q_scale))
        return -EINVAL;
    return flash_attn_f16_impl(device, n_kv, gh, n_q, dk, dv, j_len, nullptr, q_f32, q_h_stride, q_q_stride,
                               q_scale, k, k_h_stride, k_tok_stride, nullptr, v, v_h_stride, v_tok_stride,
                               mask, mask_stride, causal_base, logit_softcap, out, out_h_stride,
                               out_q_stride);
}
