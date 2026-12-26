#include "freerknpu.h"
#include "device_discovery.h"
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <initializer_list>
#include <libdrm/drm.h>
#include <memory>
#include <mutex>
#include <new>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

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

using u16x8 = uint16_t __attribute__((vector_size(16)));

// Vendor DRM ABI (drivers/gpu/drm/rockchip/rknpu).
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

static_assert(sizeof(mem_create) == 48 && sizeof(mem_map) == 16 && sizeof(mem_destroy) == 16 &&
              sizeof(mem_sync) == 32);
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
    uint32_t key[6]{};
    rocket_task tasks[max_rocket_tasks]{};
};

struct freerknpu_weight {
    freerknpu_device *dev;
    std::vector<buffer> strips;
    uint32_t n, k;
    freerknpu_weight *next;
    std::unique_ptr<command_cache[]> commands;
    uint32_t decode_lanes = 0;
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
    buffer spare_input{}, spare_output{};
    command_cache commands{};
    vendor_submit cached_submit{};

    void shutdown() {
        if (fd < 0)
            return;
        for (buffer *buf :
             {&task_buf, &commands.buf, &output_buf, &weight_buf, &input_buf, &spare_input, &spare_output})
            release(*buf);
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

    int reserve(buffer &buf, uint32_t bytes) {
        // Rocket PREP/FINI sync the entire allocation, even for smaller projections.
        if (use_rocket && (&buf == &input_buf || &buf == &output_buf)) {
            auto &spare = &buf == &input_buf ? spare_input : spare_output;
            if ((bytes > buf.size && spare.size > buf.size) ||
                (buf.size >= cache_parallel_bytes && bytes <= buf.size / 2 && spare.size < buf.size))
                std::swap(buf, spare);
        }
        buf.active = bytes;
        if (bytes <= buf.size)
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
                           (&buf == &task_buf ? mem_kernel_mapping : 0);
            create.size = size;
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
        buf.device_owned = use_rocket;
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
            if (&buf == &output_buf && to_device) {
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

    int prepare_write(buffer &buf, uint32_t bytes) {
        if (int rc = reserve(buf, bytes))
            return rc;
        return buf.device_owned ? sync(buf, false) : 0;
    }

    int pack_weights(buffer &buf, uint32_t n, uint32_t k, uint32_t stride, const uint16_t *src) {
        uint32_t np = align_up(n), kp = align_up(k);
        if (int rc = prepare_write(buf, np * kp * 2))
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
                for (uint32_t p = 0; p < kp; p += 32)
                    for (uint32_t l = 0; l < 16; ++l, out += 32) {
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
                        if (!use_rocket && fast_cache_enabled)
                            cache_line_sync(out, true);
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
            for (uint32_t p = 0; p < kp; p += 32) {
                u16x8 maxima[4] = {};
                for (uint32_t r = 0; r < m; r += tile) {
                    const uint32_t rows = min_u32(tile, m - r);
                    auto *dst = in + r * kp + p * rows;
                    for (uint32_t i = 0; i < rows; ++i) {
                        const auto *row = src + size_t(r + i) * stride + p;
                        for (uint32_t j = 0; j < 4; ++j)
                            copy_fp16x8(dst + 8 * (j * rows + i), row + 8 * j, maxima[j]);
                    }
                }
                for (auto bits : maxima)
                    bad |= has_nonfinite_fp16(bits);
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
                     const buffer &weight, rocket_job &job, command_cache &cache) {
        auto &command_buf = cache.buf;
        auto &cached_key = cache.key;
        auto &cached_tasks = cache.tasks;
        uint32_t np = align_up(n);
        uint32_t cores = use_rocket ? 1 : core_count(np);
        uint32_t total = cores * tiles;
        if (use_rocket && tiles > max_rocket_tasks)
            return -EINVAL;
        if (int rc = reserve(output_buf, m * np * 4))
            return rc;
        if (int rc = reserve(command_buf, total * command_bytes))
            return rc;
        if (!use_rocket) {
            if (int rc = reserve(task_buf, total * sizeof(vendor_task)))
                return rc;
        }

        if (int rc = sync(output_buf, true))
            return rc;

        uint32_t current_key[6] = {m, np, kp, input.dma, weight.dma, output_buf.dma};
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
                                   input.dma + row * kp * 2, weight.dma + bank_start * kp * 2,
                                   output_buf.dma + row * np * 4 + bank_start * rows * 4, next_command,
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
            job.out_bo_handles = uintptr_t(&output_buf.handle);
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
                if (int rc = sync(output_buf, false)) {
                    // The job was submitted, so the kernel may still own the BOs.
                    submit_failed = true;
                    return rc;
                }
        }
        return 0;
    }

    int finish_strip(uint32_t m, uint32_t n, uint32_t dst_stride, uint32_t n0, uint32_t tile, uint32_t tiles,
                     float *dst, bool accumulate) {
        if (use_rocket && output_buf.device_owned) {
            if (int rc = sync(output_buf, false)) {
                submit_failed = true;
                return rc;
            }
        }
        const uint32_t np = align_up(n), strips = np / 16;
        auto *out = static_cast<float *>(output_buf.ptr);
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

    submit_context &lane(uint32_t i) {
        return i ? extra[i - 1] : static_cast<submit_context &>(*this);
    }

    uint32_t lanes(uint32_t n) const {
        return extra ? core_count(n) : 1;
    }

    int sync_inputs(uint32_t count, bool to_device) {
        if (shared_vm || count == 1) {
            if (!to_device && (!use_rocket || submit_failed || !input_buf.device_owned))
                return 0;
            int rc = sync(input_buf, to_device);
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
    uint16_t *inputs[3];
    for (uint32_t i = 0; i < copies; ++i) {
        auto &ctx = device->lane(i);
        if (int rc = ctx.prepare_write(ctx.input_buf, plan.rows * kp * 2))
            return rc;
        inputs[i] = static_cast<uint16_t *>(ctx.input_buf.ptr);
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
            if (int rc = device->sync_inputs(lanes, true))
                return rc;
        rocket_job jobs[3]{};
        uint32_t queued = 0;
        int rc = 0;
        for (; queued < lanes; ++queued) {
            auto &ctx = device->lane(queued);
            const auto &input = device->shared_vm ? device->input_buf : ctx.input_buf;
            buffer weight = packed ? packed->strips[base + (compact ? 0 : queued)] : ctx.weight_buf;
            if (compact)
                weight.dma += columns[queued].start * kp * 2;
            const bool reuse = packed && packed->commands && plan.tiles * command_bytes <= max_cached_bytes;
            auto &cache = reuse ? packed->commands[base + queued] : ctx.commands;
            rc = ctx.submit_strip(plan.rows, columns[queued].width, kp, plan.tile, plan.tiles, input, weight,
                                  jobs[queued], cache);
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
                                                      plan.tile, plan.tiles, c, k0 != 0);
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
    return !w || w->dev != device ? -EINVAL : multiply(device, m, w->n, w->k, a, nullptr, w, c);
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
        auto *weight = new (std::nothrow)
            freerknpu_weight{device, std::move(strips), n, k, device->weights, std::move(commands)};
        if (!weight)
            return -ENOMEM;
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
                                                          k, src)) {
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
