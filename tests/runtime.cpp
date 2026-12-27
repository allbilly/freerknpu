// Exercise the real C entry points without opening a device or submitting work.
#include "../src/freerknpu.cpp"
#include <cstdarg>
#include <vector>

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                               \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)

static bool available, vendor, check_113;
static freerknpu_device *dev;
static unsigned submit_ioctls;
static unsigned created, released, submitted, syncs;
static unsigned open_eintr, ioctl_eintr;
static unsigned rocket_weight_handle, rocket_weight_finis, rocket_weight_preps;
static unsigned command_finis, command_preps;
enum class Fault { none, submit, wait };
static Fault fault;
static bool multi, shared, chained;
static bool readonly_output;
static bool sync_batch;
static unsigned attempts;
static unsigned outputs;
static unsigned prepared_command_finis;
static unsigned started, waited;
static int owner[32];
static int32_t last_create_domain, last_submit_domain;
static unsigned domain_resets;

extern "C" FILE *__wrap_fopen(const char *path, const char *) {
    CHECK(!strcmp(path, "/proc/device-tree/compatible"));
    FILE *f = tmpfile();
    CHECK(f && fputs("rockchip,rk3588s", f) >= 0);
    rewind(f);
    return f;
}

extern "C" ssize_t __wrap_readlink(const char *path, char *buf, size_t size) {
    CHECK(!strcmp(path, "/sys/class/drm/card0/device/driver") && size >= 5);
    memcpy(buf, "rknpu", 5);
    return 5;
}

// Fortified glibc can redirect readlink under sanitizer instrumentation.
extern "C" ssize_t __wrap___readlink_chk(const char *path, char *buf, size_t size, size_t capacity) {
    CHECK(size <= capacity);
    return __wrap_readlink(path, buf, size);
}

extern "C" int __wrap_open(const char *path, int, ...) {
    if (available && !strcmp(path, vendor ? "/dev/dri/card1" : "/dev/accel/accel1")) {
        if (open_eintr) {
            --open_eintr;
            errno = EINTR;
            return -1;
        }
        FILE *f = tmpfile();
        CHECK(f && !ftruncate(fileno(f), 32 << 20));
        int fd = dup(fileno(f));
        fclose(f);
        CHECK(fd >= 0);
        return fd;
    }
    errno = !strcmp(path, "/dev/dri/card0") ? EACCES : ENOENT;
    return -1;
}

// Fortified glibc can redirect 2-argument open to __open_2.
extern "C" int __wrap___open_2(const char *path, int oflag) {
    return __wrap_open(path, oflag);
}

extern "C" int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *data = va_arg(args, void *);
    va_end(args);
    if (ioctl_eintr) {
        --ioctl_eintr;
        errno = EINTR;
        return -1;
    }
    if (request == DRM_IOCTL_VERSION) {
        strcpy(static_cast<drm_version *>(data)->name, vendor ? "rknpu" : "rocket");
        return 0;
    }
    if (request == rocket_parallel) {
        auto &submit = *static_cast<rocket_submit *>(data);
        if (!submit.job_count) {
            if (!shared) {
                errno = ENOTTY;
                return -1;
            }
            submit.reserved = rocket_parallel_v1;
            submit.jobs = chained ? rocket_chain : 0;
            if (readonly_output)
                submit.jobs |= rocket_cap_output;
            if (sync_batch)
                submit.jobs |= rocket_sync_batch;
            return 0;
        }
        ++submit_ioctls;
        CHECK(shared && submit.job_count == 3 && fd == dev->fd);
        if (sync_batch) {
            auto *jobs = reinterpret_cast<rocket_job *>(submit.jobs);
            if (submit.reserved == rocket_sync_batch) {
                CHECK(!dev->input_buf.device_owned);
                if (++attempts == 1 || attempts == 3) {
                    errno = attempts == 1 ? EAGAIN : ETIMEDOUT;
                    return -1;
                }
            } else {
                CHECK(attempts == 1 && submit.reserved == rocket_chain && dev->input_buf.device_owned);
            }
            for (unsigned i = 0; i < 3; ++i) {
                CHECK(jobs[i].task_count == 1);
                auto &out = dev->lane(i).output_buf;
                CHECK(out.device_owned);
                float row[32];
                std::fill_n(row, 32, float(i + attempts));
                CHECK(pwrite(fd, row, sizeof(row), off_t(out.handle) << 20) == sizeof(row));
            }
            ++submitted;
            return 0;
        }
        CHECK(submit.reserved == (chained ? rocket_chain : 0));
        auto *jobs = reinterpret_cast<rocket_job *>(submit.jobs);
        for (unsigned i = 0; i < 3; ++i) {
            auto &lane = dev->lane(i);
            auto *in = reinterpret_cast<uint32_t *>(jobs[i].in_bo_handles);
            auto *weight = dev->weights;
            while (weight && weight->strips[weight->decode_lanes ? 0 : i].handle != in[2])
                weight = weight->next;
            auto &commands = weight && weight->commands ? weight->commands[i].buf : lane.commands.buf;
            CHECK(in[0] == commands.handle && in[1] == dev->input_buf.handle);
            CHECK(!i || !lane.input_buf.handle);
            CHECK(jobs[i].task_count == 2);
            auto *cmd = static_cast<uint64_t *>(commands.ptr);
            uint64_t link = chained ? commands.dma + command_bytes : 0;
            CHECK(cmd[108] == (0x0101000000000010ULL | (link << 16)));
            CHECK(cmd[109] == (chained ? 0x0101000000370014ULL : 0x0101000000000014ULL));
            CHECK(cmd[command_words + 108] == 0x0101000000000010ULL);
            CHECK(cmd[command_words + 109] == 0x0101000000000014ULL);
            CHECK(owner[in[2]] == fd &&
                  *reinterpret_cast<uint32_t *>(jobs[i].out_bo_handles) == lane.output_buf.handle);
            started |= 1u << i;
            if (++submitted == 2 && fault == Fault::submit) {
                errno = ERANGE;
                return -1;
            }
        }
        return 0;
    }
    CHECK(dev);
    unsigned index = 0;
    if (multi)
        while (index < 3 && dev->lane(index).fd != fd)
            ++index;
    CHECK(index < 3 && dev->lane(index).fd == fd);
    switch (request) {
    case _IOWR('d', 0x40, vendor_action): {
        auto &act = *static_cast<vendor_action *>(data);
        CHECK(vendor && act.flags == vendor_act_set_domain && act.value == 0);
        ++domain_resets;
        return 0;
    }
    case _IOWR('d', 0x42, mem_create): {
        auto &bo = *static_cast<mem_create *>(data);
        last_create_domain = bo.iommu_domain_id;
        bo.handle = ++created;
        bo.obj_addr = bo.dma_addr = created << 20;
        return 0;
    }
    case _IOWR('d', 0x43, mem_map): {
        auto &map = *static_cast<mem_map *>(data);
        map.offset = map.handle << 20;
        return 0;
    }
    case _IOWR('d', 0x45, mem_sync):
        ++syncs;
        if (submitted && fault == Fault::wait) {
            CHECK(static_cast<mem_sync *>(data)->flags == mem_sync_from_device);
            errno = ETIMEDOUT;
            return -1;
        }
        return 0;
    case _IOWR('d', 0x46, rocket_create):
        CHECK(readonly_output);
        ++outputs;
        [[fallthrough]];
    case _IOWR('d', 0x45, rocket_create):
        CHECK(shared);
        [[fallthrough]];
    case _IOWR('d', 0x40, rocket_create): {
        auto &bo = *static_cast<rocket_create *>(data);
        CHECK(bo.size <= (1 << 20));
        bo.offset = bo.dma_address = ++created << 20;
        bo.handle = created;
        CHECK(created < 32);
        owner[created] = fd;
        return 0;
    }
    case _IOW('d', 0x43, rocket_fini):
        if (shared)
            for (auto *weight = dev->weights; weight; weight = weight->next)
                for (unsigned i = 0; i < 3; ++i)
                    if (weight->commands &&
                        static_cast<rocket_fini *>(data)->handle == weight->commands[i].buf.handle)
                        ++prepared_command_finis;
        if (readonly_output)
            for (unsigned i = 0; i < 3; ++i)
                CHECK(static_cast<rocket_fini *>(data)->handle != dev->lane(i).output_buf.handle);
        if (static_cast<rocket_fini *>(data)->handle == dev->lane(index).commands.buf.handle)
            ++command_finis;
        if (static_cast<rocket_fini *>(data)->handle == rocket_weight_handle)
            ++rocket_weight_finis;
        return 0;
    case _IOWR('d', 0x44, mem_destroy):
    case DRM_IOCTL_GEM_CLOSE:
        ++released;
        return 0;
    case _IOWR('d', 0x41, vendor_submit):
    case _IOW('d', 0x41, rocket_submit): {
        ++submit_ioctls;
        ++submitted;
        if (vendor)
            last_submit_domain = int32_t(static_cast<vendor_submit *>(data)->iommu_domain_id);
        if (multi) {
            auto &lane = dev->lane(index);
            auto *submit = static_cast<rocket_submit *>(data);
            CHECK(submit->job_count == 1 && !(started & (1u << index)));
            auto *job = reinterpret_cast<rocket_job *>(submit->jobs);
            CHECK(job->in_bo_handle_count == 3 && job->out_bo_handle_count == 1);
            auto *in = reinterpret_cast<uint32_t *>(job->in_bo_handles);
            CHECK(in[0] == lane.commands.buf.handle && in[1] == lane.input_buf.handle);
            CHECK(*reinterpret_cast<uint32_t *>(job->out_bo_handles) == lane.output_buf.handle);
            for (unsigned h : {in[0], in[1], in[2], lane.output_buf.handle})
                CHECK(h && h <= created && owner[h] == fd);
            uint16_t packed[32 * 32];
            CHECK(pread(fd, packed, sizeof(packed), off_t(in[2]) << 20) == sizeof(packed));
            for (unsigned c = 0; c < 32; ++c)
                CHECK(packed[c * 32] == (index * 32 + c < 95 ? index * 32 + c + 1 : 0));
            auto *input = static_cast<uint16_t *>(lane.input_buf.ptr);
            for (unsigned i = 0; i < 64; ++i)
                CHECK(input[(i % 32 / 8 * 2 + i / 32) * 8 + i % 8] == i + 1);
            started |= 1u << index;
        }
        if (fault == Fault::submit && (!multi || submitted == 2)) {
            // Driver ERANGE must not be mistaken for a rejected input.
            errno = ERANGE;
            return -1;
        }
        if (fault == Fault::none && check_113) {
            if (vendor) {
                auto *submit = static_cast<vendor_submit *>(data);
                CHECK(submit->task_number == 2 && submit->timeout == 6000);
            } else {
                auto *job = reinterpret_cast<rocket_job *>(static_cast<rocket_submit *>(data)->jobs);
                auto *tasks = reinterpret_cast<rocket_task *>(job->tasks);
                CHECK(job->task_count == 2 && tasks[0].regcmd_count == 112);
                CHECK(tasks[1].regcmd == tasks[0].regcmd + 896);
            }
            auto *out = static_cast<float *>(dev->output_buf.ptr);
            // 113 rows: one full task and a one-row tail, four channels per group.
            for (unsigned r = 0; r < 113; ++r)
                for (unsigned c = 0; c < 32; ++c)
                    out[r == 112 ? r * 32 + c : (c / 4 * 112 + r) * 4 + c % 4] = r * 32 + c;
        }
        return 0;
    }
    case _IOW('d', 0x42, rocket_prep): {
        if (shared && started)
            for (unsigned i = 1; i < 3; ++i)
                if (static_cast<rocket_prep *>(data)->handle == dev->lane(i).output_buf.handle)
                    index = i;
        if (static_cast<rocket_prep *>(data)->handle == dev->lane(index).commands.buf.handle)
            ++command_preps;
        if (multi && (started & (1u << index))) {
            CHECK(started == 7 || fault == Fault::submit);
            auto &lane = dev->lane(index);
            if (static_cast<rocket_prep *>(data)->handle == lane.output_buf.handle) {
                CHECK(!(waited & (1u << index)));
                waited |= 1u << index;
                if (fault == Fault::wait && index == 1) {
                    errno = ETIMEDOUT;
                    return -1;
                }
                unsigned rows = shared ? 113 : 2;
                std::vector<float> out(rows * 32);
                for (unsigned r = 0; r < rows; ++r) {
                    unsigned base = r / 112 * 112;
                    unsigned height = min_u32(112, rows - base);
                    for (unsigned c = 0; c < 32; ++c)
                        out[base * 32 + (c / 4 * height + r - base) * 4 + c % 4] =
                            100 * r + index * 32 + c + (submitted == 6 ? 2 : 1);
                }
                const auto bytes = out.size() * sizeof(float);
                CHECK(pwrite(fd, out.data(), bytes, off_t(lane.output_buf.handle) << 20) == ssize_t(bytes));
            }
        }
        if (static_cast<rocket_prep *>(data)->handle == rocket_weight_handle)
            ++rocket_weight_preps;
        timespec now{};
        CHECK(!clock_gettime(CLOCK_MONOTONIC, &now));
        int64_t left = static_cast<rocket_prep *>(data)->timeout_ns - now.tv_sec * 1000000000LL - now.tv_nsec;
        CHECK(left > 5000000000LL && left <= 6000000000LL);
        if (!multi && submitted && fault == Fault::wait) {
            errno = ETIMEDOUT;
            return -1;
        }
        return 0;
    }
    default:
        CHECK(false);
    }
}

static void check_close(const char *expected) {
    FILE *capture = tmpfile();
    int saved = dup(STDERR_FILENO);
    CHECK(capture && saved >= 0);
    CHECK(dup2(fileno(capture), STDERR_FILENO) >= 0);
    freerknpu_close(dev);
    fflush(stderr);
    CHECK(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    rewind(capture);
    char line[256] = {};
    CHECK(strlen(expected) < sizeof(line));
    CHECK(fread(line, 1, sizeof(line), capture) == strlen(expected));
    CHECK(!strcmp(line, expected));
    fclose(capture);
}

static void exercise(Fault mode) {
    CHECK(!setenv("FREERKNPU_ROCKET_CORES", "1", 1));
    created = released = submitted = syncs = 0;
    rocket_weight_handle = rocket_weight_finis = rocket_weight_preps = 0;
    command_finis = command_preps = 0;
    open_eintr = mode == Fault::none ? 1 : 0;
    ioctl_eintr = mode == Fault::none ? 1 : 0;
    fault = mode;
    check_113 = true;
    CHECK(!freerknpu_open(&dev, "auto") && dev->use_rocket != vendor);
    CHECK(open_eintr == 0 && ioctl_eintr == 0);
    int fd = dev->fd;
    std::vector<uint16_t> a(113 * 64), w(32 * 64);
    std::vector<float> c(113 * 32);
    for (unsigned i = 0; i < a.size(); ++i)
        a[i] = i;
    for (unsigned i = 0; i < w.size(); ++i)
        w[i] = i + 1;
    freerknpu_weight *weight = nullptr;
    rocket_weight_handle = 1;
    CHECK(!freerknpu_weight_prepare(dev, 32, 64, w.data(), &weight));
    CHECK(weight->strips.size() == 1 && weight->strips[0].handle == rocket_weight_handle);
    if (!vendor)
        CHECK(rocket_weight_preps == 1 && rocket_weight_finis == 1);
    auto *packed = static_cast<uint16_t *>(weight->strips[0].ptr);
    for (unsigned i = 0; i < w.size(); ++i) {
        unsigned row = i / 64, col = i % 64;
        CHECK(packed[row / 16 * 1024 + col / 32 * 512 + row % 16 * 32 + col % 32] == w[i]);
    }
    int rc = freerknpu_matmul_prepared(dev, 113, a.data(), weight, c.data());
    CHECK(submitted == 1);
    if (mode == Fault::none) {
        CHECK(!rc);
        auto *in = static_cast<uint16_t *>(dev->input_buf.ptr);
        for (unsigned i = 0; i < a.size(); ++i) {
            unsigned row = i / 64, col = i % 64;
            CHECK(in[row == 112 ? i : (col / 8 * 112 + row) * 8 + col % 8] == a[i]);
        }
        for (unsigned i = 0; i < c.size(); ++i)
            CHECK(c[i] == i);
        auto *cmd = static_cast<uint64_t *>(dev->commands.buf.ptr);
        CHECK(cmd[8] == 0x0201007000011020ULL && cmd[112 + 8] == 0x0201000100011020ULL);
        CHECK(cmd[108] ==
              (0x0101000000000010ULL | (vendor ? uint64_t(dev->commands.buf.dma + 896) << 16 : 0)));
        CHECK(cmd[111] == 0x00810000000d0008ULL);
        CHECK(syncs == (vendor && !fast_cache_enabled ? 6u : 0u));
        if (!vendor) {
            // Repeated shapes and addresses reuse the device-owned commands.
            CHECK(!freerknpu_matmul_prepared(dev, 113, a.data(), weight, c.data()));
            CHECK(submitted == 2 && rocket_weight_finis == 1 && rocket_weight_preps == 1);
            CHECK(command_preps == 1 && command_finis == 1);
            // Unprepared weight_buf must PREP before reuse after a non-finite A error.
            a[0] = 0x7c00;
            CHECK(freerknpu_matmul(dev, 113, 32, 64, a.data(), w.data(), c.data()) == -ERANGE);
            a[0] = 0;
            CHECK(!freerknpu_matmul(dev, 113, 32, 64, a.data(), w.data(), c.data()));
            CHECK(submitted == 3);
            CHECK(command_preps == 2 && command_finis == 2);
        }
    } else {
        CHECK(rc == (mode == Fault::submit ? -ERANGE : -ETIMEDOUT));
        CHECK(freerknpu_matmul_prepared(dev, 113, a.data(), weight, c.data()) == -EIO);
        freerknpu_weight *other = nullptr;
        CHECK(freerknpu_weight_prepare(dev, 32, 64, w.data(), &other) == -EIO && !other);
        CHECK(submitted == 1);
    }
    if (mode == Fault::none) {
        // Crossing the strip boundary allocates two weights and submits twice.
        check_113 = false;
        constexpr uint32_t width = max_strip_n + 32;
        std::vector<uint16_t> wide_w(width * 32, 0), wide_a(32, 0);
        std::vector<float> wide_c(width, 0.0f);
        freerknpu_weight *wide = nullptr;
        CHECK(!freerknpu_weight_prepare(dev, width, 32, wide_w.data(), &wide));
        CHECK(wide->strips.size() == 2);
        unsigned prev_submitted = submitted;
        CHECK(!freerknpu_matmul_prepared(dev, 1, wide_a.data(), wide, wide_c.data()));
        CHECK(submitted == prev_submitted + 2);
        freerknpu_weight_free(dev, wide);
    }
    freerknpu_weight_free(dev, weight);
    char expected[128];
    unsigned matmuls = mode == Fault::none ? (vendor ? 2u : 4u) : 0u;
    snprintf(expected, sizeof(expected), "FreeRKNPU: driver=%s matmuls=%u submissions=%u\n",
             vendor ? "rknpu" : "rocket", matmuls, mode == Fault::submit ? 0u : submitted);
    check_close(expected);
    CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    const unsigned extra_output = max_strip_n * sizeof(float) > 16384 ? 1 : 0;
    unsigned expected_created =
        (vendor ? 5u : (mode == Fault::none ? 5u : 4u)) + (mode == Fault::none ? 2u + extra_output : 0u);
    CHECK(created == expected_created && released == (mode == Fault::none ? created : 0));
}

static void exercise_batch() {
    multi = sync_batch = true;
    fault = Fault::none;
    submit_ioctls = started = created = released = attempts = submitted = 0;
    CHECK(!freerknpu_open(&dev, "rocket") && dev->sync_batch);
    for (const char *driver : {"rocket", "auto"}) {
        CHECK(!setenv("FREERKNPU_DRIVER", driver, 1));
        CHECK(freerknpu_prefers_matmul(1, 96, 32));
        CHECK(!setenv("FREERKNPU_FORCE_MATMUL", "cpu", 1));
        CHECK(!freerknpu_prefers_matmul(1, 96, 32));
        CHECK(!unsetenv("FREERKNPU_FORCE_MATMUL"));
        CHECK(!setenv("FREERKNPU_ROCKET_CORES", "1", 1));
        CHECK(!freerknpu_prefers_matmul(1, 96, 32));
        CHECK(!unsetenv("FREERKNPU_ROCKET_CORES"));
        for (const char *option : {"FREERKNPU_ROCKET_SHARED_VM", "FREERKNPU_ROCKET_READONLY_OUTPUT"}) {
            CHECK(!setenv(option, "0", 1));
            CHECK(!freerknpu_prefers_matmul(1, 96, 32));
            CHECK(!unsetenv(option));
        }
    }
    CHECK(!unsetenv("FREERKNPU_DRIVER"));
    uint16_t a[32]{}, w[96 * 32]{};
    float dst[96]{};
    freerknpu_weight *weight = nullptr;
    CHECK(!freerknpu_weight_prepare(dev, 96, 32, w, &weight));
    CHECK(!weight->decode_lanes);
    for (unsigned call : {1u, 2u}) {
        CHECK(!freerknpu_matmul_prepared(dev, 1, a, weight, dst));
        CHECK(submit_ioctls == call + 1); // First synchronous attempt returned EAGAIN.
        CHECK(attempts == call && submitted == call && !dev->input_buf.device_owned);
        for (unsigned i = 0; i < 96; ++i)
            CHECK(dst[i] == float(call + i / 32) && !dev->lane(i / 32).output_buf.device_owned);
    }
    CHECK(freerknpu_matmul_prepared(dev, 1, a, weight, dst) == -ETIMEDOUT);
    CHECK(freerknpu_matmul_prepared(dev, 1, a, weight, dst) == -EIO);
    CHECK(attempts == 3 && submitted == 2 && submit_ioctls == 4);
    freerknpu_weight_free(dev, weight);
    check_close("FreeRKNPU: rocket_sync_batches=1 fallbacks=1\n"
                "FreeRKNPU: rocket_context_submissions=2,2,2\n"
                "FreeRKNPU: driver=rocket matmuls=2 submissions=6\n");
    multi = sync_batch = false;
}

static void exercise_multi(bool prepared, Fault mode) {
    CHECK(!unsetenv("FREERKNPU_ROCKET_CORES"));
    CHECK(!setenv("FREERKNPU_PROFILE", "1", 1));
    multi = true;
    check_113 = false;
    fault = mode;
    submit_ioctls = created = released = submitted = started = waited = 0;
    outputs = prepared_command_finis = 0;
    CHECK(!freerknpu_open(&dev, "rocket"));
    CHECK(dev->lanes(32) == 1 && dev->lanes(33) == 2 && dev->lanes(64) == 2 && dev->lanes(65) == 3);
    const auto slots = dev->command_slots;
    unsigned rows = shared ? 113 : 2;
    std::vector<uint16_t> a(rows * 32), w(95 * 32);
    for (unsigned i = 0; i < a.size(); ++i)
        a[i] = i + 1;
    for (unsigned c = 0; c < 95; ++c)
        w[c * 32] = c + 1;
    std::vector<float> dst(rows * 95 + 1, -1);
    freerknpu_weight *weight = nullptr;
    if (prepared)
        CHECK(!freerknpu_weight_prepare(dev, 95, 32, w.data(), &weight));
    if (mode == Fault::none) {
        a.back() = 0x7c00;
        CHECK(freerknpu_matmul(dev, rows, 95, 32, a.data(), w.data(), dst.data()) == -ERANGE);
        CHECK(!submitted);
        a.back() = rows * 32;
    }
    int rc = prepared ? freerknpu_matmul_prepared(dev, rows, a.data(), weight, dst.data())
                      : freerknpu_matmul(dev, rows, 95, 32, a.data(), w.data(), dst.data());
    if (mode == Fault::none) {
        CHECK(!rc && submitted == 3 && waited == 7);
        CHECK(submit_ioctls == (shared ? 1u : 3u));
        for (unsigned i = 0; i < rows * 95; ++i)
            CHECK(dst[i] == 100 * (i / 95) + i % 95 + 1);
        CHECK(dst.back() == -1);
        if (readonly_output) {
            started = waited = 0;
            CHECK(!(prepared ? freerknpu_matmul_prepared(dev, rows, a.data(), weight, dst.data())
                             : freerknpu_matmul(dev, rows, 95, 32, a.data(), w.data(), dst.data())));
            CHECK(submitted == 6 && waited == 7);
            for (unsigned i = 0; i < rows * 95; ++i)
                CHECK(dst[i] == 100 * (i / 95) + i % 95 + 2);
            CHECK(dst.back() == -1);
            if (prepared) {
                CHECK(prepared_command_finis == 3);
                dev->command_slots = 2;
                freerknpu_weight *fallback = nullptr;
                CHECK(!freerknpu_weight_prepare(dev, 95, 32, w.data(), &fallback));
                CHECK(!fallback->commands);
                freerknpu_weight_free(dev, fallback);
                CHECK(dev->command_slots == 2);
                dev->command_slots = slots - 3;
                freerknpu_weight *other = nullptr;
                CHECK(!freerknpu_weight_prepare(dev, 95, 32, w.data(), &other));
                for (auto *current : {other, weight}) {
                    started = waited = 0;
                    CHECK(!freerknpu_matmul_prepared(dev, rows, a.data(), current, dst.data()));
                    CHECK(waited == 7 && prepared_command_finis == 6);
                }
                freerknpu_weight_free(dev, other);
            }
        }
    } else {
        CHECK(rc == (mode == Fault::submit ? -ERANGE : -ETIMEDOUT));
        CHECK(freerknpu_matmul(dev, 2, 95, 32, a.data(), w.data(), dst.data()) == -EIO);
        CHECK(submitted == (mode == Fault::submit ? 2u : 3u));
        CHECK(waited == (mode == Fault::submit ? (shared ? 0u : 1u) : 7u));
    }
    if (weight)
        freerknpu_weight_free(dev, weight);
    CHECK(dev->command_slots == slots);
    CHECK(outputs == (readonly_output ? 3u : 0u));
    if (mode == Fault::none) {
        if (readonly_output && prepared)
            check_close("FreeRKNPU: rocket_context_submissions=4,4,4\n"
                        "FreeRKNPU: driver=rocket matmuls=4 submissions=12\n");
        else if (readonly_output)
            check_close("FreeRKNPU: rocket_context_submissions=2,2,2\n"
                        "FreeRKNPU: driver=rocket matmuls=2 submissions=6\n");
        else
            check_close("FreeRKNPU: rocket_context_submissions=1,1,1\n"
                        "FreeRKNPU: driver=rocket matmuls=1 submissions=3\n");
        CHECK(released == created);
    } else if (shared && mode == Fault::submit) {
        check_close("FreeRKNPU: rocket_context_submissions=0,0,0\n"
                    "FreeRKNPU: driver=rocket matmuls=0 submissions=0\n");
        CHECK(!released);
    } else if (mode == Fault::submit) {
        check_close("FreeRKNPU: rocket_context_submissions=1,0,0\n"
                    "FreeRKNPU: driver=rocket matmuls=0 submissions=1\n");
    } else {
        check_close("FreeRKNPU: rocket_context_submissions=1,1,1\n"
                    "FreeRKNPU: driver=rocket matmuls=0 submissions=3\n");
    }
    multi = false;
}

int main() {
    CHECK(!unsetenv("FREERKNPU_ROCKET_CORES"));
    CHECK(!unsetenv("FREERKNPU_ROCKET_COMMAND_CACHE"));
    CHECK(!unsetenv("FREERKNPU_ROCKET_READONLY_OUTPUT"));
    CHECK(!unsetenv("FREERKNPU_ROCKET_CHAIN"));
    CHECK(!unsetenv("FREERKNPU_ROCKET_SHARED_VM"));
    CHECK(!unsetenv("FREERKNPU_FORCE_MATMUL"));
    CHECK(!setenv("FREERKNPU_DRIVER", "rocket", 1));
    CHECK(freerknpu_probe() == -ENODEV);
    CHECK(!freerknpu_prefers_matmul(1, 32, 32));
    CHECK(freerknpu_prefers_matmul(2, 32, 32));
    CHECK(!setenv("FREERKNPU_FORCE_MATMUL", "1", 1));
    CHECK(freerknpu_prefers_matmul(1, 32, 32));
    CHECK(!freerknpu_prefers_matmul(1, 0, 32));
    CHECK(!setenv("FREERKNPU_FORCE_MATMUL", "0", 1));
    CHECK(!freerknpu_prefers_matmul(1, 32, 32));
    available = shared = readonly_output = sync_batch = true;
    CHECK(freerknpu_prefers_matmul(1, 32, 32));
    available = shared = readonly_output = sync_batch = false;
    CHECK(!unsetenv("FREERKNPU_FORCE_MATMUL"));
    CHECK(!setenv("FREERKNPU_DRIVER", "rknpu", 1));
    CHECK(freerknpu_prefers_matmul(1, 32, 32));
    CHECK(!setenv("FREERKNPU_FORCE_MATMUL", "cpu", 1));
    CHECK(!freerknpu_prefers_matmul(1, 32, 32));
    CHECK(freerknpu_prefers_matmul(2, 32, 32));
    CHECK(!unsetenv("FREERKNPU_FORCE_MATMUL"));
    CHECK(!setenv("FREERKNPU_DRIVER", "rknpu-exclusive", 1));
    CHECK(freerknpu_prefers_matmul(1, 32, 32));
    CHECK(!unsetenv("FREERKNPU_DRIVER"));
    available = true;
    CHECK(!freerknpu_prefers_matmul(1, 32, 32));
    available = false;
    CHECK(!setenv("FREERKNPU_DRIVER", "auto", 1));
    CHECK(!freerknpu_prefers_matmul(1, 32, 32));
    CHECK(!unsetenv("FREERKNPU_DRIVER"));
    CHECK(!freerknpu_supports_matmul(0, 32, 32));
    CHECK(!freerknpu_supports_matmul(1, 0, 32));
    CHECK(!freerknpu_supports_matmul(max_m + 1, 32, 32));
    CHECK(!freerknpu_supports_matmul(1, 32, max_k + 1));
    CHECK(!freerknpu_supports_matmul(1, 32, UINT32_MAX));
    CHECK(freerknpu_supports_matmul(max_m, max_strip_n + 1, max_k));
    CHECK(strip_count(UINT32_MAX) == UINT32_MAX / max_strip_n + 1);
    const auto full = plan_rows(512, 576);
    CHECK(full.tiles == 3 && full.tile == 176 && full.rows - 2 * full.tile == 160);
    CHECK(plan_rows(224, 576).tile == 224);
    CHECK(plan_rows(512, 1536).tiles == 7);
    for (uint32_t kp = 32; kp <= max_slice_k; kp += 32) {
        for (uint32_t m = 1; m <= 512; ++m) {
            CHECK(freerknpu_supports_matmul(m, 33, kp - 1));
            const auto p = plan_rows(m, kp);
            CHECK(p.rows <= m && p.tile && p.tiles <= max_rocket_tasks);
            for (uint32_t r = 0; r < p.rows; r += p.tile) {
                const auto rows = min_u32(p.rows - r, p.tile);
                CHECK(rows * kp <= 131072 && rows <= 224);
                CHECK(rows * kp <= 65536 ? rows <= 112 : rows % 2 == 0);
                CHECK((rows * kp + 16383) / 16384 + (kp + 1023) / 1024 <= 12);
            }
        }
    }
    CHECK(freerknpu_open(&dev, "rknpu") == -EACCES && !dev);
    CHECK(freerknpu_open(&dev, "rocket") == -ENODEV && !dev);
    available = true;
    CHECK(!unsetenv("FREERKNPU_PROFILE"));
    CHECK(!freerknpu_open(&dev, "rocket"));
    for (buffer *buf : {&dev->input_buf, &dev->output_buf}) {
        CHECK(!dev->reserve(*buf, 262144));
        const auto large = buf->handle;
        CHECK(!dev->reserve(*buf, 65536));
        const auto small = buf->handle;
        CHECK(small != large && buf->size < 262144);
        CHECK(!dev->reserve(*buf, 262144) && buf->handle == large);
        CHECK(!dev->reserve(*buf, 65536) && buf->handle == small);
    }
    CHECK(!setenv("FREERKNPU_PROFILE", "1", 1));
    check_close("");
    CHECK(released == created);
    for (Fault mode : {Fault::submit, Fault::wait, Fault::none})
        exercise(mode);
    for (int version : {0, 1, 2, 3}) {
        shared = version != 0;
        chained = version >= 2;
        readonly_output = version == 3;
        for (bool prepared : {false, true})
            for (Fault mode : {Fault::none, Fault::submit, Fault::wait})
                exercise_multi(prepared, mode);
    }
    exercise_batch();
    shared = false;
    readonly_output = false;
    vendor = true;
    exercise(Fault::submit);
    if (!fast_cache_enabled)
        exercise(Fault::wait);
    exercise(Fault::none);
    // Multi-IOMMU domain allocation, submission, and reset-on-close.
    {
        created = released = submitted = domain_resets = 0;
        last_create_domain = last_submit_domain = -1;
        CHECK(!freerknpu_open(&dev, "rknpu"));
        dev->domain_used[0] = iommu_domain_budget;
        std::vector<int8_t> w_i8(96 * 512, 1);
        std::vector<float> a_f32(512, 1.0f), c_f32(96, 0.0f);
        freerknpu_weight *w_dom1 = nullptr;
        CHECK(!freerknpu_weight_prepare_i8(dev, 96, 512, w_i8.data(), nullptr, &w_dom1));
        CHECK(w_dom1->domain == 1 && last_create_domain == 1 && dev->max_domain == 1);
        CHECK(!freerknpu_matmul_prepared_i8(dev, 1, a_f32.data(), w_dom1, c_f32.data()));
        CHECK(last_submit_domain == 1 && dev->extra_input[0].handle && dev->extra_output[0].handle);
        freerknpu_weight_free(dev, w_dom1);
        freerknpu_close(dev);
        dev = nullptr;
        CHECK(domain_resets == 1 && released == created);
    }
    uint64_t cmd[113] = {};
    cmd[112] = 42;
    CHECK(emit_task(cmd, 64, 32, 2048, 0, 0, 0, 0x1000, false));
    CHECK(cmd[8] == 0x0201002000021020ULL && cmd[108] == 0x0101000010000010ULL);
    CHECK(cmd[109] == 0x0101000000370014ULL && cmd[112] == 42);
    CHECK(!emit_task(cmd, 49, 32, 4096, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 0, 32, 32, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 33, 32, 2048, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 113, 32, 32, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 4, 32, 10240, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 1, 11008, 576, 0, 0, 0, 0, false));
    CHECK(!emit_task(cmd, 10, 32, 8192, 0, 0, 0, 0, false));
}
