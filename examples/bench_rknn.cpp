// RKNN matmul setup follows marty1885/rk3588-matmul-bench (ISC).
// Copyright 2024 Martin Chang. See LICENSES/rk3588-matmul-bench-ISC.txt.

#include <rknn_matmul_api.h>

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct shape {
    uint32_t m, n, k;
};

static double gflops(const shape &s, double us) {
    return us > 0 ? 2.0 * s.m * s.n * s.k / us / 1e3 : 0.0;
}

static bool parse_list(const char *text, std::vector<uint32_t> &out) {
    out.clear();
    if (!text || !*text)
        return false;
    while (true) {
        if (*text < '0' || *text > '9')
            return false;
        char *end = nullptr;
        errno = 0;
        unsigned long v = std::strtoul(text, &end, 10);
        if (errno || end == text || v == 0 || v > UINT32_MAX)
            return false;
        out.push_back((uint32_t)v);
        text = end;
        if (*text == ',') {
            ++text;
            continue;
        }
        return *text == '\0';
    }
}

static bool valid_shape(const shape &s) {
    return s.m >= 1 && s.m <= 512 && s.n >= 32 && s.n <= 4096 && s.n % 32 == 0 && s.k >= 32 && s.k <= 4096 &&
           s.k % 32 == 0;
}

static void usage(const char *prog) {
    std::fprintf(stderr, "usage: %s [--output PATH] [--repeats N] [--m LIST] [--n LIST] [--k LIST]\n", prog);
}

struct rknn_bench {
    rknn_matmul_ctx ctx{};
    rknn_matmul_info info{};
    rknn_matmul_io_attr attr{};
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    bool created = false;
    uint32_t m = 0, n = 0, k = 0;
    double prepare_ms = 0;

    int init(uint32_t m_, uint32_t n_, uint32_t k_) {
        m = m_;
        n = n_;
        k = k_;
        std::memset(&info, 0, sizeof(info));
        info.M = m;
        info.K = k;
        info.N = n;
        info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
        info.B_layout = 0;
        info.AC_layout = 0;
        auto t0 = std::chrono::steady_clock::now();
        int rc = rknn_matmul_create(&ctx, &info, &attr);
        if (rc)
            return rc;
        created = true;
        a = rknn_create_mem(ctx, attr.A.size);
        b = rknn_create_mem(ctx, attr.B.size);
        c = rknn_create_mem(ctx, attr.C.size);
        if (!a || !b || !c)
            return -ENOMEM;
        std::vector<uint16_t> av((size_t)m * k, 0x3c00);
        std::vector<uint16_t> bv((size_t)k * n, 0x3800);
        if (av.size() * 2 > a->size || bv.size() * 2 > b->size)
            return -EINVAL;
        std::memcpy(a->virt_addr, av.data(), av.size() * 2);
        std::memcpy(b->virt_addr, bv.data(), bv.size() * 2);
        std::memset(c->virt_addr, 0, c->size);
        rc = rknn_matmul_set_io_mem(ctx, a, &attr.A);
        if (rc)
            return rc;
        rc = rknn_matmul_set_io_mem(ctx, b, &attr.B);
        if (rc)
            return rc;
        rc = rknn_matmul_set_io_mem(ctx, c, &attr.C);
        if (rc)
            return rc;
        prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int run() {
        return rknn_matmul_run(ctx);
    }

    bool check() const {
        const auto *out = static_cast<const float *>(c->virt_addr);
        const float want = k * 0.5f;
        for (size_t i = 0; i < (size_t)m * n; ++i)
            if (out[i] != want)
                return false;
        return true;
    }

    ~rknn_bench() {
        if (a)
            rknn_destroy_mem(ctx, a);
        if (b)
            rknn_destroy_mem(ctx, b);
        if (c)
            rknn_destroy_mem(ctx, c);
        if (created)
            rknn_matmul_destroy(ctx);
    }
};

int main(int argc, char **argv) {
    const char *csv_path = "freerknpu-sweep-rknn.csv";
    int reps = 3;
    std::vector<uint32_t> m_vals = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    std::vector<uint32_t> n_vals = {32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::vector<uint32_t> k_vals = {32, 64, 128, 256, 512, 1024, 2048, 4096};

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!std::strcmp(arg, "--output")) {
            if (++i >= argc) {
                usage(argv[0]);
                return 2;
            }
            csv_path = argv[i];
        } else if (!std::strcmp(arg, "--repeats")) {
            if (++i >= argc) {
                usage(argv[0]);
                return 2;
            }
            char *end = nullptr;
            errno = 0;
            long v = std::strtol(argv[i], &end, 10);
            if (errno || end == argv[i] || *end || v <= 0 || v > INT_MAX) {
                usage(argv[0]);
                return 2;
            }
            reps = (int)v;
        } else if (!std::strcmp(arg, "--m")) {
            if (++i >= argc || !parse_list(argv[i], m_vals)) {
                usage(argv[0]);
                return 2;
            }
        } else if (!std::strcmp(arg, "--n")) {
            if (++i >= argc || !parse_list(argv[i], n_vals)) {
                usage(argv[0]);
                return 2;
            }
        } else if (!std::strcmp(arg, "--k")) {
            if (++i >= argc || !parse_list(argv[i], k_vals)) {
                usage(argv[0]);
                return 2;
            }
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    FILE *csv = std::fopen(csv_path, "w");
    if (!csv) {
        std::perror(csv_path);
        return 1;
    }
    std::fprintf(csv, "# freerknpu-sweep 1 backend=rknn driver=rknnrt\n");
    std::fprintf(csv, "backend,driver,mode,m,n,k,run,latency_us,gflops,prepare_ms,error\n");

    for (uint32_t m : m_vals)
        for (uint32_t n : n_vals)
            for (uint32_t k : k_vals) {
                shape s{m, n, k};
                if (!valid_shape(s)) {
                    std::fprintf(stderr, "invalid shape M=%u N=%u K=%u\n", m, n, k);
                    std::fclose(csv);
                    return 2;
                }
                rknn_bench bench;
                int rc = bench.init(s.m, s.n, s.k);
                if (rc) {
                    std::fprintf(stderr, "rknn init M=%u N=%u K=%u: %d\n", s.m, s.n, s.k, rc);
                    std::fprintf(csv, "rknn,rknnrt,prepared,%u,%u,%u,-1,0,0,%.3f,%d\n", s.m, s.n, s.k,
                                 bench.prepare_ms, rc);
                    std::fclose(csv);
                    return 1;
                }
                for (int i = 0; i < 2; ++i) {
                    rc = bench.run();
                    if (rc)
                        break;
                }
                if (rc) {
                    std::fprintf(stderr, "rknn warmup M=%u N=%u K=%u: %d\n", s.m, s.n, s.k, rc);
                    std::fclose(csv);
                    return 1;
                }
                for (int i = 0; i < reps; ++i) {
                    auto start = std::chrono::steady_clock::now();
                    rc = bench.run();
                    auto end = std::chrono::steady_clock::now();
                    const double us = std::chrono::duration<double, std::micro>(end - start).count();
                    const bool ok = !rc && bench.check();
                    std::fprintf(csv, "rknn,rknnrt,prepared,%u,%u,%u,%d,%.3f,%.2f,%.3f,%d\n", s.m, s.n, s.k,
                                 i, us, gflops(s, us), bench.prepare_ms, ok ? 0 : 1);
                    if (rc) {
                        std::fprintf(stderr, "rknn run M=%u N=%u K=%u: %d\n", s.m, s.n, s.k, rc);
                        std::fclose(csv);
                        return 1;
                    }
                    if (!ok) {
                        std::fprintf(stderr, "rknn wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
                        std::fclose(csv);
                        return 1;
                    }
                }
            }
    {
        const bool write_failed = std::ferror(csv) != 0;
        if (std::fclose(csv) != 0 || write_failed) {
            std::perror(csv_path);
            return 1;
        }
    }
    return 0;
}
