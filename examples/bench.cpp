#include "freerknpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

struct shape {
    uint32_t m, n, k;
    const char *name;
};

struct bench_output {
    FILE *csv = nullptr;
    const char *backend = "freerknpu";
    const char *driver = "";
    int reps = 0;
    bool quiet = false;
};

enum class weight_mode { unprepared, prepared, both };

static const shape unprepared_shapes[] = {
    {512, 576, 576, "attn q/o"},  {512, 192, 576, "attn k/v"}, {512, 1536, 576, "ffn up"},
    {512, 576, 1536, "ffn down"}, {1, 576, 576, "attn q/o"},   {1, 1536, 576, "ffn up"},
    {1, 576, 1536, "ffn down"},   {16, 1536, 576, "ffn up"},   {32, 1536, 576, "ffn up"},
    {64, 1536, 576, "ffn up"},    {128, 1536, 576, "ffn up"},  {256, 1536, 576, "ffn up"},
};

static const shape prepared_shapes[] = {
    {512, 576, 576, "attn q/o"},     {512, 1536, 576, "ffn up"}, {512, 576, 1536, "ffn down"},
    {128, 4096, 1024, "vendor ref"}, {1, 576, 576, "attn q/o"},  {1, 192, 576, "attn k/v"},
    {1, 1536, 576, "ffn up"},        {1, 576, 1536, "ffn down"},
};

static int reps_for(const shape &s, int override) {
    return override ? override : (s.m <= 1 ? 200 : (s.m >= 256 ? 10 : 30));
}

static double us_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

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
    std::fprintf(stderr, "usage: %s [--driver NAME] [--weight-mode prepared|unprepared|both]\n", prog);
    std::fprintf(stderr, "       [--output PATH] [--repeats N] [--m M --n N --k K]\n");
    std::fprintf(stderr, "       %s --sweep [--m LIST] [--n LIST] [--k LIST] [options]\n", prog);
}

static int run_unprepared(freerknpu_device *dev, const shape *shapes, size_t count, const bench_output &out) {
    std::printf("[bench] mode=unprepared shapes=%zu\n", count);
    if (!out.quiet)
        std::printf("%-9s %4s %5s %5s %12s %10s\n", "op", "M", "N", "K", "us/call", "GFLOPS");
    for (size_t j = 0; j < count; ++j) {
        const auto &s = shapes[j];
        std::vector<uint16_t> a((size_t)s.m * s.k, 0x3c00);
        std::vector<uint16_t> w((size_t)s.n * s.k, 0x3800);
        std::vector<float> c((size_t)s.m * s.n, 0.0f);

        int rc = 0;
        for (int i = 0; i < 3; ++i) {
            rc = freerknpu_matmul(dev, s.m, s.n, s.k, a.data(), w.data(), c.data());
            if (rc)
                break;
        }
        if (rc) {
            std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
            return 1;
        }

        const int reps = reps_for(s, out.reps);
        if (out.csv) {
            double sum = 0;
            for (int i = 0; i < reps; ++i) {
                auto start = std::chrono::steady_clock::now();
                rc = freerknpu_matmul(dev, s.m, s.n, s.k, a.data(), w.data(), c.data());
                auto end = std::chrono::steady_clock::now();
                const double us = us_between(start, end);
                sum += us;
                const bool ok =
                    !rc && std::all_of(c.begin(), c.end(), [&](float x) { return x == s.k * 0.5f; });
                std::fprintf(out.csv, "%s,%s,unprepared,%u,%u,%u,%d,%.3f,%.2f,0,%d\n", out.backend,
                             out.driver, s.m, s.n, s.k, i, us, gflops(s, us), ok ? 0 : 1);
                if (rc) {
                    std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
                    return 1;
                }
                if (!ok) {
                    std::fprintf(stderr, "wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
                    return 1;
                }
            }
            if (!out.quiet) {
                const double us = sum / reps;
                std::printf("%-9s %4u %5u %5u %12.1f %10.2f\n", s.name, s.m, s.n, s.k, us, gflops(s, us));
            }
            continue;
        }

        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            rc = freerknpu_matmul(dev, s.m, s.n, s.k, a.data(), w.data(), c.data());
            if (rc)
                break;
        }
        const double us = us_between(start, std::chrono::steady_clock::now()) / reps;
        if (rc) {
            std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
            return 1;
        }
        if (!std::all_of(c.begin(), c.end(), [&](float x) { return x == s.k * 0.5f; })) {
            std::fprintf(stderr, "wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
            return 1;
        }
        std::printf("%-9s %4u %5u %5u %12.1f %10.2f\n", s.name, s.m, s.n, s.k, us, gflops(s, us));
    }
    return 0;
}

static int run_prepared(freerknpu_device *dev, const shape *shapes, size_t count, const bench_output &out) {
    std::printf("[bench] mode=prepared shapes=%zu\n", count);
    if (!out.quiet)
        std::printf("%-9s %4s %5s %5s %12s %12s %10s\n", "op", "M", "N", "K", "prepare_ms", "us/call",
                    "GFLOPS");
    for (size_t j = 0; j < count; ++j) {
        const auto &s = shapes[j];
        std::vector<uint16_t> a((size_t)s.m * s.k, 0x3c00);
        std::vector<uint16_t> w((size_t)s.n * s.k, 0x3800);
        std::vector<float> c((size_t)s.m * s.n, 0.0f);

        freerknpu_weight *weight = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        int rc = freerknpu_weight_prepare(dev, s.n, s.k, w.data(), &weight);
        auto t1 = std::chrono::steady_clock::now();
        const double prepare_ms = ms_between(t0, t1);
        if (rc) {
            std::fprintf(stderr, "%s prepare: %d\n", s.name, rc);
            if (out.csv)
                std::fprintf(out.csv, "%s,%s,prepared,%u,%u,%u,-1,0,0,%.3f,%d\n", out.backend, out.driver,
                             s.m, s.n, s.k, prepare_ms, rc);
            return 1;
        }

        for (int i = 0; i < 2; ++i) {
            rc = freerknpu_matmul_prepared(dev, s.m, a.data(), weight, c.data());
            if (rc)
                break;
        }
        if (rc) {
            freerknpu_weight_free(dev, weight);
            std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
            return 1;
        }

        const int reps = reps_for(s, out.reps);
        if (out.csv) {
            double sum = 0;
            for (int i = 0; i < reps; ++i) {
                auto start = std::chrono::steady_clock::now();
                rc = freerknpu_matmul_prepared(dev, s.m, a.data(), weight, c.data());
                auto end = std::chrono::steady_clock::now();
                const double us = us_between(start, end);
                sum += us;
                const bool ok =
                    !rc && std::all_of(c.begin(), c.end(), [&](float x) { return x == s.k * 0.5f; });
                std::fprintf(out.csv, "%s,%s,prepared,%u,%u,%u,%d,%.3f,%.2f,%.3f,%d\n", out.backend,
                             out.driver, s.m, s.n, s.k, i, us, gflops(s, us), prepare_ms, ok ? 0 : 1);
                if (rc) {
                    freerknpu_weight_free(dev, weight);
                    std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
                    return 1;
                }
                if (!ok) {
                    freerknpu_weight_free(dev, weight);
                    std::fprintf(stderr, "wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
                    return 1;
                }
            }
            freerknpu_weight_free(dev, weight);
            if (!out.quiet) {
                const double us = sum / reps;
                std::printf("%-9s %4u %5u %5u %12.3f %12.1f %10.2f\n", s.name, s.m, s.n, s.k, prepare_ms, us,
                            gflops(s, us));
            }
            continue;
        }

        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps && rc == 0; ++i) {
            rc = freerknpu_matmul_prepared(dev, s.m, a.data(), weight, c.data());
        }
        auto t3 = std::chrono::steady_clock::now();
        const double us = us_between(t2, t3) / reps;
        freerknpu_weight_free(dev, weight);
        if (rc) {
            std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
            return 1;
        }
        if (!std::all_of(c.begin(), c.end(), [&](float x) { return x == s.k * 0.5f; })) {
            std::fprintf(stderr, "wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
            return 1;
        }
        std::printf("%-9s %4u %5u %5u %12.3f %12.1f %10.2f\n", s.name, s.m, s.n, s.k, prepare_ms, us,
                    gflops(s, us));
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *driver = nullptr;
    const char *output_path = nullptr;
    weight_mode mode = weight_mode::unprepared;
    bool mode_set = false, sweep = false, shapes_set = false;
    int repeats = 0;
    std::vector<uint32_t> m_vals = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
    std::vector<uint32_t> n_vals = {32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::vector<uint32_t> k_vals = {32, 64, 128, 256, 512, 1024, 2048, 4096};

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!std::strcmp(arg, "--driver")) {
            if (++i >= argc) {
                usage(argv[0]);
                return 2;
            }
            driver = argv[i];
        } else if (!std::strcmp(arg, "--weight-mode")) {
            if (++i >= argc) {
                usage(argv[0]);
                return 2;
            }
            if (!std::strcmp(argv[i], "unprepared"))
                mode = weight_mode::unprepared;
            else if (!std::strcmp(argv[i], "prepared"))
                mode = weight_mode::prepared;
            else if (!std::strcmp(argv[i], "both"))
                mode = weight_mode::both;
            else {
                usage(argv[0]);
                return 2;
            }
            mode_set = true;
        } else if (!std::strcmp(arg, "--sweep")) {
            sweep = true;
        } else if (!std::strcmp(arg, "--output")) {
            if (++i >= argc) {
                usage(argv[0]);
                return 2;
            }
            output_path = argv[i];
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
            repeats = (int)v;
        } else if (!std::strcmp(arg, "--m")) {
            if (++i >= argc || !parse_list(argv[i], m_vals)) {
                usage(argv[0]);
                return 2;
            }
            shapes_set = true;
        } else if (!std::strcmp(arg, "--n")) {
            if (++i >= argc || !parse_list(argv[i], n_vals)) {
                usage(argv[0]);
                return 2;
            }
            shapes_set = true;
        } else if (!std::strcmp(arg, "--k")) {
            if (++i >= argc || !parse_list(argv[i], k_vals)) {
                usage(argv[0]);
                return 2;
            }
            shapes_set = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (!sweep && shapes_set && (m_vals.size() != 1 || n_vals.size() != 1 || k_vals.size() != 1)) {
        usage(argv[0]);
        return 2;
    }

    if (sweep) {
        if (!mode_set)
            mode = weight_mode::both;
        if (!output_path)
            output_path = "freerknpu-sweep.csv";
    }
    const bool do_unprepared = mode != weight_mode::prepared;
    const bool do_prepared = mode != weight_mode::unprepared;

    std::vector<shape> sweep_shapes;
    if (sweep || shapes_set) {
        for (uint32_t m : m_vals)
            for (uint32_t n : n_vals)
                for (uint32_t k : k_vals) {
                    shape s{m, n, k, sweep ? "sweep" : "single op"};
                    if (!valid_shape(s)) {
                        std::fprintf(stderr, "invalid shape M=%u N=%u K=%u\n", m, n, k);
                        return 2;
                    }
                    sweep_shapes.push_back(s);
                }
        if (sweep)
            std::fprintf(stderr, "sweep: %zu shapes, %d repeats\n", sweep_shapes.size(),
                         repeats ? repeats : 3);
    }

    FILE *csv = nullptr;
    if (output_path) {
        csv = std::fopen(output_path, "w");
        if (!csv) {
            std::perror(output_path);
            return 1;
        }
        std::fprintf(csv, "# freerknpu-sweep 1 backend=freerknpu driver=%s\n", driver ? driver : "auto");
        std::fprintf(csv, "backend,driver,mode,m,n,k,run,latency_us,gflops,prepare_ms,error\n");
    }

    freerknpu_device *dev = nullptr;
    int rc = freerknpu_open(&dev, driver);
    if (rc) {
        std::fprintf(stderr, "open failed: %d\n", rc);
        if (csv)
            std::fclose(csv);
        return rc == -ENODEV ? 77 : 1;
    }

    bench_output out;
    out.csv = csv;
    out.driver = driver ? driver : "auto";
    out.reps = sweep ? (repeats ? repeats : 3) : repeats;
    out.quiet = sweep;
    const bool both = do_unprepared && do_prepared;

    if (do_unprepared) {
        if (both && !sweep)
            std::printf("== unprepared ==\n");
        const shape *shapes = sweep_shapes.empty() ? unprepared_shapes : sweep_shapes.data();
        const size_t count = sweep_shapes.empty() ? std::size(unprepared_shapes) : sweep_shapes.size();
        rc = run_unprepared(dev, shapes, count, out);
        if (rc) {
            freerknpu_close(dev);
            if (csv)
                std::fclose(csv);
            return 1;
        }
    }
    if (do_prepared) {
        if (both && !sweep)
            std::printf("\n== prepared ==\n");
        const shape *shapes = sweep_shapes.empty() ? prepared_shapes : sweep_shapes.data();
        const size_t count = sweep_shapes.empty() ? std::size(prepared_shapes) : sweep_shapes.size();
        rc = run_prepared(dev, shapes, count, out);
        if (rc) {
            freerknpu_close(dev);
            if (csv)
                std::fclose(csv);
            return 1;
        }
    }

    freerknpu_close(dev);
    if (csv) {
        const bool write_failed = std::ferror(csv) != 0;
        if (std::fclose(csv) != 0 || write_failed) {
            std::perror(output_path);
            return 1;
        }
    }
    return 0;
}
