#include "freerknpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <vector>

struct shape {
    uint32_t m, n, k;
    const char *name;
};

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

static int reps_for(const shape &s) {
    return s.m <= 1 ? 200 : (s.m >= 256 ? 10 : 30);
}

static double us_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static void usage(const char *prog) {
    std::fprintf(stderr, "usage: %s [driver] [--unprepared|--prepared|--all]\n", prog);
}

static int run_unprepared(freerknpu_device *dev, const shape *shapes, size_t count) {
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

        const int reps = reps_for(s);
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
        std::printf("%-9s %4u %5u %5u %12.1f %10.2f\n", s.name, s.m, s.n, s.k, us,
                    2.0 * s.m * s.n * s.k / us / 1e3);
    }
    return 0;
}

static int run_prepared(freerknpu_device *dev, const shape *shapes, size_t count) {
    std::printf("%-9s %4s %5s %5s %12s %12s %10s\n", "op", "M", "N", "K", "prepare_ms", "us/call", "GFLOPS");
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

        const int reps = reps_for(s);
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
                    2.0 * s.m * s.n * s.k / us / 1e3);
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *driver = nullptr;
    bool do_unprepared = true, do_prepared = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!std::strcmp(arg, "--unprepared")) {
            do_unprepared = true;
            do_prepared = false;
        } else if (!std::strcmp(arg, "--prepared")) {
            do_unprepared = false;
            do_prepared = true;
        } else if (!std::strcmp(arg, "--all")) {
            do_unprepared = do_prepared = true;
        } else if (arg[0] == '-' || driver) {
            usage(argv[0]);
            return 2;
        } else {
            driver = arg;
        }
    }

    freerknpu_device *dev = nullptr;
    int rc = freerknpu_open(&dev, driver);
    if (rc) {
        std::fprintf(stderr, "open failed: %d\n", rc);
        return rc == -ENODEV ? 77 : 1;
    }

    const bool both = do_unprepared && do_prepared;
    if (do_unprepared) {
        if (both)
            std::printf("== unprepared ==\n");
        rc = run_unprepared(dev, unprepared_shapes, std::size(unprepared_shapes));
        if (rc) {
            freerknpu_close(dev);
            return 1;
        }
    }
    if (do_prepared) {
        if (both)
            std::printf("\n== prepared ==\n");
        rc = run_prepared(dev, prepared_shapes, std::size(prepared_shapes));
        if (rc) {
            freerknpu_close(dev);
            return 1;
        }
    }

    freerknpu_close(dev);
    return 0;
}
