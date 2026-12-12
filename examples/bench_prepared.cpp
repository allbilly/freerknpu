#include "freerknpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

struct shape {
    uint32_t m, n, k;
    const char * name;
};

int main(int argc, char ** argv) {
    const char * driver = argc > 1 ? argv[1] : nullptr;
    const bool sweep = argc > 2 && !std::strcmp(argv[2], "sweep");
    freerknpu_device * dev = nullptr;
    int rc = freerknpu_open(&dev, driver);
    if (rc) {
        std::fprintf(stderr, "open failed: %d\n", rc);
        return rc == -ENODEV ? 77 : 1;
    }

    // Default is the SmolLM2 comparison set. "sweep" adds the M ramp.
    const shape parity[] = {
        { 512,  576,  576, "attn q/o" },
        { 512, 1536,  576, "ffn up" },
        { 512,  576, 1536, "ffn down" },
        { 128, 4096, 1024, "vendor ref" },
        {   1,  576,  576, "attn q/o" },
        {   1,  192,  576, "attn k/v" },
        {   1, 1536,  576, "ffn up" },
        {   1,  576, 1536, "ffn down" },
    };
    const shape ramp[] = {
        {  16, 1536,  576, "ffn up" },
        {  32, 1536,  576, "ffn up" },
        {  64, 1536,  576, "ffn up" },
        { 128, 1536,  576, "ffn up" },
        { 256, 1536,  576, "ffn up" },
    };
    std::vector<shape> shapes(parity, parity + 8);
    if (sweep) {
        shapes.insert(shapes.end(), ramp, ramp + 5);
    }

    std::printf("%-9s %4s %5s %5s %12s %12s %10s\n", "op", "M", "N", "K", "prepare_ms", "us/call", "GFLOPS");
    for (const auto & s : shapes) {
        std::vector<uint16_t> a((size_t) s.m * s.k, 0x3c00);
        std::vector<uint16_t> w((size_t) s.n * s.k, 0x3800);
        std::vector<float> c((size_t) s.m * s.n, 0.0f);

        freerknpu_weight * weight = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        rc = freerknpu_weight_prepare(dev, s.n, s.k, w.data(), &weight);
        auto t1 = std::chrono::steady_clock::now();
        if (rc) {
            std::fprintf(stderr, "%s prepare: %d\n", s.name, rc);
            freerknpu_close(dev);
            return 1;
        }

        for (int i = 0; i < 2; ++i) {
            rc = freerknpu_matmul_prepared(dev, s.m, a.data(), weight, c.data());
            if (rc) break;
        }
        const int reps = s.m <= 1 ? 200 : (s.m >= 256 ? 10 : 30);
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps && rc == 0; ++i) {
            rc = freerknpu_matmul_prepared(dev, s.m, a.data(), weight, c.data());
        }
        auto t3 = std::chrono::steady_clock::now();
        const double prepare_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double us = std::chrono::duration<double, std::micro>(t3 - t2).count() / reps;
        freerknpu_weight_free(dev, weight);
        if (rc) {
            std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
            freerknpu_close(dev);
            return 1;
        }
        if (!std::all_of(c.begin(), c.end(), [&](float x) { return x == s.k * 0.5f; })) {
            std::fprintf(stderr, "wrong output M=%u N=%u K=%u\n", s.m, s.n, s.k);
            freerknpu_close(dev);
            return 1;
        }
        std::printf("%-9s %4u %5u %5u %12.3f %12.1f %10.2f\n", s.name, s.m, s.n, s.k, prepare_ms, us,
                    2.0 * s.m * s.n * s.k / us / 1e3);
    }

    freerknpu_close(dev);
    return 0;
}
