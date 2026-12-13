#include "freerknpu.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <vector>

struct shape {
    uint32_t m, n, k;
    const char *name;
};

int main(int argc, char **argv) {
    const char *driver = argc > 1 ? argv[1] : nullptr;
    freerknpu_device *dev = nullptr;
    int rc = freerknpu_open(&dev, driver);
    if (rc) {
        std::fprintf(stderr, "open failed: %d\n", rc);
        return rc == -ENODEV ? 77 : 1;
    }

    const shape shapes[] = {
        {512, 576, 576, "attn q/o"},  {512, 192, 576, "attn k/v"}, {512, 1536, 576, "ffn up"},
        {512, 576, 1536, "ffn down"}, {1, 576, 576, "attn q/o"},   {1, 1536, 576, "ffn up"},
        {1, 576, 1536, "ffn down"},   {16, 1536, 576, "ffn up"},   {32, 1536, 576, "ffn up"},
        {64, 1536, 576, "ffn up"},    {128, 1536, 576, "ffn up"},  {256, 1536, 576, "ffn up"},
    };

    std::printf("%-9s %4s %5s %5s %12s %10s\n", "op", "M", "N", "K", "us/call", "GFLOPS");
    for (const auto &s : shapes) {
        std::vector<uint16_t> a((size_t)s.m * s.k, 0x3c00);
        std::vector<uint16_t> w((size_t)s.n * s.k, 0x3800);
        std::vector<float> c((size_t)s.m * s.n, 0.0f);

        for (int i = 0; i < 3; ++i) {
            rc = freerknpu_matmul(dev, s.m, s.n, s.k, a.data(), w.data(), c.data());
            if (rc) {
                std::fprintf(stderr, "%s M=%u N=%u K=%u: %d\n", s.name, s.m, s.n, s.k, rc);
                freerknpu_close(dev);
                return 1;
            }
        }

        const int reps = s.m <= 1 ? 200 : (s.m >= 256 ? 10 : 30);
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            rc = freerknpu_matmul(dev, s.m, s.n, s.k, a.data(), w.data(), c.data());
            if (rc) {
                break;
            }
        }
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
            reps;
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
        std::printf("%-9s %4u %5u %5u %12.1f %10.2f\n", s.name, s.m, s.n, s.k, us,
                    2.0 * s.m * s.n * s.k / us / 1e3);
    }

    freerknpu_close(dev);
    return 0;
}
