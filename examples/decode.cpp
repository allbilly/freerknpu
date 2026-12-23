// SmolLM2-135M projection latency diagnostic. Run with scripts/bench_decode.sh.
#include "freerknpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct projection {
    unsigned n, k, count;
    std::vector<double> samples;
};

static void check(int rc) {
    if (rc) {
        std::fprintf(stderr, "FreeRKNPU error: %d\n", rc);
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    freerknpu_device *dev = nullptr;
    check(freerknpu_open(&dev, argv[1]));
    projection shapes[] = {{576, 576, 60, {}},
                           {192, 576, 60, {}},
                           {1536, 576, 60, {}},
                           {576, 1536, 30, {}},
                           {49152, 576, 1, {}}};

    struct op {
        projection *shape;
        freerknpu_weight *weight;
    };

    std::vector<op> ops;
    std::vector<uint16_t> ones(49152 * 576, 0x3c00);
    std::vector<float> output(49152);
    auto add = [&](unsigned index) {
        auto &s = shapes[index];
        freerknpu_weight *weight = nullptr;
        check(freerknpu_weight_prepare(dev, s.n, s.k, ones.data(), &weight));
        ops.push_back({&s, weight});
    };
    for (int layer = 0; layer < 30; ++layer)
        for (auto index : {0, 1, 1, 0, 2, 2, 3})
            add(index);
    add(4);
    using clock = std::chrono::steady_clock;
    constexpr unsigned repeats = 64;
    for (unsigned run = 0; run <= repeats; ++run) {
        for (auto &op : ops) {
            auto &s = *op.shape;
            const auto start = clock::now();
            check(freerknpu_matmul_prepared(dev, 1, ones.data(), op.weight, output.data()));
            const std::chrono::duration<double, std::micro> elapsed = clock::now() - start;
            if (run)
                s.samples.push_back(elapsed.count());
            else
                for (unsigned j = 0; j < s.n; ++j)
                    if (output[j] != s.k) {
                        std::fprintf(stderr, "wrong result N=%u K=%u column=%u\n", s.n, s.k, j);
                        return 1;
                    }
        }
    }
    double total = 0;
    std::printf("%s: N K calls/token median_us p95_us mean_ms/token\n", argv[1]);
    for (auto &s : shapes) {
        auto &v = s.samples;
        std::sort(v.begin(), v.end());
        double ms = 0;
        for (double us : v)
            ms += us / (1000 * repeats);
        total += ms;
        std::printf("%u %u %u %.2f %.2f %.3f\n", s.n, s.k, s.count, v[v.size() / 2], v[v.size() * 95 / 100],
                    ms);
    }
    std::printf("Matmuls only: %.3f ms/token\n", total);
    for (auto &op : ops)
        freerknpu_weight_free(dev, op.weight);
    freerknpu_close(dev);
}
