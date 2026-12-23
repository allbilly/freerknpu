#include "freerknpu.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <sys/resource.h>
#include <thread>
#include <vector>

struct Shape {
    uint32_t m, n, k;
};

static bool rejects_invalid(freerknpu_device *dev) {
#ifdef FREERKNPU_EXTENDED
    constexpr uint32_t bad_m = 4097, bad_k = 16385;
#else
    constexpr uint32_t bad_m = 513, bad_k = 4097;
#endif
    uint16_t a[32]{}, w[32 * 32]{};
    float out[32]{};
    const Shape invalid[] = {
        {0, 32, 32}, {bad_m, 32, 32}, {1, 0, 32}, {1, 32, 0}, {1, 32, bad_k},
    };
    for (auto [m, n, k] : invalid) {
        int rc = freerknpu_matmul(dev, m, n, k, a, w, out);
        if (rc != -EINVAL) {
            std::fprintf(stderr, "invalid M=%u N=%u K=%u returned %d\n", m, n, k, rc);
            return false;
        }
    }
    if (freerknpu_matmul(nullptr, 1, 32, 32, a, w, out) != -EINVAL ||
        freerknpu_matmul(dev, 1, 32, 32, nullptr, w, out) != -EINVAL ||
        freerknpu_matmul(dev, 1, 32, 32, a, nullptr, out) != -EINVAL ||
        freerknpu_matmul(dev, 1, 32, 32, a, w, nullptr) != -EINVAL) {
        std::fprintf(stderr, "expected -EINVAL for null matmul arguments\n");
        return false;
    }
    a[0] = 0x7c00;
    if (freerknpu_matmul(dev, 1, 32, 32, a, w, out) != -ERANGE)
        return false;
    a[0] = 0;
    w[0] = 0x7e00;
    if (freerknpu_matmul(dev, 1, 32, 32, a, w, out) != -ERANGE)
        return false;

    freerknpu_weight *weight = nullptr;
    if (freerknpu_weight_prepare(dev, 0, 32, w, &weight) != -EINVAL || weight ||
        freerknpu_weight_prepare(dev, 32, bad_k, w, &weight) != -EINVAL || weight)
        return false;
    if (freerknpu_weight_prepare(dev, 32, 32, w, &weight) != -ERANGE || weight)
        return false;
    w[0] = 0;
    for (int i = 0; i < 32; ++i) {
        w[31 * 32 + i] = 0xfc00;
        if (freerknpu_matmul(dev, 1, 32, 32, a, w, out) != -ERANGE)
            return false;
        w[31 * 32 + i] = 0;
        a[i] = 0xfe00;
        if (freerknpu_matmul(dev, 1, 32, 32, a, w, out) != -ERANGE)
            return false;
        a[i] = 0;
    }
    if (freerknpu_matmul(dev, 1, 32, 32, a, w, out))
        return false;
    if (freerknpu_matmul_prepared(dev, 32, a, nullptr, out) != -EINVAL)
        return false;
#ifdef FREERKNPU_EXTENDED
    std::vector<uint16_t> tail(8193, 0x3c00);
    tail.back() = 0x7c00;
    if (freerknpu_weight_prepare(dev, 1, 8193, tail.data(), &weight) != -ERANGE || weight)
        return false;
    std::vector<uint16_t> ones(8193, 0x3c00);
    if (freerknpu_matmul(dev, 1, 1, 8193, tail.data(), ones.data(), out) != -ERANGE)
        return false;
    if (freerknpu_matmul(dev, 1, 1, 8193, ones.data(), ones.data(), out) || out[0] != 8193.0f)
        return false;
#endif
    freerknpu_weight_free(dev, nullptr);
    return true;
}

static bool accuracy(freerknpu_device *dev, Shape shape, std::mt19937 &rng) {
    const uint32_t m = shape.m, n = shape.n, k = shape.k;
    if (!freerknpu_supports_matmul(m, n, k))
        return false;
    std::vector<uint16_t> a(m * k), w(n * k);
    std::vector<float> cpu_a(a.size()), cpu_w(w.size()), out(m * n, NAN);
    auto fill = [&](auto &bits, auto &values) {
        constexpr struct {
            uint16_t bits;
            float value;
        } samples[] = {
            {0, 0}, {0x3000, 0.125f}, {0x3400, 0.25f}, {0x3800, 0.5f}, {0x3a00, 0.75f}, {0x3c00, 1},
        };
        for (size_t i = 0; i < bits.size(); ++i) {
            auto sample = samples[rng() % std::size(samples)];
            bool negative = rng() & 1;
            bits[i] = sample.bits | (negative ? 0x8000 : 0);
            values[i] = negative ? -sample.value : sample.value;
        }
    };
    fill(a, cpu_a);
    fill(w, cpu_w);
    auto check = [&](const char *tag) {
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                float expected = 0;
                for (uint32_t p = 0; p < k; ++p)
                    expected += cpu_a[i * k + p] * cpu_w[j * k + p];
                float got = out[i * n + j];
                // All products are multiples of 1/64 and every partial sum fits FP32 exactly.
                if (got != expected) {
                    std::fprintf(stderr, "M=%u N=%u K=%u [%u,%u] %s got %g expected %g\n", m, n, k, i, j, tag,
                                 got, expected);
                    return false;
                }
            }
        }
        return true;
    };
    int rc = freerknpu_matmul(dev, m, n, k, a.data(), w.data(), out.data());
    if (rc) {
        std::fprintf(stderr, "M=%u N=%u K=%u returned %d\n", m, n, k, rc);
        return false;
    }
    if (!check("matmul")) {
        return false;
    }

    freerknpu_weight *weight = nullptr;
    rc = freerknpu_weight_prepare(dev, n, k, w.data(), &weight);
    if (rc) {
        std::fprintf(stderr, "M=%u N=%u K=%u prepare returned %d\n", m, n, k, rc);
        return false;
    }
    std::fill(out.begin(), out.end(), NAN);
    rc = freerknpu_matmul_prepared(dev, m, a.data(), weight, out.data());
    if (!rc && m == 65 && (n == 192 || n == 576) && k == 576) {
        // Switch between three prefill lanes and one or two decode lanes.
        std::vector<float> row(n, NAN);
        rc = freerknpu_matmul_prepared(dev, 1, a.data(), weight, row.data());
        if (!rc && !std::equal(row.begin(), row.end(), out.begin())) {
            std::fprintf(stderr, "decode after prefill disagrees with first row\n");
            freerknpu_weight_free(dev, weight);
            return false;
        }
        if (!rc) {
            std::fill(out.begin(), out.end(), NAN);
            rc = freerknpu_matmul_prepared(dev, m, a.data(), weight, out.data());
        }
    }
    if (!rc && m == 1) {
        if (!check("prepared")) {
            freerknpu_weight_free(dev, weight);
            return false;
        }
        fill(a, cpu_a);
        std::fill(out.begin(), out.end(), NAN);
        rc = freerknpu_matmul_prepared(dev, m, a.data(), weight, out.data());
    }
    freerknpu_weight_free(dev, weight);
    if (rc) {
        std::fprintf(stderr, "M=%u N=%u K=%u prepared returned %d\n", m, n, k, rc);
        return false;
    }
    return check("prepared");
}

static float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            int shift = 0;
            while (!(mant & 0x400)) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x3ff;
            bits = sign | uint32_t(112 - shift) << 23 | (mant << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint16_t random_half(std::mt19937 &rng) {
    const uint16_t sign = (rng() & 1) ? 0x8000 : 0;
    const uint16_t exp = uint16_t(5 + rng() % 11);
    const uint16_t mant = uint16_t(rng() & 0x3ff);
    return sign | (exp << 10) | mant;
}

static bool realistic_accuracy(freerknpu_device *dev, Shape shape, std::mt19937 &rng) {
    const uint32_t m = shape.m, n = shape.n, k = shape.k;
    std::vector<uint16_t> a(m * k), w(n * k);
    std::vector<float> cpu_a(a.size()), cpu_w(w.size()), out(m * n, NAN);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = random_half(rng);
        cpu_a[i] = half_to_float(a[i]);
    }
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = random_half(rng);
        cpu_w[i] = half_to_float(w[i]);
    }
    auto check = [&](const char *tag) {
        double ref_sq = 0, err_sq = 0, max_abs = 0;
        uint32_t nonfinite = 0;
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                double expected = 0;
                for (uint32_t p = 0; p < k; ++p)
                    expected += double(cpu_a[i * k + p]) * double(cpu_w[j * k + p]);
                const float got = out[i * n + j];
                if (!std::isfinite(got)) {
                    ++nonfinite;
                    continue;
                }
                const double err = double(got) - expected;
                ref_sq += expected * expected;
                err_sq += err * err;
                max_abs = std::max(max_abs, std::fabs(err));
            }
        }
        const double rel_l2 = ref_sq > 0 ? std::sqrt(err_sq / ref_sq) : 0;
        std::printf("realistic %s M=%u N=%u K=%u rel_l2=%.3e max_abs=%.3e nonfinite=%u\n", tag, m, n, k,
                    rel_l2, max_abs, nonfinite);
        // Vendor driver measures rel_l2 ~8e-8 and max_abs ~6e-6; keep room for
        // different FP32 accumulation orders.
        if (nonfinite || rel_l2 > 1e-5 || max_abs > 1e-4) {
            std::fprintf(
                stderr,
                "realistic %s accuracy failed: M=%u N=%u K=%u rel_l2=%.3e max_abs=%.3e nonfinite=%u\n", tag,
                m, n, k, rel_l2, max_abs, nonfinite);
            return false;
        }
        return true;
    };

    int rc = freerknpu_matmul(dev, m, n, k, a.data(), w.data(), out.data());
    if (rc) {
        std::fprintf(stderr, "realistic M=%u N=%u K=%u returned %d\n", m, n, k, rc);
        return false;
    }
    if (!check("matmul"))
        return false;

    freerknpu_weight *weight = nullptr;
    rc = freerknpu_weight_prepare(dev, n, k, w.data(), &weight);
    if (rc) {
        std::fprintf(stderr, "realistic prepare M=%u N=%u K=%u returned %d\n", m, n, k, rc);
        return false;
    }
    std::fill(out.begin(), out.end(), NAN);
    rc = freerknpu_matmul_prepared(dev, m, a.data(), weight, out.data());
    const bool ok = !rc && check("prepared");
    freerknpu_weight_free(dev, weight);
    if (rc) {
        std::fprintf(stderr, "realistic prepared M=%u N=%u K=%u returned %d\n", m, n, k, rc);
        return false;
    }
    return ok;
}

static bool precision(freerknpu_device *dev) {
    uint16_t a[64]{}, w[32 * 64]{};
    float out[32]{};
    a[0] = a[32] = 0x3c00; // 1
    w[0] = 0x3c00;
    w[32] = 0x0c00; // 2^-12
    w[64] = 0x7bff;
    w[128] = 0xfbff;
    w[192] = 0x0400;
    int rc = freerknpu_matmul(dev, 1, 32, 64, a, w, out);
    if (rc) {
        std::fprintf(stderr, "precision probe returned %d\n", rc);
        return false;
    }
    std::printf("1 + 2^-12 across K lanes 0 and 32: got %.9g, FP32 1.00024414, "
                "FP16 round-to-nearest 1; this probe cannot identify internal precision\n",
                out[0]);
    if (out[0] != 1 + 0x1p-12f || out[1] != 65504 || out[2] != -65504 || out[3] != 0x1p-14f) {
        std::fprintf(stderr, "probe outputs: %.9g %.9g %.9g %.9g\n", out[0], out[1], out[2], out[3]);
        return false;
    }
    // Both factors are normal halves. Vary the product through the FP32 rounding boundary.
    a[32] = 0x0c00;
    for (int p = 12; p <= 26; ++p) {
        w[p * 64] = 0x3c00;
        w[p * 64 + 32] = uint16_t((27 - p) << 10);
    }
    if (freerknpu_matmul(dev, 1, 32, 64, a, w, out))
        return false;
    for (int p = 12; p <= 26; ++p) {
        float expected = 1.0f + std::ldexp(1.0f, -p);
        std::printf("1 + 2^-%d: got %a, FP32 %a\n", p, out[p], expected);
        if (out[p] != expected)
            return false;
    }
    return true;
}

static bool lifecycle(const char *driver) {
    for (int iteration = 0; iteration < 4; ++iteration) {
        freerknpu_device *dev = nullptr;
        if (freerknpu_open(&dev, driver))
            return false;
        std::vector<uint16_t> a(32, 0x3c00), w(32 * 32, 0x3800);
        std::vector<float> out(32, NAN);
        freerknpu_weight *weight = nullptr;
        bool ok = freerknpu_matmul(dev, 1, 32, 32, a.data(), w.data(), out.data()) == 0 &&
                  std::all_of(out.begin(), out.end(), [](float x) { return x == 16.0f; });
        if (ok) {
            ok = freerknpu_weight_prepare(dev, 32, 32, w.data(), &weight) == 0 && weight;
            std::fill(out.begin(), out.end(), NAN);
        }
        if (ok)
            ok = freerknpu_matmul_prepared(dev, 1, a.data(), weight, out.data()) == 0 &&
                 std::all_of(out.begin(), out.end(), [](float x) { return x == 16.0f; });
        freerknpu_weight_free(dev, weight);
        freerknpu_close(dev);
        if (!ok) {
            std::fprintf(stderr, "lifecycle iteration %d failed\n", iteration);
            return false;
        }
    }
    return true;
}

static bool mapping_failure(freerknpu_device *dev) {
    uint16_t a[32]{}, w[32 * 32]{};
    float out[32]{};
    rlimit saved;
    if (getrlimit(RLIMIT_AS, &saved))
        return false;
    rlimit limit = {1, saved.rlim_max};
    if (setrlimit(RLIMIT_AS, &limit))
        return false;
    int rc = freerknpu_matmul(dev, 1, 32, 32, a, w, out);
    if (setrlimit(RLIMIT_AS, &saved))
        return false;
    return rc == -ENOMEM && freerknpu_matmul(dev, 1, 32, 32, a, w, out) == -EIO;
}

static bool exclusive_session(std::mt19937 &rng) {
    freerknpu_device *dev = nullptr, *other = nullptr;
    if (freerknpu_open(&dev, "rknpu-exclusive"))
        return false;
    bool ok = accuracy(dev, {1, 1536, 576}, rng) &&
              freerknpu_open(&other, "rknpu-exclusive") == -EWOULDBLOCK && !other;
    freerknpu_close(other);
    // A shared device in the same process must not block on the card lock.
    uint16_t a[32]{}, w[32 * 32]{};
    float out[32]{};
    freerknpu_device *shared = nullptr;
    if (ok) {
        freerknpu_weight *weight = nullptr;
        ok = freerknpu_open(&shared, "rknpu") == 0 &&
             freerknpu_weight_prepare(shared, 32, 32, w, &weight) == 0 &&
             freerknpu_matmul_prepared(shared, 1, a, weight, out) == -EBUSY &&
             freerknpu_matmul(shared, 1, 32, 32, a, w, out) == -EBUSY;
        freerknpu_weight_free(shared, weight);
        freerknpu_close(shared);
    }
    ok = ok && accuracy(dev, {1, 1536, 576}, rng);
    freerknpu_close(dev);
    if (!ok || freerknpu_open(&dev, "rknpu-exclusive"))
        return false;
    freerknpu_close(dev);
    // The refusal must clear once the exclusive session closes.
    if (freerknpu_open(&dev, "rknpu"))
        return false;
    ok = accuracy(dev, {1, 32, 32}, rng);
    freerknpu_close(dev);
    return ok;
}

static bool shared_device(freerknpu_device *dev, std::mt19937 &rng) {
    bool results[2] = {};
    std::thread worker([&] {
        std::mt19937 worker_rng(44);
        results[1] = accuracy(dev, {17, 96, 64}, worker_rng);
    });
    results[0] = accuracy(dev, {17, 96, 64}, rng);
    worker.join();
    if (!results[0] || !results[1])
        std::fprintf(stderr, "concurrent calls on one device failed\n");
    return results[0] && results[1];
}

int main(int argc, char **argv) {
    if (argc != 2 || (std::strcmp(argv[1], "rknpu") && std::strcmp(argv[1], "rocket"))) {
        std::fprintf(stderr, "usage: %s rknpu|rocket\n", argv[0]);
        return 2;
    }
    freerknpu_device *dev = nullptr;
    if (freerknpu_open(&dev, "invalid") != -EINVAL || dev)
        return 1;
    int rc = freerknpu_open(&dev, argv[1]);
    if (rc) {
        std::fprintf(stderr, "open %s returned %d\n", argv[1], rc);
        return rc == -ENODEV ? 77 : 1;
    }
    std::mt19937 rng(42);
    const Shape shapes[] = {
        {1, 32, 32},      {17, 96, 64},    {17, 96, 64},     {512, 32, 32},    {1, 4096, 32},
        {2, 64, 4096},    {1, 32, 32},     {65, 192, 576},   {33, 576, 1536},  {113, 1536, 576},
        {1, 192, 576},    {43, 576, 1536}, {1, 1536, 576},   {337, 544, 576},  {144, 96, 1024},
        {176, 128, 1536}, {1, 192, 576},   {288, 512, 1536}, {304, 544, 1536}, {512, 576, 1536},
        {1, 576, 1536},   {512, 192, 576}, {257, 192, 576},  {511, 32, 4096},  {512, 32, 4096},
        {17, 4096, 32},   {1, 1, 1},       {1, 9, 9},        {5, 17, 13},      {17, 33, 49},
        {1, 4128, 32},    {3, 4100, 37},   {1, 32, 32},      {15, 31, 4095},   {16, 32, 4096},
        {17, 33, 4096},   {1, 4095, 31},   {1, 4097, 33},    {111, 63, 576},   {112, 64, 576},
        {113, 65, 576},   {127, 95, 1024}, {129, 97, 1024},  {512, 1536, 576}, {65, 576, 576},
#ifdef FREERKNPU_EXTENDED
        {7, 32, 8191},    {8, 32, 8192},   {9, 33, 8192},    {1, 64, 4097},    {1, 96, 6144},
        {1, 8191, 32},    {1, 8192, 32},   {1, 8193, 33},    {257, 32, 8192},  {513, 33, 576},
        {1, 33, 8193},    {9, 33, 11008},  {8, 32, 16384},   {4096, 1, 32},    {513, 1, 8193},
        {8, 8192, 8192},  {1, 8193, 8193},
#endif
    };
    bool ok = rejects_invalid(dev) && precision(dev) && lifecycle(argv[1]);
    for (Shape shape : shapes) {
        if (!ok)
            break;
        ok = accuracy(dev, shape, rng);
    }
    const Shape realistic[] = {
        {1, 1536, 576}, {113, 1536, 576}, {512, 576, 576},
#ifdef FREERKNPU_EXTENDED
        {8, 32, 8192},  {9, 33, 11008},   {17, 96, 16384},
#endif
    };
    for (Shape shape : realistic) {
        if (!ok)
            break;
        ok = realistic_accuracy(dev, shape, rng);
    }
    if (ok) {
        freerknpu_device *other = nullptr;
        ok = freerknpu_open(&other, argv[1]) == 0;
        if (ok) {
            bool second_ok = false;
            std::thread worker([&] {
                std::mt19937 second_rng(43);
                second_ok = accuracy(other, shapes[1], second_rng);
            });
            ok = accuracy(dev, shapes[1], rng);
            worker.join();
            ok = ok && second_ok;
        }
        freerknpu_close(other);
    }
    if (ok)
        ok = shared_device(dev, rng);
    freerknpu_close(dev);
    if (ok && !std::strcmp(argv[1], "rknpu")) {
        ok = exclusive_session(rng);
        if (!ok)
            std::fprintf(stderr, "exclusive session or lock release failed\n");
    }
    if (ok) {
        if (freerknpu_open(&dev, argv[1]))
            return 1;
        ok = mapping_failure(dev);
        freerknpu_close(dev);
        if (!ok)
            std::fprintf(stderr, "failed mapping did not retire the device\n");
    }
    if (ok) {
        if (freerknpu_open(&dev, argv[1]))
            return 1;
        ok = accuracy(dev, shapes[0], rng);
        freerknpu_close(dev);
    }
    return ok ? 0 : 1;
}
