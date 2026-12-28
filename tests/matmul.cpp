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
    constexpr uint32_t bad_m = 4097, bad_k = 16385;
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
    std::vector<uint16_t> tail(8193, 0x3c00);
    tail.back() = 0x7c00;
    if (freerknpu_weight_prepare(dev, 1, 8193, tail.data(), &weight) != -ERANGE || weight)
        return false;
    std::vector<uint16_t> ones(8193, 0x3c00);
    if (freerknpu_matmul(dev, 1, 1, 8193, tail.data(), ones.data(), out) != -ERANGE)
        return false;
    if (freerknpu_matmul(dev, 1, 1, 8193, ones.data(), ones.data(), out) || out[0] != 8193.0f)
        return false;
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

static bool accuracy_i8(freerknpu_device *dev, std::mt19937 &rng) {
    const Shape shapes[] = {
        {1, 32, 32},    {1, 128, 896},   {1, 896, 4864},   {1, 4864, 896}, {8, 96, 512},
        {16, 128, 896}, {128, 896, 896}, {128, 896, 4864}, {5, 33, 600},   {129, 97, 1024},
    };
    for (auto [m, n, k] : shapes) {
        std::vector<float> a(size_t(m) * k), ws(n), out(size_t(m) * n, NAN);
        std::vector<int8_t> w(size_t(n) * k);
        // Use integer values in [-127, 127] with max=127 in each 2048-element K-slice so scale=1 is exact.
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t p = 0; p < k; ++p)
                a[size_t(r) * k + p] = float(int(rng() % 9) - 4);
            for (uint32_t k0 = 0; k0 < k; k0 += 2048)
                a[size_t(r) * k + k0] = 127.0f;
        }
        for (uint32_t j = 0; j < n; ++j) {
            ws[j] = 0.25f * float((j % 4) + 1);
            for (uint32_t p = 0; p < k; ++p)
                w[size_t(j) * k + p] = int8_t(int(rng() % 7) - 3);
        }
        auto check = [&](const char *tag) {
            for (uint32_t r = 0; r < m; ++r)
                for (uint32_t j = 0; j < n; ++j) {
                    int32_t acc = 0;
                    for (uint32_t p = 0; p < k; ++p)
                        acc += int32_t(a[size_t(r) * k + p]) * int32_t(w[size_t(j) * k + p]);
                    float expected = float(acc) * ws[j];
                    if (out[size_t(r) * n + j] != expected) {
                        std::fprintf(stderr, "i8 %s M=%u N=%u K=%u [%u,%u] got %g expected %g\n", tag, m, n,
                                     k, r, j, out[size_t(r) * n + j], expected);
                        return false;
                    }
                }
            return true;
        };
        if (freerknpu_matmul_i8(dev, m, n, k, a.data(), w.data(), ws.data(), out.data()) != 0 ||
            !check("unprepared"))
            return false;
        freerknpu_weight *pw = nullptr;
        if (freerknpu_weight_prepare_i8(dev, n, k, w.data(), ws.data(), &pw) != 0)
            return false;
        std::vector<uint16_t> a16(size_t(m) * k, 0);
        if (freerknpu_matmul_prepared(dev, m, a16.data(), pw, out.data()) != -EINVAL) {
            freerknpu_weight_free(dev, pw);
            return false;
        }
        std::fill(out.begin(), out.end(), NAN);
        int rc = freerknpu_matmul_prepared_i8(dev, m, a.data(), pw, out.data());
        freerknpu_weight_free(dev, pw);
        if (rc != 0 || !check("prepared"))
            return false;
    }

    float bad_a[32]{}, bad_s[32]{}, out[32]{};
    int8_t w0[32 * 32]{};
    bad_a[0] = NAN;
    if (freerknpu_matmul_i8(dev, 1, 32, 32, bad_a, w0, nullptr, out) != -ERANGE)
        return false;
    bad_a[0] = 0.0f;
    bad_s[0] = INFINITY;
    freerknpu_weight *pw_bad = nullptr;
    if (freerknpu_weight_prepare_i8(dev, 32, 32, w0, bad_s, &pw_bad) != -ERANGE || pw_bad)
        return false;

    const uint32_t k_in = 128, n_ff = 256, n_out = 128;
    std::vector<int8_t> wg(n_ff * k_in), wu(n_ff * k_in), wd(n_out * n_ff);
    std::vector<float> sg(n_ff, 0.02f), su(n_ff, 0.02f), sd(n_out, 0.02f);
    for (auto &v : wg)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wu)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wd)
        v = int8_t(int(rng() % 11) - 5);
    freerknpu_weight *pwg = nullptr, *pwu = nullptr, *pwd = nullptr;
    if (freerknpu_weight_prepare_i8(dev, n_ff, k_in, wg.data(), sg.data(), &pwg) ||
        freerknpu_weight_prepare_i8(dev, n_ff, k_in, wu.data(), su.data(), &pwu) ||
        freerknpu_weight_prepare_i8(dev, n_out, n_ff, wd.data(), sd.data(), &pwd)) {
        freerknpu_weight_free(dev, pwg);
        freerknpu_weight_free(dev, pwu);
        freerknpu_weight_free(dev, pwd);
        return false;
    }
    bool ok = true;
    for (uint32_t m : {1u, 16u}) {
        std::vector<float> a(m * k_in), g_ref(m * n_ff), u_ref(m * n_ff), g_m(m * n_ff), u_m(m * n_ff),
            ffn_ref(m * n_out), ffn_got(m * n_out);
        for (auto &v : a)
            v = 0.05f * float(int(rng() % 21) - 10);
        const freerknpu_weight *ws2[2] = {pwg, pwu};
        float *outs2[2] = {g_m.data(), u_m.data()};
        if (freerknpu_matmul_prepared_i8(dev, m, a.data(), pwg, g_ref.data()) ||
            freerknpu_matmul_prepared_i8(dev, m, a.data(), pwu, u_ref.data()) ||
            freerknpu_matmul_prepared_i8_multi(dev, m, a.data(), 2, ws2, outs2) ||
            freerknpu_ffn_swiglu_i8(dev, m, a.data(), pwg, pwu, pwd, ffn_got.data())) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < g_ref.size(); ++i) {
            if (g_m[i] != g_ref[i] || u_m[i] != u_ref[i]) {
                std::fprintf(stderr, "i8 multi mismatch at M=%u idx=%zu\n", m, i);
                ok = false;
                break;
            }
            g_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        }
        if (!ok || freerknpu_matmul_prepared_i8(dev, m, g_ref.data(), pwd, ffn_ref.data())) {
            ok = false;
            break;
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < ffn_ref.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ffn_got[i] - ffn_ref[i]));
        if (max_diff > 1e-2f) {
            std::fprintf(stderr, "i8 ffn_swiglu M=%u max_diff=%g\n", m, max_diff);
            ok = false;
            break;
        }
        if (freerknpu_ffn_glu_i8(dev, m, a.data(), pwg, pwu, pwd, 99, ffn_got.data()) != -EINVAL ||
            freerknpu_ffn_glu_i8(dev, m, a.data(), pwg, pwu, pwd, FREERKNPU_GLU_GEGLU, ffn_got.data())) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < g_m.size(); ++i) {
            float g = g_m[i];
            g_ref[i] =
                0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u_m[i];
        }
        if (freerknpu_matmul_prepared_i8(dev, m, g_ref.data(), pwd, ffn_ref.data())) {
            ok = false;
            break;
        }
        max_diff = 0.0f;
        for (size_t i = 0; i < ffn_ref.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ffn_got[i] - ffn_ref[i]));
        if (max_diff > 1e-2f) {
            std::fprintf(stderr, "i8 ffn_geglu M=%u max_diff=%g\n", m, max_diff);
            ok = false;
            break;
        }
        if (freerknpu_ffn_glu_i8(dev, m, a.data(), pwg, pwu, pwd, FREERKNPU_GLU_GEGLU_ERF, ffn_got.data())) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < g_m.size(); ++i)
            g_ref[i] = 0.5f * g_m[i] * (1.0f + std::erf(g_m[i] * 0.7071067811865475f)) * u_m[i];
        if (freerknpu_matmul_prepared_i8(dev, m, g_ref.data(), pwd, ffn_ref.data())) {
            ok = false;
            break;
        }
        max_diff = 0.0f;
        for (size_t i = 0; i < ffn_ref.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ffn_got[i] - ffn_ref[i]));
        if (max_diff > 1e-2f) {
            std::fprintf(stderr, "i8 ffn_geglu_erf M=%u max_diff=%g\n", m, max_diff);
            ok = false;
            break;
        }
        if (m == 1) {
            const freerknpu_weight *wg3[3] = {pwg, pwu, pwg};
            const freerknpu_weight *wu3[3] = {pwu, pwg, pwu};
            const freerknpu_weight *wd3[3] = {pwd, pwd, pwd};
            std::vector<float> mo0(n_out), mo1(n_out), mo2(n_out), mref(n_out);
            float *mouts[3] = {mo0.data(), mo1.data(), mo2.data()};
            if (freerknpu_moe_ffn_glu_i8(dev, 3, a.data(), wg3, wu3, wd3, FREERKNPU_GLU_SWIGLU, mouts)) {
                ok = false;
                break;
            }
            for (int e = 0; e < 3; ++e) {
                if (freerknpu_ffn_glu_i8(dev, 1, a.data(), wg3[e], wu3[e], wd3[e], FREERKNPU_GLU_SWIGLU,
                                         mref.data())) {
                    ok = false;
                    break;
                }
                float md = 0.0f;
                for (uint32_t i = 0; i < n_out; ++i)
                    md = std::max(md, std::fabs(mouts[e][i] - mref[i]));
                if (md > 1e-4f) {
                    std::fprintf(stderr, "i8 moe_ffn_glu e=%d max_diff=%g\n", e, md);
                    ok = false;
                    break;
                }
            }
            if (!ok)
                break;
        }
    }
    if (ok) {
        // Batched multi-token MoE FFN with mixed m=1 and SDK padded m_per_expert (up to 64 experts).
        const uint32_t ne_b = 64;
        std::vector<uint32_t> m_list(ne_b);
        std::vector<std::vector<float>> in_b(ne_b), out_b(ne_b), ref_b(ne_b);
        std::vector<const float *> in_ptrs(ne_b);
        std::vector<float *> out_ptrs(ne_b);
        std::vector<const freerknpu_weight *> wg_b(ne_b), wu_b(ne_b), wd_b(ne_b);
        const uint32_t m_pat[4] = {1u, 5u, 12u, 16u};
        for (uint32_t e = 0; e < ne_b; ++e) {
            m_list[e] = m_pat[e & 3u];
            in_b[e].resize(size_t(m_list[e]) * k_in);
            out_b[e].resize(size_t(m_list[e]) * n_out);
            ref_b[e].resize(size_t(m_list[e]) * n_out);
            for (auto &v : in_b[e])
                v = 0.05f * float(int(rng() % 21) - 10);
            in_ptrs[e] = in_b[e].data();
            out_ptrs[e] = out_b[e].data();
            wg_b[e] = (e & 1u) ? pwu : pwg;
            wu_b[e] = (e & 1u) ? pwg : pwu;
            wd_b[e] = pwd;
        }
        if (freerknpu_moe_ffn_glu_batched_i8(dev, ne_b, m_list.data(), in_ptrs.data(), wg_b.data(),
                                             wu_b.data(), wd_b.data(), FREERKNPU_GLU_SWIGLU,
                                             out_ptrs.data())) {
            std::fprintf(stderr, "i8 moe_ffn_glu_batched failed\n");
            ok = false;
        }
        for (uint32_t e = 0; e < 8 && ok; ++e) {
            if (freerknpu_ffn_glu_i8(dev, m_list[e], in_ptrs[e], wg_b[e], wu_b[e], wd_b[e],
                                     FREERKNPU_GLU_SWIGLU, ref_b[e].data())) {
                ok = false;
                break;
            }
            float md = 0.0f;
            for (size_t i = 0; i < ref_b[e].size(); ++i)
                md = std::max(md, std::fabs(out_b[e][i] - ref_b[e][i]));
            if (md > 1e-3f) {
                std::fprintf(stderr, "i8 moe_ffn_glu_batched e=%u m=%u max_diff=%g\n", e, m_list[e], md);
                ok = false;
                break;
            }
        }
    }
    freerknpu_weight_free(dev, pwg);
    freerknpu_weight_free(dev, pwu);
    freerknpu_weight_free(dev, pwd);

    // k > 2048 exercises the 2048-slice gate/up and down k-split at m=128.
    const uint32_t k2 = 3072, n_ff2 = 256, n_out2 = 128;
    std::vector<int8_t> wg2(n_ff2 * k2), wu2(n_ff2 * k2), wd2(n_out2 * n_ff2);
    std::vector<float> sg2(n_ff2, 0.02f), su2(n_ff2, 0.02f), sd2(n_out2, 0.02f);
    for (auto &v : wg2)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wu2)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wd2)
        v = int8_t(int(rng() % 11) - 5);
    freerknpu_weight *pwg2 = nullptr, *pwu2 = nullptr, *pwd2 = nullptr;
    if (freerknpu_weight_prepare_i8(dev, n_ff2, k2, wg2.data(), sg2.data(), &pwg2) ||
        freerknpu_weight_prepare_i8(dev, n_ff2, k2, wu2.data(), su2.data(), &pwu2) ||
        freerknpu_weight_prepare_i8(dev, n_out2, n_ff2, wd2.data(), sd2.data(), &pwd2)) {
        freerknpu_weight_free(dev, pwg2);
        freerknpu_weight_free(dev, pwu2);
        freerknpu_weight_free(dev, pwd2);
        return false;
    }
    for (uint32_t m : {1u, 128u}) {
        std::vector<float> a(m * k2), g_ref(m * n_ff2), u_ref(m * n_ff2), ffn_ref(m * n_out2),
            ffn_got(m * n_out2);
        for (auto &v : a)
            v = 0.05f * float(int(rng() % 21) - 10);
        if (freerknpu_matmul_prepared_i8(dev, m, a.data(), pwg2, g_ref.data()) ||
            freerknpu_matmul_prepared_i8(dev, m, a.data(), pwu2, u_ref.data()) ||
            freerknpu_ffn_swiglu_i8(dev, m, a.data(), pwg2, pwu2, pwd2, ffn_got.data()))
            return false;
        for (size_t i = 0; i < g_ref.size(); ++i)
            g_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        if (freerknpu_matmul_prepared_i8(dev, m, g_ref.data(), pwd2, ffn_ref.data()))
            return false;
        float max_diff = 0.0f;
        for (size_t i = 0; i < ffn_ref.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ffn_got[i] - ffn_ref[i]));
        if (max_diff > 1e-2f) {
            std::fprintf(stderr, "i8 ffn_swiglu k3072 M=%u max_diff=%g\n", m, max_diff);
            return false;
        }
    }
    freerknpu_weight_free(dev, pwg2);
    freerknpu_weight_free(dev, pwu2);
    freerknpu_weight_free(dev, pwd2);

    // n_ff > 4096 exercises the 2048-slice down k-split at m=128.
    const uint32_t k3 = 128, n_ff3 = 4096, n_out3 = 128;
    std::vector<int8_t> wg3(n_ff3 * k3), wu3(n_ff3 * k3), wd3(n_out3 * n_ff3);
    std::vector<float> sg3(n_ff3, 0.02f), su3(n_ff3, 0.02f), sd3(n_out3, 0.02f);
    for (auto &v : wg3)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wu3)
        v = int8_t(int(rng() % 11) - 5);
    for (auto &v : wd3)
        v = int8_t(int(rng() % 11) - 5);
    freerknpu_weight *pwg3 = nullptr, *pwu3 = nullptr, *pwd3 = nullptr;
    if (freerknpu_weight_prepare_i8(dev, n_ff3, k3, wg3.data(), sg3.data(), &pwg3) ||
        freerknpu_weight_prepare_i8(dev, n_ff3, k3, wu3.data(), su3.data(), &pwu3) ||
        freerknpu_weight_prepare_i8(dev, n_out3, n_ff3, wd3.data(), sd3.data(), &pwd3)) {
        freerknpu_weight_free(dev, pwg3);
        freerknpu_weight_free(dev, pwu3);
        freerknpu_weight_free(dev, pwd3);
        return false;
    }
    for (uint32_t m : {1u, 128u}) {
        std::vector<float> a(m * k3), g_ref(m * n_ff3), u_ref(m * n_ff3), ffn_ref(m * n_out3),
            ffn_got(m * n_out3);
        for (auto &v : a)
            v = 0.05f * float(int(rng() % 21) - 10);
        if (freerknpu_matmul_prepared_i8(dev, m, a.data(), pwg3, g_ref.data()) ||
            freerknpu_matmul_prepared_i8(dev, m, a.data(), pwu3, u_ref.data()) ||
            freerknpu_ffn_swiglu_i8(dev, m, a.data(), pwg3, pwu3, pwd3, ffn_got.data()))
            return false;
        for (size_t i = 0; i < g_ref.size(); ++i)
            g_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        if (freerknpu_matmul_prepared_i8(dev, m, g_ref.data(), pwd3, ffn_ref.data()))
            return false;
        float max_diff = 0.0f;
        for (size_t i = 0; i < ffn_ref.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ffn_got[i] - ffn_ref[i]));
        if (max_diff > 1e-2f) {
            std::fprintf(stderr, "i8 ffn_swiglu nff4096 M=%u max_diff=%g\n", m, max_diff);
            return false;
        }
    }
    freerknpu_weight_free(dev, pwg3);
    freerknpu_weight_free(dev, pwu3);
    freerknpu_weight_free(dev, pwd3);
    if (ok) {
        // Verify freerknpu_flash_attn_strided (chained vtpt+qkt + direct strided Q/K/V) matches
        // freerknpu_flash_attn_f16 across multi-block GQA causal attention.
        const uint32_t n_kv = 4, gh = 2, n_q = 256, dk = 128, dv = 128, j_len = 512;
        const float q_scale = 0.08838835f;
        const uint32_t k_tok_stride = n_kv * dk, k_h_stride = dk;
        const uint32_t v_tok_stride = n_kv * dv, v_h_stride = dv;
        std::vector<float> q_f32(size_t(n_kv * gh) * n_q * dk);
        std::vector<uint16_t> q_f16(q_f32.size());
        std::vector<uint16_t> k_str(size_t(j_len) * k_tok_stride), v_str(size_t(j_len) * v_tok_stride);
        std::vector<uint16_t> k_pack(size_t(n_kv) * j_len * dk), vt_pack(size_t(n_kv) * dv * j_len);
        for (size_t i = 0; i < q_f32.size(); ++i) {
            q_f16[i] = random_half(rng);
            q_f32[i] = half_to_float(q_f16[i]) / q_scale;
        }
        for (uint32_t j = 0; j < j_len; ++j) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                for (uint32_t d = 0; d < dk; ++d) {
                    uint16_t hv = random_half(rng);
                    k_str[size_t(j) * k_tok_stride + size_t(h) * k_h_stride + d] = hv;
                    k_pack[(size_t(h) * j_len + j) * dk + d] = hv;
                }
                for (uint32_t d = 0; d < dv; ++d) {
                    uint16_t hv = random_half(rng);
                    v_str[size_t(j) * v_tok_stride + size_t(h) * v_h_stride + d] = hv;
                    vt_pack[(size_t(h) * dv + d) * j_len + j] = hv;
                }
            }
        }
        std::vector<float> out_ref(size_t(n_kv * gh) * n_q * dv, 0.0f);
        std::vector<float> out_str(out_ref.size(), 0.0f);
        int rc1 = freerknpu_flash_attn_f16(dev, n_kv, gh, n_q, dk, dv, j_len, q_f16.data(), k_pack.data(),
                                           vt_pack.data(), nullptr, 0, 256, 0.0f, out_ref.data(), 0, 0);
        int rc2 = freerknpu_flash_attn_strided(dev, n_kv, gh, n_q, dk, dv, j_len, q_f32.data(), n_q * dk, dk,
                                               q_scale, k_str.data(), k_h_stride, k_tok_stride, v_str.data(),
                                               v_h_stride, v_tok_stride, nullptr, 0, 256, 0.0f,
                                               out_str.data(), 0, 0);
        if (rc1 == 0 || rc2 == 0) {
            if (rc1 != 0 || rc2 != 0) {
                std::fprintf(stderr, "flash_attn_strided rc1=%d rc2=%d\n", rc1, rc2);
                ok = false;
            } else {
                float max_diff = 0.0f;
                for (size_t i = 0; i < out_ref.size(); ++i)
                    max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_str[i]));
                if (max_diff > 1e-3f) {
                    std::fprintf(stderr, "flash_attn_strided max_diff=%g\n", max_diff);
                    ok = false;
                }
            }
        }
    }
    return ok;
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
        {7, 32, 8191},    {8, 32, 8192},   {9, 33, 8192},    {1, 64, 4097},    {1, 96, 6144},
        {1, 8191, 32},    {1, 8192, 32},   {1, 8193, 33},    {257, 32, 8192},  {513, 33, 576},
        {1, 33, 8193},    {9, 33, 11008},  {8, 32, 16384},   {4096, 1, 32},    {513, 1, 8193},
        {8, 8192, 8192},  {1, 8193, 8193},
    };
    bool ok = rejects_invalid(dev) && precision(dev) && lifecycle(argv[1]) && accuracy_i8(dev, rng);
    // Wide decode INT8 (N >= 24576) must keep per-core N < 8192 so subsequent FP16 tasks stay in FP16 mode.
    if (ok) {
        const uint32_t wn = 24576, wk = 512;
        std::vector<int8_t> wi(size_t(wn) * wk, 0);
        std::vector<float> af(wk, 1.0f), ws(wn, 0.01f), cf(wn, NAN);
        freerknpu_weight *pw = nullptr;
        ok = freerknpu_weight_prepare_i8(dev, wn, wk, wi.data(), ws.data(), &pw) == 0 &&
             freerknpu_matmul_prepared_i8(dev, 1, af.data(), pw, cf.data()) == 0;
        freerknpu_weight_free(dev, pw);
    }
    for (Shape shape : shapes) {
        if (!ok)
            break;
        ok = accuracy(dev, shape, rng);
    }
    const Shape realistic[] = {
        {1, 1536, 576}, {113, 1536, 576}, {512, 576, 576}, {8, 32, 8192}, {9, 33, 11008}, {17, 96, 16384},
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
