#include <freerknpu/neon.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace neon = freerknpu::neon;

static std::vector<float> samples(int count) {
    std::vector<float> values(count);
    for (int i = 0; i < count; ++i)
        values[i] = ((17 * i + i / 7) % 43 - 21) / 16.0f;
    return values;
}

static void check(const char *name, const std::vector<float> &got, const std::vector<float> &expected) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(got[i] - expected[i]) <= 1e-6f)
            continue;
        std::fprintf(stderr, "%s[%zu]: got %g, expected %g\n", name, i, got[i], expected[i]);
        std::exit(EXIT_FAILURE);
    }
}

static void rope(bool normal) {
    constexpr int dim = 20, offset = 2, pairs = 7;
    const auto src = samples(dim);
    auto expected = src;
    float c[pairs], s[pairs];
    for (int i = 0; i < pairs; ++i) {
        c[i] = std::cos(0.3f * (i + 1));
        s[i] = std::sin(0.3f * (i + 1));
        const int x = offset + (normal ? 2 * i : i);
        const int y = x + (normal ? 1 : pairs);
        expected[x] = src[x] * c[i] - src[y] * s[i];
        expected[y] = src[x] * s[i] + src[y] * c[i];
    }
    for (bool inplace : {false, true}) {
        auto dst = inplace ? src : std::vector<float>(dim, -99);
        neon::rope_head_f32(inplace ? dst.data() : src.data(), dst.data(), dim, 2 * pairs, offset, normal, c,
                            s);
        check(normal ? "rope interleaved" : "rope split", dst, expected);
    }
}

static void transpose() {
    constexpr int rows = 20, cols = 28, ld = cols + 3, out_ld = rows + 1;
    const auto src = samples(rows * ld);
    std::vector<float> dst(cols * out_ld, -99);
    auto expected = dst;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            expected[j * out_ld + i] = src[i * ld + j];
    neon::transpose_f32_4x4(src.data(), ld, dst.data(), out_ld, rows, cols);
    check("transpose", dst, expected);
}

static void gemm(int m, int n, int k, float alpha, float beta, bool lower_out, bool lower_a) {
    const int lda = k + 1, ldb = n + 3, ldc = n + 5;
    auto a = samples(m * lda);
    const auto b = samples(k * ldb);
    auto c = samples(m * ldc);
    auto expected = c;
    for (int i = 0; i < m; ++i) {
        if (lower_a)
            for (int p = i + 1; p < k; ++p)
                a[i * lda + p] = 0;
        for (int j = 0; j < n; ++j) {
            // Triangular output leaves the upper triangle unspecified.
            if (lower_out && j > i) {
                expected[i * ldc + j] = 0;
                continue;
            }
            float sum = 0;
            for (int p = 0; p < k; ++p)
                sum += a[i * lda + p] * b[p * ldb + j];
            expected[i * ldc + j] = alpha * sum + beta * c[i * ldc + j];
        }
    }
    neon::gemm_f32_4x4(m, n, k, a.data(), lda, b.data(), ldb, c.data(), ldc, alpha, beta, lower_out, lower_a);
    if (lower_out)
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < n; ++j)
                c[i * ldc + j] = 0;
    check("gemm", c, expected);
}

int main() {
    rope(false);
    rope(true);
    transpose();
    gemm(12, 20, 16, 1, 0, false, false);
    gemm(36, 12, 256, -1, 1, false, false);
    gemm(36, 36, 20, 0.5f, 0, true, false);
    gemm(12, 12, 12, 1, 0.5f, false, true);
    gemm(36, 36, 36, 0.25f, -0.5f, true, true);
}
