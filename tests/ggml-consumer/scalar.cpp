#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdio>
#include <cstdlib>

// A single dot product can nearly cancel. Compare to the actual FP16 operands
// instead of normalizing the activation rounding error by a near-zero result.
static void check(ggml_backend_t backend, int k) {
    ggml_context *ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, 1);
    ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf || !ggml_backend_supports_op(backend, y)) {
        std::fprintf(stderr, "FreeRKNPU cannot run scalar MUL_MAT k=%d\n", k);
        std::exit(1);
    }

    // Small binary fractions keep products and partial sums exact in FP32.
    // The second vector rounds -0.5003662109375 to -0.50048828125 in FP16.
    const float inputs[][8] = {{0.25f, -0.125f, 0.375f, -0.25f, 0.5f, 0.125f, -0.375f, 0.25f},
                               {0.5f, -0.5003662109375f},
                               {0.5f, -0.5f}};
    ggml_fp16_t weights[8];
    for (int i = 0; i < k; ++i)
        weights[i] = ggml_fp32_to_fp16(i < 2 ? 0.5f : (i % 2 ? -i : i) / 8.0f);
    ggml_backend_tensor_set(w, weights, 0, ggml_nbytes(w));
    for (const auto &input : inputs) {
        float expected = 0;
        for (int i = 0; i < k; ++i)
            expected += ggml_fp16_to_fp32(weights[i]) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(input[i]));
        ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FreeRKNPU scalar MUL_MAT execution failed k=%d\n", k);
            std::exit(1);
        }
        float actual;
        ggml_backend_tensor_get(y, &actual, 0, sizeof(actual));
        if (actual != expected) {
            std::fprintf(stderr, "FreeRKNPU scalar MUL_MAT k=%d: got %a, expected %a\n", k, actual, expected);
            std::exit(1);
        }
        if (k == 2 && input == inputs[1]) {
            const float fp32 =
                ggml_fp16_to_fp32(weights[0]) * input[0] + ggml_fp16_to_fp32(weights[1]) * input[1];
            // Match test-backend-ops: normalize by the first backend's output.
            const double relative = (actual - fp32) / actual;
            const double nmse = relative * relative;
            std::printf("Cancellation M=1 N=1 K=2: NPU %.13g, FP16 reference %.13g, FP32 reference %.13g. "
                        "NMSE %.9g %s 0.0005 (FP32 comparison only, non-blocking).\n",
                        actual, expected, fp32, nmse, nmse > 0.0005 ? "exceeds" : "is within");
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("FP16 reference MUL_MAT(m=1,n=1,k=%d): OK\n", k);
}

int main(int argc, char **argv) {
    if (argc == 2)
        ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t backend = ggml_backend_init_by_name("FreeRKNPU", nullptr);
    if (!backend) {
        std::fprintf(stderr, "FreeRKNPU backend unavailable\n");
        return 1;
    }
    const int widths[] = {1, 2, 3, 5, 8};
    for (int k : widths)
        check(backend, k);
    ggml_backend_free(backend);
}
