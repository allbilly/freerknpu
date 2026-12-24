#include <ggml-backend.h>
#include <llama.h>

#include <cstdio>
#include <cstring>

// Load the same model in separate CPU-only and FreeRKNPU processes. Emit
// token IDs directly, without parsing verbose logs or retokenizing text.
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    const bool offload = std::strcmp(argv[3], "FreeRKNPU") == 0;
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("FreeRKNPU"), nullptr};
    if (offload != (devices[0] != nullptr))
        return 1;
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = offload ? 99 : 0;
    auto *model = llama_model_load_from_file(argv[2], mp);
    if (!model)
        return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 1;
    const char prompt[] = "The capital of France is";
    llama_token tokens[128];
    int count =
        llama_tokenize(llama_model_get_vocab(model), prompt, sizeof(prompt) - 1, tokens, 128, true, false);
    if (count < 2)
        return 1;
    auto *batch = llama_batch_ext_init(ctx);
    auto *sampler = llama_sampler_init_greedy();
    llama_pos pos = 0;
    for (int step = 0; step < 16; ++step) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos))
                return 1;
            ++pos;
        }
        if (!llama_batch_ext_set_output_logits(batch, count - 1, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            return 1;
        tokens[0] = llama_sampler_sample(sampler, ctx, -1);
        if (tokens[0] < 0)
            return 1;
        std::printf("%d\n", tokens[0]);
        count = 1;
    }
    llama_sampler_free(sampler);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
