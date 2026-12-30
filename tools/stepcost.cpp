// Pure compute cost of one decode step for batches of 1..N tokens. The same token is repeated, so that the experts are already cached.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
int main(int c, char **v) {
    ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.load_mtp = false;
    auto cpu = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", cpu}, {"\\.ffn_(up|down|gate|gate_up)_exps", cpu}, {nullptr, nullptr}}; mp.tensor_buft_overrides = ov;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 256; cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.moe_cache_size = (size_t) atol(v[2]) << 20; cp.n_threads = 8;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 2; int from = c > 3 ? atoi(v[3]) : 1, to = c > 4 ? atoi(v[4]) : 5, reps = c > 5 ? atoi(v[5]) : 40;
    std::vector<llama_token> t(16, 264);
    for (int n = from; n <= to; n++) {
        for (int i = 0; i < 25; i++) { auto b = llama_batch_get_one(t.data(), n); b.logits = nullptr; if (llama_decode(x, b)) return 3; llama_synchronize(x); }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) { if (llama_decode(x, llama_batch_get_one(t.data(), n))) return 3; llama_synchronize(x); }
        printf("batch %d: %.1f ms per step\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()/reps*1e3); fflush(stdout);
        llama_memory_clear(llama_get_memory(x), true);
    }
    llama_free(x); llama_model_free(m);
}
