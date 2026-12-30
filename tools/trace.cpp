// Records which experts the router picks, per layer and token, while a model generates text.
// Output: header line (text) then int16 records [prompt_id, is_gen, layer, k ids...].
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
struct Tr { FILE *f; int16_t prompt = 0, gen = 0; int k = 0; std::vector<int32_t> row; std::vector<int16_t> out; };
static bool cb(ggml_tensor *t, bool ask, void *u) {
    if (strncmp(t->name, "ffn_moe_topk-", 13)) return false;
    if (ask) return true;
    Tr &r = *(Tr *)u; int il = atoi(t->name + 13); int k = t->ne[0]; r.k = k; r.row.resize(k); r.out.resize(k + 3);
    for (int64_t i = 0; i < t->ne[1]; i++) {
        ggml_backend_tensor_get(t, r.row.data(), i * t->nb[1], k * 4);
        r.out[0] = r.prompt; r.out[1] = r.gen; r.out[2] = il;
        for (int j = 0; j < k; j++) r.out[3 + j] = r.row[j];
        fwrite(r.out.data(), 2, k + 3, r.f);
    }
    return true;
}
int main(int c, char **v) {
    if (c < 6) { fprintf(stderr, "trace MODEL PROMPTS OUT NGEN NGL [CACHE_MIB] [HOST_MIB]\n"); return 1; }
    int ngen = atoi(v[4]), ngl = atoi(v[5]); size_t cache = c > 6 ? atol(v[6]) << 20 : 0, host = c > 7 ? atol(v[7]) << 20 : 0;
    ggml_backend_load_all_from_path(getenv("GGML_DIR")); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.load_mtp = false;
    llama_model_tensor_buft_override ov[2] = {{"ffn_(gate|up|down|gate_up)_exps", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))}, {nullptr, nullptr}};
    if (ngl > 0) mp.tensor_buft_overrides = ov;
    llama_model *m = llama_model_load_from_file(v[1], mp); if (!m) return 2;
    Tr tr; tr.f = fopen(v[3], "wb");
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 256; cp.n_threads = cp.n_threads_batch = 8; cp.cb_eval = cb; cp.cb_eval_user_data = &tr;
    cp.moe_cache_size = cache; cp.moe_cache_host_size = host;
    llama_context *x = llama_init_from_model(m, cp); if (!x) return 3;
    const llama_vocab *vo = llama_model_get_vocab(m);
    llama_sampler *s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s, llama_sampler_init_top_k(20)); llama_sampler_chain_add(s, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(s, llama_sampler_init_temp(0.7f)); llama_sampler_chain_add(s, llama_sampler_init_dist(1));
    std::ifstream in(v[2]); std::string line; int total = 0; auto t0 = std::chrono::steady_clock::now();
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::string p = "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        std::vector<llama_token> tk(p.size() + 8); int n = llama_tokenize(vo, p.data(), p.size(), tk.data(), tk.size(), false, true); tk.resize(n);
        llama_memory_clear(llama_get_memory(x), true); tr.gen = 0;
        for (int i = 0; i < n; i += 256) if (llama_decode(x, llama_batch_get_one(tk.data() + i, std::min(256, n - i)))) return 4;
        tr.gen = 1; std::string text; auto t1 = std::chrono::steady_clock::now(); int g = 0;
        for (; g < ngen; g++) {
            llama_token id = llama_sampler_sample(s, x, -1); if (llama_vocab_is_eog(vo, id)) break;
            char b[256]; int l = llama_token_to_piece(vo, id, b, 256, 0, true); if (l > 0) text.append(b, l);
            if (llama_decode(x, llama_batch_get_one(&id, 1))) return 5;
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(); total += g; fflush(tr.f);
        printf("prompt %d: %d prompt tok, %d gen, %.2f tok/s | %.160s\n", tr.prompt, n, g, g / dt, text.c_str()); fflush(stdout); tr.prompt++;
    }
    printf("K=%d total=%d wall=%.0fs\n", tr.k, total, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    fclose(tr.f); return 0;
}
