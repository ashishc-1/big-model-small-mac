// Quality cost of an engine setting: teacher-forced text in small batches, compared with saved reference logits.
// klcheck MODEL TEXT REF.bin save|cmp CACHE_MIB N_TOKENS BATCH
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int c, char **v) {
    if (c < 8) return 1; ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.load_mtp = false;
    auto cpu = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    llama_model_tensor_buft_override ov[] = {{"per_layer_token_embd", cpu}, {"\\.ffn_(up|down|gate|gate_up)_exps", cpu}, {nullptr, nullptr}}; mp.tensor_buft_overrides = ov;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 2; auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = std::max(32, atoi(v[7])); cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.moe_cache_size = (size_t) atol(v[5]) << 20; cp.n_threads = 6;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 3; const llama_vocab * vo = llama_model_get_vocab(m); const int V = llama_vocab_n_tokens(vo);
    std::ifstream f(v[2]); std::stringstream ss; ss << f.rdbuf(); std::string t = ss.str(); std::vector<llama_token> tk(t.size() + 8); int n = llama_tokenize(vo, t.data(), t.size(), tk.data(), tk.size(), false, true); n = std::min(n, atoi(v[6])); const int B = atoi(v[7]);
    const bool save = std::string(v[4]) == "save"; FILE * r = fopen(v[3], save ? "wb" : "rb"); if (!r) return 4;
    std::vector<__fp16> h(V); double kl = 0, nll = 0, nr = 0; int agree = 0, cnt = 0; auto t0 = std::chrono::steady_clock::now(); double dec = 0;
    llama_batch b = llama_batch_init(B, 0, 1);
    for (int i = 0; i + 1 < n; i += B) {
        b.n_tokens = std::min(B, n - i); for (int j = 0; j < b.n_tokens; j++) { b.token[j] = tk[i+j]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1; }
        auto a = std::chrono::steady_clock::now(); if (llama_decode(x, b)) return 5; llama_synchronize(x); dec += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        for (int j = 0; j < b.n_tokens && i + j + 1 < n; j++) {
            const float * l = llama_get_logits_ith(x, j); float mx = -1e30f; int am = 0; for (int k = 0; k < V; k++) if (l[k] > mx) { mx = l[k]; am = k; } double z = 0; for (int k = 0; k < V; k++) z += exp((double) l[k] - mx); const double lz = log(z) + mx; const int nx = tk[i+j+1];
            if (save) { for (int k = 0; k < V; k++) h[k] = (__fp16) (l[k] - mx); fwrite(h.data(), 2, V, r); nll += lz - l[nx]; cnt++; continue; }
            if (fread(h.data(), 2, V, r) != (size_t) V) return 6; double zr = 0; float hm = -1e30f; int ar = 0; for (int k = 0; k < V; k++) { zr += exp((double) h[k]); if (h[k] > hm) { hm = h[k]; ar = k; } } const double lr = log(zr);
            double d = 0; for (int k = 0; k < V; k++) { const double p = h[k] - lr; if (p > -18) d += exp(p)*(p - (l[k] - lz)); } if (cnt >= 32) { kl += d; } agree += am == ar; nll += lz - l[nx]; nr += lr - h[nx]; { char pc[64]; int pl = llama_token_to_piece(vo, nx, pc, 63, 0, true); pc[pl > 0 ? pl : 0] = 0; for (char * q = pc; *q; q++) if (*q == '\n') *q = '~'; fprintf(stderr, "POS %d %.4f %.4f %s\n", cnt, (lz - l[nx]) - (lr - h[nx]), d, pc); } cnt++; }
    }
    if (save) printf("reference: %d tokens, perplexity %.4f, %.0f ms per step of %d\n", cnt, exp(nll/cnt), dec/((n + B - 1)/B)*1e3, B);
    else printf("KL %.5f | same top token %.1f%% | perplexity %.4f vs %.4f | %.0f ms per step of %d\n", kl/std::max(1, cnt - 32), 100.0*agree/cnt, exp(nll/cnt), exp(nr/cnt), dec/((n + B - 1)/B)*1e3, B);
    fclose(r); llama_free(x); llama_model_free(m); return 0;
}
