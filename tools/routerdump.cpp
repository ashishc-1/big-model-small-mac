// Router scores of every layer for a text, to test cache policies offline (see tools/cachelab.py).
// routerdump MODEL TEXT N_TOKENS OUT   writes: "RTR1", n_layer, n_expert, n_tokens, layer ids, then per layer [n_tokens][n_expert] float scores with the selection bias
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
struct Dump { std::map<int, std::vector<float>> biased, plain; int n_expert = 0; };
static bool want(const ggml_tensor * t, const char * p) { return strncmp(t->name, p, strlen(p)) == 0; }
static bool cb(ggml_tensor * t, bool ask, void * u) {
    const bool a = want(t, "ffn_moe_probs-"), b = want(t, "ffn_moe_probs_biased-");
    if (ask || !(a || b)) return a || b;
    Dump & d = *(Dump *) u; const int il = atoi(strrchr(t->name, '-') + 1); auto & v = (a ? d.plain : d.biased)[il]; const size_t n = ggml_nelements(t), o = v.size();
    d.n_expert = (int) t->ne[0]; v.resize(o + n); ggml_backend_tensor_get(t, v.data() + o, 0, n*sizeof(float)); return true;
}
int main(int c, char ** v) {
    if (c < 5) { fprintf(stderr, "routerdump MODEL TEXT N_TOKENS OUT\n"); return 1; }
    ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.load_mtp = false;
    llama_model_tensor_buft_override ov[] = {{"\\.ffn_(up|down|gate|gate_up)_exps", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))}, {nullptr, nullptr}}; mp.tensor_buft_overrides = ov;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 2;
    Dump d; auto cp = llama_context_default_params(); const int B = 512; cp.n_ctx = 8192; cp.n_batch = cp.n_ubatch = B; cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.moe_cache_size = (size_t) 600 << 20; cp.n_threads = 6; cp.cb_eval = cb; cp.cb_eval_user_data = &d;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 3;
    std::ifstream f(v[2]); std::stringstream ss; ss << f.rdbuf(); const std::string t = ss.str(); std::vector<llama_token> tk(t.size() + 8);
    int n = llama_tokenize(llama_model_get_vocab(m), t.data(), t.size(), tk.data(), tk.size(), true, false); n = std::min(n, atoi(v[3]))/B*B; if (n <= 0) return 4;
    for (int i = 0; i < n; i += B) { if (llama_decode(x, llama_batch_get_one(tk.data() + i, B))) return 5; llama_synchronize(x); fprintf(stderr, "%d/%d\n", i + B, n); }
    auto & s = d.biased.empty() ? d.plain : d.biased; FILE * o = fopen(v[4], "wb"); int h[3] = { (int) s.size(), d.n_expert, n }; fwrite("RTR1", 1, 4, o); fwrite(h, 4, 3, o);
    for (auto & k : s) fwrite(&k.first, 4, 1, o);
    fwrite(tk.data(), 4, n, o);
    for (auto & k : s) { if (k.second.size() != (size_t) n*d.n_expert) { fprintf(stderr, "layer %d: %zu values\n", k.first, k.second.size()); return 6; } fwrite(k.second.data(), 4, k.second.size(), o); }
    for (auto & k : d.plain) fwrite(k.second.data(), 4, k.second.size(), o);
    fclose(o); printf("%d layers, %d experts, %d tokens\n", h[0], h[1], h[2]); return 0;
}
