// Hidden states of some layers and the selected experts of every layer, to train predictors of the next token's experts (see tools/probelab.py).
// probedump MODEL TEXT N_TOKENS OUT LAYER,LAYER,..   writes: "PRB1", n_layer, n_used, n_tokens, n_embd, n_states, layer ids, state layers, tokens,
//   per layer [n_tokens][n_used] int32 experts, per state [n_tokens][n_embd] float16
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
struct Dump { std::map<int, std::vector<int32_t>> top; std::map<int, std::vector<uint16_t>> st; std::vector<int> want; int n_used = 0, n_embd = 0; };
static bool is(const ggml_tensor * t, const char * p) { return strncmp(t->name, p, strlen(p)) == 0 && strchr(t->name, ' ') == nullptr; }
static bool cb(ggml_tensor * t, bool ask, void * u) {
    Dump & d = *(Dump *) u; const bool a = is(t, "ffn_moe_topk-"), b = is(t, "attn_norm-") || is(t, "result_norm"); if (!a && !b) return false;
    const int il = is(t, "result_norm") ? 99 : atoi(strrchr(t->name, '-') + 1); if (b && std::find(d.want.begin(), d.want.end(), il) == d.want.end()) return false; if (ask) return true;
    std::vector<uint8_t> raw(ggml_nbytes(t)); ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (a) { d.n_used = (int) t->ne[0]; for (int64_t i = 0; i < t->ne[1]; i++) for (int64_t k = 0; k < t->ne[0]; k++) d.top[il].push_back(*(int32_t *) (raw.data() + i*t->nb[1] + k*t->nb[0])); }
    else { d.n_embd = (int) t->ne[0]; auto & v = d.st[il]; const size_t n = ggml_nelements(t), o = v.size(); v.resize(o + n); if (t->type == GGML_TYPE_F32) ggml_fp32_to_fp16_row((float *) raw.data(), v.data() + o, n); else memcpy(v.data() + o, raw.data(), n*2); }
    return true;
}
int main(int c, char ** v) {
    if (c < 6) { fprintf(stderr, "probedump MODEL TEXT N_TOKENS OUT LAYERS\n"); return 1; }
    ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.lazy_mode = LLAMA_LAZY_MODE_ON; mp.load_mtp = false;
    llama_model_tensor_buft_override ov[] = {{"\\.ffn_(up|down|gate|gate_up)_exps", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))}, {nullptr, nullptr}}; mp.tensor_buft_overrides = ov;
    llama_model * m = llama_model_load_from_file(v[1], mp); if (!m) return 2;
    Dump d; { std::stringstream l(v[5]); for (std::string x; std::getline(l, x, ',');) d.want.push_back(atoi(x.c_str())); } auto cp = llama_context_default_params(); const int B = 1024; cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = B; cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.moe_cache_size = (size_t) 600 << 20; cp.n_threads = 6; cp.cb_eval = cb; cp.cb_eval_user_data = &d;
    llama_context * x = llama_init_from_model(m, cp); if (!x) return 3;
    std::ifstream f(v[2]); std::stringstream ss; ss << f.rdbuf(); const std::string t = ss.str(); std::vector<llama_token> tk(t.size() + 8);
    int n = llama_tokenize(llama_model_get_vocab(m), t.data(), t.size(), tk.data(), tk.size(), true, false); n = std::min(n, atoi(v[3]))/B*B; if (n <= 0) return 4;
    for (int i = 0; i < n; i += B) { if (i % 4096 == 0) llama_memory_clear(llama_get_memory(x), true); if (llama_decode(x, llama_batch_get_one(tk.data() + i, B))) return 5; llama_synchronize(x); fprintf(stderr, "%d/%d\n", i + B, n); }
    FILE * o = fopen(v[4], "wb"); int h[5] = { (int) d.top.size(), d.n_used, n, d.n_embd, (int) d.st.size() }; fwrite("PRB1", 1, 4, o); fwrite(h, 4, 5, o);
    for (auto & k : d.top) fwrite(&k.first, 4, 1, o); for (auto & k : d.st) fwrite(&k.first, 4, 1, o); fwrite(tk.data(), 4, n, o);
    for (auto & k : d.top) { if (k.second.size() != (size_t) n*d.n_used) { fprintf(stderr, "layer %d: %zu ids\n", k.first, k.second.size()); return 6; } fwrite(k.second.data(), 4, k.second.size(), o); }
    for (auto & k : d.st)  { if (k.second.size() != (size_t) n*d.n_embd) { fprintf(stderr, "state %d: %zu values\n", k.first, k.second.size()); return 7; } fwrite(k.second.data(), 2, k.second.size(), o); }
    fclose(o); printf("%d layers, %d used, %d tokens, %d values per state, %d states\n", h[0], h[1], h[2], h[3], h[4]); fflush(stdout); _Exit(0);
}
