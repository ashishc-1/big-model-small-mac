// Times matrix-vector products of given shapes on the Metal backend, chained so that they run one after another.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <thread>
#include <chrono>
static double run(ggml_backend_t b, ggml_type ty, int64_t nc, int64_t nr, int nv, int reps, int gap_us) {
    ggml_init_params ip = { ggml_tensor_overhead()*4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context *c = ggml_init(ip), *cw = ggml_init(ip); const int nw = 24; // many matrices, so that the caches do not hold them
    std::vector<ggml_tensor*> w; for (int i = 0; i < nw; i++) w.push_back(ggml_new_tensor_2d(cw, ty, nc, nr));
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, nc, nv); ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, b);
    std::vector<float> f(nc*nr); std::mt19937 g(1); std::normal_distribution<float> N; for (auto &v : f) v = N(g);
    std::vector<char> q(ggml_row_size(ty, nc)*nr); if (ty == GGML_TYPE_F32) memcpy(q.data(), f.data(), q.size()); else ggml_quantize_chunk(ty, f.data(), q.data(), 0, nr, nc, nullptr);
    for (auto t : w) ggml_backend_tensor_set(t, q.data(), 0, q.size()); ggml_backend_tensor_set(x, f.data(), 0, nc*nv*4);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 4096, false); ggml_tensor * dep = nullptr;
    for (int i = 0; i < 96; i++) { // y = W x, then feed one value back so that the next product waits for it
        ggml_tensor * in = x; if (dep) in = ggml_add(c, x, ggml_scale(c, ggml_view_1d(c, dep, 1, 0), 1e-9f));
        dep = ggml_mul_mat(c, w[i % nw], in); ggml_build_forward_expand(gf, dep); }
    ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(b); ggml_gallocr_t ga = ggml_gallocr_new(bt); ggml_gallocr_alloc_graph(ga, gf);
    for (int i = 0; i < 4; i++) ggml_backend_graph_compute(b, gf); double s = 0;
    for (int i = 0; i < reps; i++) { if (gap_us) std::this_thread::sleep_for(std::chrono::microseconds(gap_us)); auto t = std::chrono::steady_clock::now(); ggml_backend_graph_compute(b, gf); s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
    ggml_gallocr_free(ga); ggml_backend_buffer_free(bw); ggml_free(c); ggml_free(cw); return s/reps/96*1e6;
}
int main() {
    ggml_backend_load_all(); ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr); printf("%s\n", ggml_backend_name(b));
    struct { int64_t c, r; const char * n; } S[] = {{2560, 640, "expert up 2560x640"}, {640, 2560, "expert down 640x2560"}};
    for (auto & s : S) for (int nv : {1}) { printf("%s x%d vectors:", s.n, nv);
        for (ggml_type t : {GGML_TYPE_Q2_0, GGML_TYPE_Q4_0}) printf("  %s %.0f us", ggml_type_name(t), run(b, t, s.c, s.r, nv, 40, 0)); printf("\n"); fflush(stdout); }
}
