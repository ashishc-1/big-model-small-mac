// Times mul_mat_id with 2-bit experts for a drafted step, and prints a checksum of the result to compare kernels.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
    ggml_backend_load_all(); ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr); std::mt19937 g(7); std::normal_distribution<float> N;
    for (auto [nc, nr, ku] : {std::tuple<int,int,int>{2560, 640, 1}, {640, 2560, 10}}) for (int nt : {1, 3, 4}) for (int share : {0, 1}) {
        const int E = 80, K = 10, R = 48; ggml_init_params ip = {ggml_tensor_overhead()*1024 + ggml_graph_overhead_custom(1024, false), nullptr, true}; ggml_context * c = ggml_init(ip), * w = ggml_init(ip);
        ggml_tensor * ex = ggml_new_tensor_3d(w, GGML_TYPE_Q2_0, nc, nr, E), * x = ggml_new_tensor_3d(w, GGML_TYPE_F32, nc, ku, nt), * id = ggml_new_tensor_2d(w, GGML_TYPE_I32, K, nt); auto bw = ggml_backend_alloc_ctx_tensors(w, b);
        std::vector<float> f((size_t) nc*nr*E); for (auto & v : f) v = N(g)*0.02f; std::vector<char> q(ggml_nbytes(ex)); ggml_quantize_chunk(GGML_TYPE_Q2_0, f.data(), q.data(), 0, (int64_t) nr*E, nc, nullptr); ggml_backend_tensor_set(ex, q.data(), 0, q.size());
        std::vector<float> xv((size_t) nc*ku*nt); for (auto & v : xv) v = N(g); ggml_backend_tensor_set(x, xv.data(), 0, xv.size()*4);
        std::vector<int32_t> iv(K*nt); for (int t = 0; t < nt; t++) for (int k = 0; k < K; k++) iv[t*K+k] = share && k < 6 ? k*3 : 20 + t*K + k; ggml_backend_tensor_set(id, iv.data(), 0, iv.size()*4); // 6 of 10 experts shared
        ggml_cgraph * gf = ggml_new_graph_custom(c, 1024, false); ggml_tensor * dep = nullptr, * o = nullptr;
        for (int i = 0; i < R; i++) { ggml_tensor * in = dep ? ggml_add(c, x, ggml_scale(c, ggml_view_1d(c, dep, 1, 0), 1e-20f)) : x; o = ggml_mul_mat_id(c, ex, in, id); dep = o; } ggml_build_forward_expand(gf, o);
        auto ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b)); ggml_gallocr_alloc_graph(ga, gf); for (int i = 0; i < 3; i++) ggml_backend_graph_compute(b, gf); double s = 0; for (int i = 0; i < 10; i++) { auto t = std::chrono::steady_clock::now(); ggml_backend_graph_compute(b, gf); s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
        std::vector<float> r(ggml_nelements(o)); ggml_backend_tensor_get(o, r.data(), 0, r.size()*4); double h = 0; for (size_t i = 0; i < r.size(); i++) h += r[i]*std::sin(0.37*i); double err = 0, nrm = 0; std::vector<float> de((size_t) nc*nr); // exact check of the last pair
        const int e = iv.back(); ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float(q.data() + ex->nb[2]*e, de.data(), (int64_t) nc*nr); const float * xx = xv.data() + (size_t) nc*((ku == 1 ? 0 : K - 1) + (size_t) ku*(nt - 1)); for (int i = 0; i < nr; i++) { double a = 0; for (int j = 0; j < nc; j++) a += (double) de[(size_t) i*nc+j]*xx[j]; const double z = r[r.size() - nr + i]; err += (z - a)*(z - a); nrm += a*a; }
        printf("%dx%d tokens %d %s: %4.0f us  checksum %.5f  error vs CPU %.1e\n", nc, nr, nt, share ? "shared " : "unique ", s/10/R*1e6, h, std::sqrt(err/nrm)); ggml_gallocr_free(ga); ggml_backend_buffer_free(bw); ggml_free(c); ggml_free(w);
    }
}
