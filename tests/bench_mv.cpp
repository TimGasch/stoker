// Speed of the single-token kernels by format and shape (SYNTHETIC random weights, 40 distinct matrices, dispatches separated by barriers as in the model).
#include "ops.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
using namespace rx;
int main(int argc, char** argv) { (void)argc; (void)argv;
    std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders"); { Ops o(d); std::mt19937 r(5); constexpr uint32_t M = 40; const struct { uint32_t t; const char* n; } F[] = {{G_Q4_K, "Q4_K"}, {G_Q5_K, "Q5_K"}, {G_Q6_K, "Q6_K"}, {G_Q8_0, "Q8_0"}, {G_IQ4_XS, "IQ4_XS"}, {G_IQ3_S, "IQ3_S"}, {G_IQ3_XXS, "IQ3_XXS"}, {G_Q3_K, "Q3_K"}, {G_Q2_K, "Q2_K"}, {G_IQ2_S, "IQ2_S"}, {G_IQ2_XS, "IQ2_XS"}, {G_IQ2_XXS, "IQ2_XXS"}, {G_IQ1_S, "IQ1_S"}, {G_IQ4_NL, "IQ4_NL"}};
        const uint32_t S[][2] = {{3072, 768}, {3072, 1536}, {768, 3072}, {3072, 3072}, {4096, 3072}, {8192, 5120}}; Buffer xb = d.alloc(1 << 16, Mem::Device), xs = d.alloc(1 << 14, Mem::Device), y = d.alloc(1 << 18, Mem::Device); d.begin(); d.fill(xb, 0x01020304); d.fill(xs, 0x3f000000); d.submit();
        for (auto& f : F) for (auto& s : S) {
            std::vector<uint8_t> w(row_bytes(f.t, s[1]) * s[0]); for (auto& b : w) b = uint8_t(r() % 60); Tensor t; t.name = "synthetic"; t.type = f.t; t.ne = {s[1], s[0]}; t.data = w.data(); uint64_t bytes = 0; std::vector<Mat> m; for (uint32_t i = 0; i < M; i++) m.push_back(o.load(t, bytes));
            std::vector<double> v; for (int k = 0; k < 30; k++) { d.begin(); const uint32_t a = d.stamp(); for (auto& x : m) { o.mul(x, xb, xs, y, 1); d.barrier(); } const uint32_t b = d.stamp(); d.submit(); v.push_back(d.between(a, b)); } std::sort(v.begin(), v.end()); const double q = v[v.size() / 2] / M;
            std::printf("%s %4u x %4u  %6.1f us  %6.1f GB/s\n", f.n, s[0], s[1], q * 1e6, double(bytes) / M / q / 1e9); for (auto& x : m) d.free(x.b);
        }
        // The same kernel twice in a row after other work: is the first pass slower (program code fetched from memory)?
        const auto make = [&](uint32_t f, uint32_t rows, uint32_t cols, uint32_t n) { std::vector<uint8_t> w(row_bytes(f, cols) * rows); for (auto& b : w) b = uint8_t(r() % 60); Tensor t; t.name = "synthetic"; t.type = f; t.ne = {cols, rows}; t.data = w.data(); uint64_t bytes = 0; std::vector<Mat> m; for (uint32_t i = 0; i < n; i++) m.push_back(o.load(t, bytes)); return m; };
        auto big = make(G_Q5_K, 4608, 3072, 32), k4 = make(G_Q4_K, 9216, 3072, 32), a6 = make(G_Q6_K, 3072, 1536, 64), a8 = make(G_Q8_0, 3072, 768, 64);
        for (auto* p : {&a6, &a8}) { std::vector<double> u, v; for (int k = 0; k < 30; k++) { d.begin(); std::vector<uint32_t> st; for (uint32_t i = 0; i < 32; i++) { o.mul(big[i], xb, xs, y, 1); d.barrier(); o.mul(k4[i], xb, xs, y, 1); d.barrier(); st.push_back(d.stamp()); o.mul((*p)[2 * i], xb, xs, y, 1); d.barrier(); st.push_back(d.stamp()); o.mul((*p)[2 * i + 1], xb, xs, y, 1); d.barrier(); st.push_back(d.stamp()); } d.submit(); double x = 0, z = 0; for (uint32_t i = 0; i < 32; i++) { x += d.between(st[3 * i], st[3 * i + 1]); z += d.between(st[3 * i + 1], st[3 * i + 2]); } u.push_back(x / 32); v.push_back(z / 32); }
            std::sort(u.begin(), u.end()); std::sort(v.begin(), v.end()); std::printf("%s after other kernels: first %.1f us, again %.1f us\n", p == &a6 ? "Q6_K 3072 x 1536" : "Q8_0 3072 x 768", u[15] * 1e6, v[15] * 1e6); }
        for (auto* p : {&big, &k4, &a6, &a8}) for (auto& x : *p) d.free(x.b);
        for (Buffer* b : {&xb, &xs, &y}) d.free(*b); }
}
