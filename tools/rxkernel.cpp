#define _CRT_SECURE_NO_WARNINGS
// rxkernel: correctness and speed of single kernels against a double-precision CPU reference.
//   rxkernel mv ROWS COLS COPIES                       synthetic Q4_K matrix (random bits, labelled SYNTHETIC)
//   rxkernel mvfile ROWS COLS COPIES model.gguf tensor   real Q4_K tensor (ROWS/COLS ignored)
// COPIES distinct matrices are walked through in turn so that the working set exceeds the 64 MB Infinity Cache.
#include "gguf.hpp"
#include "tile.hpp"
#include "vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
using namespace rx;
struct Timing { double med, best, wall; };
// Runs submits of at most ~10 ms until 80 ms are spent (the first half only warms up the clocks), returns the median per pass.
template <class F> static Timing timed(Device& d, F pass) {
    uint32_t n = 1; double t = 0;
    for (;;) { d.begin(); uint32_t a = d.stamp(); for (uint32_t i = 0; i < n; i++) pass(); uint32_t b = d.stamp(); d.submit(); t = d.between(a, b); if (t > 4e-3 || n >= 64) break; n *= 2; }
    std::vector<double> v; double spent = 0, wall = 0; uint32_t k = 0;
    while (spent < 0.08) { d.begin(); uint32_t a = d.stamp(); for (uint32_t i = 0; i < n; i++) pass(); uint32_t b = d.stamp(); double w = d.submit(); t = d.between(a, b); spent += w; if (spent > 0.04) { v.push_back(t / n); wall += w / n; k++; } }
    if (v.empty()) { v.push_back(t / n); wall = t / n; k = 1; }
    std::sort(v.begin(), v.end()); return {v[v.size() / 2], v[0], wall / k};
}
int main(int argc, char** argv) {
    if (argc < 5) { std::puts("usage: rxkernel mv|mvfile ROWS COLS COPIES [model tensor]"); return 2; }
    std::string mode = argv[1]; uint64_t R = strtoull(argv[2], 0, 10), K = strtoull(argv[3], 0, 10); uint32_t copies = uint32_t(atoi(argv[4]));
    try {
        std::mt19937_64 g(1); std::normal_distribution<float> nd;
        std::vector<uint8_t> src; std::unique_ptr<Gguf> f; const uint8_t* w = nullptr;
        if (mode == "mvfile") { f = std::make_unique<Gguf>(argv[5]); auto& t = f->get(argv[6]); if (t.type != G_Q4_K) throw std::runtime_error("tensor is not Q4_K"); K = t.ne[0]; R = t.ne[1]; w = t.data; std::printf("REAL tensor %s\n", argv[6]); }
        else {
            src.resize(size_t(R * K / 256 * 144)); for (size_t i = 0; i + 8 <= src.size(); i += 8) { uint64_t v = g(); std::memcpy(&src[i], &v, 8); }
            for (size_t i = 0; i < src.size(); i += 144) { uint16_t d = f32_to_f16(1e-3f * (1 + float(g() % 100) / 100)), m = f32_to_f16(7e-3f * (1 + float(g() % 100) / 100)); std::memcpy(&src[i], &d, 2); std::memcpy(&src[i + 2], &m, 2); }
            w = src.data(); std::puts("SYNTHETIC random Q4_K matrix");
        }
        std::vector<uint32_t> packed(k4t64_bytes(R, K) / 4); k4t64_pack(w, R, K, packed.data());
        std::vector<float> a(K), b(K); uint64_t rb = row_bytes(G_Q4_K, K);
        for (uint64_t r = 0; r < R; r += std::max<uint64_t>(1, R / 97)) { dequant_row(G_Q4_K, w + r * rb, a.data(), K); k4t64_unpack_row(packed.data(), r, K, b.data()); if (std::memcmp(a.data(), b.data(), K * 4)) throw std::runtime_error("repack is not lossless"); }
        std::puts("repack: bit-identical weights on all sampled rows");
        const uint32_t CM = std::getenv("RX_WG") ? 512 : 192; std::vector<float> x(K * CM); for (auto& v : x) v = nd(g); for (uint64_t i = 0; i < x.size(); i += 131) x[i] *= 30;   // outliers as in real activations
        std::vector<uint64_t> rows; for (uint64_t r = 0; r < R; r += std::max<uint64_t>(1, R / 200)) rows.push_back(r); rows.push_back(R - 1); if (CM > 200) for (size_t i = 0; i < rows.size(); i++) if (i % 8) rows[i] = ~0ull; std::erase(rows, ~0ull);
        std::vector<double> ref; for (uint32_t c = 0; c < CM; c++) for (auto r : rows) { dequant_row(G_Q4_K, w + r * rb, a.data(), K); double s = 0; for (uint64_t i = 0; i < K; i++) s += double(a[i]) * x[c * K + i]; ref.push_back(s); }

        Device d("build/shaders"); std::printf("%s | %s | %llu x %llu, %.1f MB per matrix, %u copies, budget %.1f GB\n", d.name.c_str(), d.driver.c_str(), (unsigned long long)R, (unsigned long long)K, packed.size() * 4 / 1e6, copies, d.vram_budget() / 1e9);
        std::vector<Buffer> W; for (uint32_t i = 0; i < copies; i++) { W.push_back(d.alloc(packed.size() * 4, Mem::Device)); d.upload(W[i], packed.data(), packed.size() * 4); }
        Buffer X = d.alloc(x.size() * 4, Mem::Device), XB = d.alloc(x.size() * 2, Mem::Device), XS = d.alloc(x.size() / 32 * 8, Mem::Device), Y = d.alloc(R * CM * 4, Mem::Device); d.upload(X, x.data(), x.size() * 4);
        std::vector<float> y(R * CM);
        if (!std::getenv("RX_ONLY_MM")) for (uint32_t hi8 : {0u, 1u}) {
            Kernel kq = d.kernel("quant_x", {3, 4, {hi8}, 64}); uint32_t nb = uint32_t(x.size() / 32);
            d.begin(); d.dispatch(kq, {{&X}, {&XB}, {&XS}}, &nb, (nb + 63) / 64); d.submit();
            for (uint32_t split : {2u, 4u, 8u}) for (uint32_t C : {1u, 2u, 3u, 4u, 6u, 8u}) {
                if (split > K / 256) continue;
                Kernel k = d.kernel("mv_k4_c" + std::to_string(C), {4, 16, {split, hi8, 64 * split}, 64});
                struct { uint32_t rows, sb, xs, ys; } pc{uint32_t(R), uint32_t(K / 256), uint32_t(K / 32), uint32_t(R)};
                uint32_t wg = uint32_t((R + 63) / 64);                 Timing t = timed(d, [&] { for (auto& m : W) { d.dispatch(k, {{&m}, {&XB}, {&XS}, {&Y}}, &pc, wg); d.barrier(); } });
                d.download(Y, y.data(), y.size() * 4); double err = 0, nrm = 0;
                for (uint32_t c = 0; c < C; c++) for (size_t i = 0; i < rows.size(); i++) { double v = y[c * R + rows[i]] - ref[c * rows.size() + i]; err += v * v; nrm += ref[c * rows.size() + i] * ref[c * rows.size() + i]; }
                std::printf("act%-2u split%u cols%u  median %7.1f us  best %7.1f  wall %7.1f  %6.1f GB/s weights  rel.err %.2e\n", hi8 ? 8 : 16, split, C, t.med / copies * 1e6, t.best / copies * 1e6, t.wall / copies * 1e6, packed.size() * 4 / t.med * copies / 1e9, std::sqrt(err / nrm)); std::fflush(stdout);
                d.free(k);
            }
            d.free(kq);
        }
        // matrix-matrix path
        Buffer XF = d.alloc(x.size() * 2, Mem::Device); const uint64_t RP = (R + 63) / 64 * 64; Buffer YM = d.alloc(RP * CM * 4, Mem::Device);
        { Kernel kf = d.kernel("to_f16", {2, 4, {}, 64}); uint32_t ng = uint32_t(x.size() / 8); d.begin(); d.dispatch(kf, {{&X}, {&XF}}, &ng, (ng + 255) / 256); d.submit(); d.free(kf); }
        std::vector<float> ym(RP * CM);
        if (std::getenv("RX_WG")) for (uint32_t NT : {1u, 2u}) for (uint32_t cols = 128 * NT; cols <= CM; cols *= 2) {   // prefill kernel: shared expansion
            Kernel k = d.kernel("mm_wg_k4_n" + std::to_string(NT), {3, 12, {}, 32}); struct { uint32_t rows, sb, cols; } pc{uint32_t(RP), uint32_t(K / 256), cols};
            Timing t = timed(d, [&] { for (auto& m : W) { d.dispatch(k, {{&m}, {&XF}, {&YM}}, &pc, uint32_t(RP / 64), cols / (128 * NT)); d.barrier(); } });
            d.download(YM, ym.data(), RP * cols * 4); double err = 0, nrm = 0;
            for (uint32_t c = 0; c < cols; c++) for (size_t i = 0; i < rows.size(); i++) { double v = ym[c * RP + rows[i]] - ref[c * rows.size() + i]; err += v * v; nrm += ref[c * rows.size() + i] * ref[c * rows.size() + i]; }
            std::printf("mm shared n%u cols%-3u median %7.1f us  best %7.1f  wall %7.1f  %5.1f Tops/s  rel.err %.2e\n", NT, cols, t.med / copies * 1e6, t.best / copies * 1e6, t.wall / copies * 1e6, 2.0 * double(R * K) * cols / t.med * copies / 1e12, std::sqrt(err / nrm)); std::fflush(stdout); d.free(k);
        }
        if (!std::getenv("RX_WG")) for (uint32_t sg : {32u, 64u}) for (uint32_t NT : {1u, 2u, 3u, 4u}) for (uint32_t split : {1u, 2u, 4u, 8u}) for (uint32_t cols = 16 * NT; cols <= CM; cols = cols * 4) {
            if ((sg == 64 && NT == 1) || split * NT * 4096 > 32768 || split > K / 256) continue;
            Kernel k = d.kernel("mm_k4_n" + std::to_string(NT), {3, 12, {split, sg * split}, sg});
            struct { uint32_t rows, sb, cols; } pc{uint32_t(RP), uint32_t(K / 256), cols};
            Timing t = timed(d, [&] { for (auto& m : W) { d.dispatch(k, {{&m}, {&XF}, {&YM}}, &pc, uint32_t(RP / 64), cols / (16 * NT)); d.barrier(); } });
            d.download(YM, ym.data(), RP * cols * 4); double err = 0, nrm = 0;
            for (uint32_t c = 0; c < cols; c++) for (size_t i = 0; i < rows.size(); i++) { double v = ym[c * RP + rows[i]] - ref[c * rows.size() + i]; err += v * v; nrm += ref[c * rows.size() + i] * ref[c * rows.size() + i]; }
            std::printf("mm f16 wave%u tile64x%-2u split%u cols%-3u median %7.1f us  best %7.1f  wall %7.1f  %6.1f GB/s weights  %5.1f Tops/s  rel.err %.2e\n", sg, 16 * NT, split, cols, t.med / copies * 1e6, t.best / copies * 1e6, t.wall / copies * 1e6, packed.size() * 4 / t.med * copies / 1e9, 2.0 * double(R * K) * cols / t.med * copies / 1e12, std::sqrt(err / nrm)); std::fflush(stdout);
            d.free(k);
        }
        d.free(XF); d.free(YM);
        for (auto& m : W) d.free(m); d.free(X); d.free(XB); d.free(XS); d.free(Y);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
