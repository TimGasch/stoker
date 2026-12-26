#define _CRT_SECURE_NO_WARNINGS
// rxppl: perplexity on the second half of every chunk, and KL divergence, top-1 agreement against logits saved by llama-perplexity
// (--save-all-logits). Same tokens, same positions as there.   rxppl MODEL BASEFILE [MAXCHUNKS]
// The first half of a chunk goes through prefill, the second in passes of 8. Settings as in rxrun (environment).
#include "lm.hpp"
#include "vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
using namespace rx;
int main(int argc, char** argv) {
    if (argc < 3) { std::puts("usage: rxppl MODEL BASEFILE [MAXCHUNKS]"); return 2; }
    try {
        std::ifstream f(argv[2], std::ios::binary); char m[8]; uint32_t nc; int nv, n; f.read(m, 8); f.read(reinterpret_cast<char*>(&nc), 4); f.read(reinterpret_cast<char*>(&nv), 4); f.read(reinterpret_cast<char*>(&n), 4);
        if (!f || std::memcmp(m, "_logits_", 8)) throw std::runtime_error("not a logits file"); std::vector<int32_t> tok(size_t(nc) * size_t(n)); f.read(reinterpret_cast<char*>(tok.data()), std::streamsize(tok.size() * 4));
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders"); const auto env = [](const char* k) { const char* v = std::getenv(k); return std::string(v ? v : ""); };
        auto mp = load_model(d, ModelOpts{argv[1], env("RX_MTP"), (nc + 256) / 256 * 256, atof(env("RX_EXPERT_VRAM").c_str()), env("RX_EXPERT_USAGE"), env("RX_KV") == "4" ? 4u : 16u, env("RX_KV_RAM") == "1"}); LM& M = *mp; if (int(M.vocab) != nv) throw std::runtime_error("vocabulary differs");
        const uint32_t first = nc / 2, cnt = nc - 1 - first; const size_t row = size_t(2 * ((nv + 1) / 2) + 4); std::vector<uint16_t> base(row * 8); if (argc > 3) n = std::min(n, atoi(argv[3]));
        double nll = 0, bnll = 0, kl = 0, kl2 = 0; uint64_t same = 0, N = 0; const bool small = !env("RX_PPL_SMALL").empty();
        for (int c = 0; c < n; c++) {
            const int32_t* t = tok.data() + size_t(c) * nc; M.reset(); if (small) for (uint32_t i = 0; i < first; i += 8) M.eval(t + i, 8); else M.prefill(t, first);
            for (uint32_t i = first; i < first + cnt;) {
                const uint32_t b = LM::batch(first + cnt - i); f.read(reinterpret_cast<char*>(base.data()), std::streamsize(row * b * 2)); if (!f) throw std::runtime_error("logits file too short"); M.eval(t + i, b, true); struct R { double a, b, k; bool s; int am, bm; double pa, pb; } r[8]; std::vector<std::thread> th;
                for (uint32_t j = 0; j < b; j++) th.emplace_back([&, j] {
                    const float* l = M.logits() + size_t(j) * M.vocab; const uint16_t* q = base.data() + row * j; float s, mn; std::memcpy(&s, q, 4); std::memcpy(&mn, q + 2, 4); q += 4; float mx = l[0]; int am = 0, bm = 0; for (int v = 1; v < nv; v++) { if (l[v] > mx) { mx = l[v]; am = v; } if (q[v] > q[bm]) bm = v; }
                    double z = 0; for (int v = 0; v < nv; v++) z += std::exp(l[v] - mx); const double lz = std::log(z); double k = 0; for (int v = 0; v < nv; v++) { const double lb = double(s) * q[v] + mn; if (lb > -16) k += std::exp(lb) * (lb - (l[v] - mx - lz)); } const int next = t[i + j + 1]; r[j] = {-(l[next] - mx - lz), -(double(s) * q[next] + mn), k, am == bm, am, bm, std::exp(-lz), std::exp(double(s) * q[bm] + mn)}; });
                for (auto& x : th) x.join(); for (uint32_t j = 0; j < b; j++) { nll += r[j].a; bnll += r[j].b; kl += r[j].k; kl2 += r[j].k * r[j].k; same += r[j].s; N++; if (r[j].k > 0.1) std::printf("  outlier: chunk %d position %u (pass offset %u of %u) KL %.4f  top here %d p=%.4f  top there %d p=%.4f  next %d: %.3f / %.3f nats\n", c + 1, i + j, j, b, r[j].k, r[j].am, r[j].pa, r[j].bm, r[j].pb, t[i + j + 1], r[j].a, r[j].b); } i += b;
            }
            const double mk = kl / double(N); std::printf("chunk %d: PPL %.4f (base %.4f)  KL %.5f +- %.5f  same top token %.2f %%  tokens %llu\n", c + 1, std::exp(nll / double(N)), std::exp(bnll / double(N)), mk, std::sqrt(std::max(0.0, kl2 / double(N) - mk * mk) / double(N)), 100.0 * double(same) / double(N), (unsigned long long)N); std::fflush(stdout);
        }
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
