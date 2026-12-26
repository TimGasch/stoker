#define _CRT_SECURE_NO_WARNINGS
// rxrun: greedy generation from token ids, for correctness checks and speed.
//   rxrun MODEL CTX NGEN BATCH DRAFTS < token ids (one prompt per line)      BATCH > 8: prefill in blocks of up to 512
//   DRAFTS = 0: plain decoding, 1 2 3 5 7: speculation with the model's MTP head
#include "lm.hpp"
#include "vk.hpp"
#include <fstream>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <sstream>
using namespace rx;
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
int main(int argc, char** argv) {
    if (argc < 6) { std::puts("usage: rxrun MODEL CTX NGEN BATCH DRAFTS < ids"); return 2; }
    try {
        std::vector<std::vector<int32_t>> P; for (std::string l; std::getline(std::cin, l);) { std::istringstream is(l); std::vector<int32_t> v; for (int32_t x; is >> x;) v.push_back(x); if (!v.empty()) P.push_back(v); } if (P.empty()) throw std::runtime_error("no prompt tokens");
        const uint32_t gen = uint32_t(atoi(argv[3])), B = uint32_t(atoi(argv[4])), nd = uint32_t(atoi(argv[5]));
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders"); const auto env = [](const char* k) { const char* v = std::getenv(k); return std::string(v ? v : ""); };
        auto mp = load_model(d, ModelOpts{argv[1], env("RX_MTP"), uint32_t(atoi(argv[2])), atof(env("RX_EXPERT_VRAM").c_str()), env("RX_EXPERT_USAGE"), env("RX_KV") == "4" ? 4u : 16u, env("RX_KV_RAM") == "1", uint32_t(atoi(env("RX_PASS").c_str()))}); LM& m = *mp;
        std::fprintf(stderr, "loaded in %.1f s, weights %.3f GB, state %.1f MB, allocated %.3f GB, system RAM %.3f GB\n", m.stats.load_s, m.stats.weight_bytes / 1e9, m.stats.state_bytes / 1e6, d.allocated() / 1e9, m.stats.host_bytes / 1e9);
        // Pipelines compile on first use; run every needed batch size once so that this is not timed.
        { std::vector<int32_t> w(8, P[0][0]); for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) if (k <= B || k <= nd + 1) m.eval(w.data(), k); std::vector<int32_t> o; if (nd) m.speculate(P[0][0], nd, o); if (B > 8) { std::vector<int32_t> x(200, P[0][0]); m.reset(); m.prefill(x.data(), 200); } }
        for (auto& t : P) {
        m.reset();
        const double t0 = now(); uint32_t last = 0;
        m.profile = std::getenv("RX_PROFILE_PP") != nullptr; m.prof.clear();
        // RX_STATE_IN: continue from a state file if its tokens start the prompt. RX_STATE_OUT with RX_STOP_AT=N: stop after N prompt tokens and store.
        size_t have = 0; if (const std::string p = env("RX_STATE_IN"); !p.empty()) { const double a = now(); m.load(p); have = m.tokens().size(); if (have >= t.size() || !std::equal(m.tokens().begin(), m.tokens().end(), t.begin())) throw std::runtime_error("state file does not match the prompt"); std::fprintf(stderr, "state with %zu tokens loaded in %.2f s\n", have, now() - a); }
        if (const std::string p = env("RX_STATE_OUT"); !p.empty()) { const size_t stop = std::min<size_t>(t.size() - 1, size_t(atoll(env("RX_STOP_AT").c_str()))); const double a = now(); m.prefill(t.data() + have, uint32_t(stop - have)); const double b = now(); m.store(p); std::fprintf(stderr, "prefilled %zu -> %zu tokens in %.1f s (%.1f t/s), state stored in %.2f s\n", have, stop, b - a, double(stop - have) / (b - a), now() - b); have = stop; if (stop < t.size() - 1) continue; }
        if (B > 8) m.prefill(t.data() + have, uint32_t(t.size() - have)); else for (size_t i = 0; i < t.size();) { const uint32_t n = LM::batch(uint32_t(std::min<size_t>(B, t.size() - i))); m.eval(&t[i], n, i + n == t.size()); i += n; last = n - 1; }
        const double tp = now() - t0; const float* l = m.logits() + size_t(last) * m.vocab;
        if (m.profile) { double a = 0; for (auto& e : m.prof) a += e.second.first; for (auto& e : m.prof) std::fprintf(stderr, "  pp %-14s %8.2f ms  %4.1f %%\n", e.first.c_str(), e.second.first * 1e3, 100 * e.second.first / a); }
        std::vector<int32_t> ix(m.vocab); std::iota(ix.begin(), ix.end(), 0); std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int a, int b) { return l[a] > l[b]; });
        std::fprintf(stderr, "prompt %zu tokens (%zu from a state file) in %.1f ms, %.1f t/s (batch %u)\ntop5:", t.size(), have, tp * 1e3, double(t.size() - have) / tp, B); for (int i = 0; i < 5; i++) std::fprintf(stderr, " %d:%.3f", ix[i], l[ix[i]]); std::fputs("\n", stderr);
        std::vector<int32_t> out{int32_t(m.argmax()[last])}; std::vector<double> g, w, c; uint64_t steps = 0, acc = 0;
        m.profile = std::getenv("RX_PROFILE") != nullptr; m.prof.clear(); const double t1 = now();
        while (out.size() < gen) {
            const double a = now(); const int32_t next = out.back();
            if (nd) { acc += m.speculate(next, nd, out); steps++; } else { m.eval(&next, 1); out.push_back(int32_t(m.argmax()[0])); steps++; }
            w.push_back(now() - a); g.push_back(m.gpu_s); c.push_back(m.cpu_s);
        }
        const double s = now() - t1; const size_t n = out.size() - 1;
        for (auto v : out) std::printf("%d ", v); std::puts("");
        std::fprintf(stderr, "decode %zu tokens: %.2f t/s, %llu steps, %.2f tokens/step, accepted %.1f %% of drafts, median step %.3f ms = gpu %.3f + cpu %.3f + wait\n", n, n / s, (unsigned long long)steps, double(n) / steps, nd ? 100.0 * acc / (steps * nd) : 0.0, med(w) * 1e3, med(g) * 1e3, med(c) * 1e3);
        if (m.profile) { double a = 0; for (auto& e : m.prof) a += e.second.first; for (auto& e : m.prof) std::fprintf(stderr, "  %-14s %7.3f ms/step  %4.1f %%  %6.1f GB/s\n", e.first.c_str(), e.second.first / steps * 1e3, 100 * e.second.first / a, e.second.second / e.second.first / 1e9); }
        if (std::getenv("RX_CK")) {
            std::vector<int32_t> x(8, out.back()); double one = 0;
            for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) { std::vector<double> v; for (int i = 0; i < 30; i++) { m.eval(x.data(), k); m.pos -= k; v.push_back(m.gpu_s); } const double e = med(v); if (k == 1) one = e; std::fprintf(stderr, "k=%u gpu median %.3f ms  c(k)/c(1) = %.2f\n", k, e * 1e3, e / one); }
        }
        }
        if (const std::string u = env("RX_USAGE_OUT"); !u.empty()) std::ofstream(u) << m.usage();
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
