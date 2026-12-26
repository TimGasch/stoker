// GPU test of the exact top-512 block selection against a CPU sort: random scores, many ties, many zeros. Exit code 0 = passed.
#include "vk.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
using namespace rx;
int main(int, char** argv) {
    int bad = 0;
    try {
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders"); std::mt19937 g(3); const uint32_t T = 4;
        for (uint32_t nb : {600u, 5000u, 40000u, 262144u}) for (int kind = 0; kind < 3; kind++) {
            const uint32_t cap = nb + 7; std::vector<float> s(size_t(cap) * T); for (auto& x : s) { const float u = float(g() % 1000003) / 1000003.f; x = kind == 0 ? u * 30.f : kind == 1 ? float(g() % 50) : g() % 400 ? 0.f : u; }
            Buffer sc = d.alloc(s.size() * 4, Mem::Device), hi = d.alloc(T * 32768, Mem::Device), st = d.alloc(256, Mem::Device), cn = d.alloc(256, Mem::HostRead), li = d.alloc(T * 2048, Mem::HostRead), ct = d.alloc(256, Mem::DeviceMapped); d.upload(sc, s.data(), s.size() * 4);
            static_cast<uint32_t*>(ct.map)[0] = nb * 4 - T; static_cast<uint32_t*>(ct.map)[1] = 0; struct { uint32_t blocks, t0; } p{cap, 0}; const uint32_t bud = 512; d.begin(); d.fill(hi, 0); d.fill(cn, 0); d.barrier(); std::vector<Kernel> ks;
            const auto k = [&](const char* n, uint32_t b, uint32_t push, std::vector<uint32_t> c, uint32_t sg) -> Kernel& { ks.push_back(d.kernel(n, {b, push, c, sg})); return ks.back(); }; ks.reserve(16); const uint32_t a = d.stamp();
            for (uint32_t q = 0; q < 3; q++) { d.dispatch(k("qsa_hist", 4, 8, {q}, 0), {{&sc}, {&hi}, {&st}, {&ct}}, &p, (nb + 16383) / 16384, T); d.barrier(); d.dispatch(k("qsa_find", 2, 4, {q}, 64), {{&hi}, {&st}}, &bud, 1, T); d.barrier(); }
            const uint32_t words = cap / 32 + 1; Buffer mp = d.alloc(T * 2 * words * 4, Mem::Device); d.fill(mp, 0); d.barrier(); struct { uint32_t b, t0, w; } p2{cap, 0, words}; d.dispatch(k("qsa_pick", 4, 12, {}, 0), {{&sc}, {&st}, {&mp}, {&ct}}, &p2, (nb + 255) / 256, T); d.barrier(); struct { uint32_t w, t0, u; } p3{words, 0, (nb + 31) / 32}; d.dispatch(k("qsa_list", 3, 12, {}, 0), {{&mp}, {&li}, {&st}}, &p3, 1, T); const uint32_t b = d.stamp(); d.submit();
            bool ok = true; for (uint32_t t = 0; t < T; t++) {
                const uint32_t n = (nb * 4 - T + t + 1) / 4; std::vector<float> v(s.begin() + t * cap, s.begin() + t * cap + n), o = v; std::nth_element(o.begin(), o.begin() + 511, o.end(), std::greater<float>()); const float th = o[511];
                const uint32_t* L = static_cast<uint32_t*>(li.map) + t * 512; std::set<uint32_t> u(L, L + 512); size_t above = 0, in = 0; for (uint32_t i = 0; i < n; i++) if (v[i] > th) above++; for (auto i : u) { ok &= i < n && v[i] >= th; if (i < n && v[i] > th) in++; }
                std::vector<uint32_t> want; size_t left = 512 - above; for (uint32_t i = 0; i < n; i++) if (v[i] > th || (v[i] == th && left && left--)) want.push_back(i); ok &= u.size() == 512 && in == above && std::equal(want.begin(), want.end(), L, L + 512);
            }
            bad += !ok; std::printf("%s %6u blocks, %s  %.1f us for %u tokens\n", ok ? "ok  " : "FAIL", nb, kind == 0 ? "random" : kind == 1 ? "many ties" : "mostly zero", d.between(a, b) * 1e6, T); for (auto& x : ks) d.free(x); for (Buffer* x : {&sc, &hi, &st, &cn, &li, &ct, &mp}) d.free(*x);
        }
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    std::printf("failed: %d\n", bad); return bad ? 1 : 0;
}
