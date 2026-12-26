// CPU tests without a GPU: tile packing is lossless, reference dequantisation is self-consistent. Exit code 0 = passed.
#include "gguf.hpp"
#include "tile.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace rx;
static int bad = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; }
int main() {
    std::mt19937 g(7); const uint64_t R = 130, K = 768;    // rows not a multiple of the tile
    {
        std::vector<uint8_t> q(R * K / 256 * 144); for (auto& b : q) b = uint8_t(g());
        for (size_t i = 0; i < q.size(); i += 144) { uint16_t d = f32_to_f16(0.001f + float(g() % 1000) * 1e-5f), m = f32_to_f16(0.002f + float(g() % 1000) * 1e-5f); std::memcpy(&q[i], &d, 2); std::memcpy(&q[i + 2], &m, 2); }
        std::vector<uint32_t> t(k4t64_bytes(R, K) / 4); k4t64_pack(q.data(), R, K, t.data());
        std::vector<float> a(K), b(K); bool ok = true; for (uint64_t r = 0; r < R; r++) { dequant_row(G_Q4_K, &q[r * K / 256 * 144], a.data(), K); k4t64_unpack_row(t.data(), r, K, b.data()); ok &= !std::memcmp(a.data(), b.data(), K * 4); }
        check(ok, "K4T64 keeps every weight bit-identical");
    }
    {
        std::vector<uint8_t> q(R * K / 256 * 210); for (auto& b : q) b = uint8_t(g()); for (size_t i = 208; i < q.size(); i += 210) { uint16_t d = f32_to_f16(0.001f + float(g() % 1000) * 1e-5f); std::memcpy(&q[i], &d, 2); }
        const uint64_t L = 13 * 64 + 16; std::vector<uint32_t> t(k6t64_bytes(64, K) / 4); std::vector<float> a(K); bool ok = true;
        for (uint64_t r0 = 0; r0 < R; r0 += 64) {
            const uint64_t n = std::min<uint64_t>(64, R - r0); k6t64_pack(q.data(), r0, n, K, t.data());
            for (uint64_t r = 0; r < n; r++) {              // decode exactly as mv_k6.comp does
                dequant_row(G_Q6_K, &q[(r0 + r) * K / 256 * 210], a.data(), K);
                for (uint64_t w = 0; w < K; w++) {
                    const uint32_t* s = &t[w / 256 * L * 4]; const uint64_t j = w % 256 / 32, i = w % 32, k = i & 3, grp = i / 4;
                    const uint32_t lo = s[(1 + j / 2 * 3 + (j & 1)) * 256 + r * 4 + grp / 2] >> (8 * k + 4 * (grp & 1)) & 15, hi = s[(3 + j / 2 * 3) * 256 + r * 4 + (j & 1) * 2 + grp / 4] >> (8 * k + 2 * (grp & 3)) & 3;
                    const int v = int8_t(uint8_t(lo << 2 | hi << 6)) / 4, sc = int8_t(s[r * 4 + w % 256 / 64] >> (8 * (w % 64 / 16)));
                    ok &= f16_to_f32(uint16_t(s[13 * 256 + r])) * float(sc) * float(v) == a[w];
                }
            }
        }
        check(ok, "K6T64 keeps every weight bit-identical");
    }
    check(f32_to_f16(f16_to_f32(0x3555)) == 0x3555 && f16_to_f32(0x3c00) == 1.0f, "half float conversion");
    return bad ? 1 : 0;
}
