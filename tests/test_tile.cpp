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
    {
        constexpr size_t rows = 64, cols = 640, padded = 768;
        std::vector<uint8_t> raw((rows + 1) * row_bytes(G_Q5_0, cols));
        std::vector<uint8_t> ref(rows * row_bytes(G_Q8_0, padded), 0);
        for (auto& v : raw) v = uint8_t(g());
        bool ok = true;
        for (size_t r = 0; r < rows; ++r) {
            auto* s = raw.data() + (r + 1) * row_bytes(G_Q5_0, cols);
            auto* out = ref.data() + r * row_bytes(G_Q8_0, padded);
            for (size_t j = 0; j < cols / 32; ++j) {
                s[22*j] = 0; s[22*j+1] = 0x3c;
                out[34*j+1] = 0x3c;
                float v[32];
                dequant_row(G_Q5_0, s + 22*j, v, 32);
                for (int i = 0; i < 32; ++i) {
                    ok &= v[i] >= -16 && v[i] <= 15;
                    out[34*j+2+i] = uint8_t(int(v[i]));
                }
            }
        }
        std::vector<uint32_t> a(ref.size()/4), b(a.size());
        tile_pack_wide(G_Q5_0, raw.data(), 1, rows, cols, a.data());
        tile_pack(G_Q8_0, ref.data(), 0, rows, padded, b.data());
        check(ok && a == b, "Q5_0 shared expert widening and padding");
    }
    for (uint64_t cols : {512u, 2048u}) for (uint64_t rows : {13u, 64u}) {
        const auto stride = row_bytes(G_NVFP4, cols);
        std::vector<uint8_t> raw((rows + 1) * stride);
        for (auto& x : raw) x = uint8_t(g());
        std::vector<uint32_t> packed(64 * stride / 4, ~0u);
        tile_pack(G_NVFP4, raw.data(), 1, rows, cols, packed.data());
        std::vector<uint8_t> ref(64 * stride, 0);
        for (uint64_t r = 0; r < rows; ++r) for (uint64_t block = 0; block < cols / 64; ++block) {
            const auto* src = raw.data() + (1 + r) * stride + block * 36;
            auto* dst = ref.data() + block / 4 * 144 * 64 + r * 16;
            std::memcpy(dst + block % 4 * 4, src, 4);
            for (int i = 0; i < 64; ++i) {
                const int code = (src[4 + i / 16 * 8 + i % 8] >> (i / 8 % 2 * 4)) & 15;
                dst[(1 + block % 4 * 2 + i / 32) * 64 * 16 + i % 32 / 2] |= uint8_t(code << (i % 2 * 4));
            }
        }
        check(std::memcmp(packed.data(), ref.data(), ref.size()) == 0, "NVFP4 scales, codes and tail");
    }
    return bad ? 1 : 0;
}
