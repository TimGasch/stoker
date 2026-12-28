#include "tile.hpp"
#include "gguf.hpp"
#include <cstring>
#include <immintrin.h>
#include <vector>
namespace rx {
void k4t64_pack(const uint8_t* src, uint64_t rows, uint64_t cols, uint32_t* dst) {
    const uint64_t sb = cols / 256, rb = sb * 144;
    std::memset(dst, 0, k4t64_bytes(rows, cols));
    for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
        const uint8_t* s = src + r * rb + b * 144; const uint8_t* c = s + 4; const uint8_t* q = s + 16;
        uint32_t* line = dst + ((r / TILE * sb + b) * 9 * TILE + r % TILE) * 4;
        uint32_t sc[8], m[8];
        for (int j = 0; j < 8; j++) { sc[j] = j < 4 ? c[j] & 63u : (c[j + 4] & 15u) | ((c[j - 4] & 0xc0u) >> 2); m[j] = j < 4 ? c[j + 4] & 63u : uint32_t(c[j + 4] >> 4) | ((c[j] & 0xc0u) >> 2); }
        std::memcpy(line, s, 4);
        for (int f = 0; f < 2; f++) {   // half f: scales and mins of blocks 4f..4f+3 as one 48-bit string
            uint64_t v = 0; for (int j = 0; j < 4; j++) v |= uint64_t(sc[4 * f + j]) << (6 * j) | uint64_t(m[4 * f + j]) << (24 + 6 * j);
            line[1 + f] = uint32_t(v); line[3] |= uint32_t(v >> 32) << (16 * f);
        }
        for (int j = 0; j < 8; j++) {
            uint32_t* o = line + size_t(j + 1) * TILE * 4;
            for (int w = 0; w < 4; w++) { uint32_t x = 0; for (int k = 0; k < 4; k++) { auto code = [&](int i) { return uint32_t(q[j / 2 * 32 + i] >> (j & 1 ? 4 : 0)) & 15u; }; x |= (code(8 * w + k) | code(8 * w + 4 + k) << 4) << (8 * k); } o[w] = x; }
        }
    }
}
void k4t64_unpack_row(const uint32_t* t, uint64_t r, uint64_t cols, float* y) {
    const uint64_t sb = cols / 256;
    for (uint64_t b = 0; b < sb; b++) {
        const uint32_t* h = t + ((r / TILE * sb + b) * 9 * TILE + r % TILE) * 4;
        float d = f16_to_f32(uint16_t(h[0])), dm = f16_to_f32(uint16_t(h[0] >> 16));
        uint32_t sc[8], m[8];
        for (int j = 0; j < 8; j++) { uint64_t v = h[1 + j / 4] | uint64_t(h[3] >> (16 * (j / 4)) & 0xffff) << 32; sc[j] = uint32_t(v >> (6 * (j & 3))) & 63; m[j] = uint32_t(v >> (24 + 6 * (j & 3))) & 63; }
        for (int j = 0; j < 8; j++) for (int i = 0; i < 32; i++) *y++ = d * float(sc[j]) * float(h[size_t(j + 1) * TILE * 4 + size_t(i / 8)] >> ((i & 3) * 8 + (i & 4)) & 15) - dm * float(m[j]);
    }
}
void k6t64_pack(const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst) {
    const uint64_t sb = cols / 256, L = 13 * 64 + 16;
    std::memset(dst, 0, size_t(sb * L * 16));
    for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
        const uint8_t* s = src + (row0 + r) * sb * 210 + b * 210; uint32_t* t = dst + b * L * 4;
        std::memcpy(t + r * 4, s + 192, 16); uint16_t d; std::memcpy(&d, s + 208, 2); t[13 * 256 + r] = d;
        for (int j = 0; j < 8; j++) {
            uint32_t *lo = t + (1 + size_t(j / 2) * 3 + size_t(j & 1)) * 256 + r * 4, *hi = t + (3 + size_t(j / 2) * 3) * 256 + r * 4 + (j & 1) * 2;
            for (int i = 0; i < 32; i++) {   // GGUF: groups of 128 weights, 4 planes of 32 sharing low-nibble bytes in pairs
                const int h = j / 4, g = j % 4, v = (((s[h * 64 + (g & 1) * 32 + i] >> (g >= 2 ? 4 : 0)) & 15) | ((s[128 + h * 32 + i] >> (2 * g)) & 3) << 4) ^ 32;
                const int k = i & 3, q = i / 4;
                lo[q / 2] |= uint32_t(v & 15) << (8 * k + 4 * (q & 1)); hi[q / 4] |= uint32_t(v >> 4) << (8 * k + 2 * (q & 3));
            }
        }
    }
}
static const TileFmt FMT[] = {{G_Q4_K, "k4", 144}, {G_Q5_K, "k5", 176}, {G_Q6_K, "k6", 212}, {G_Q8_0, "k8", 272}, {G_Q4_0, "k40", 144}, {G_IQ4_XS, "kx", 136}, {G_IQ2_XXS, "cb0", 66}, {G_IQ2_XS, "cb1", 74}, {G_IQ2_S, "cb2", 82}, {G_IQ1_S, "cb3", 50}, {G_IQ3_XXS, "cb4", 98}, {G_IQ3_S, "cb5", 110}, {G_Q3_K, "cb6", 110}, {G_Q2_K, "cb7", 84}, {G_IQ1_M, "cb8", 56}, {G_IQ4_NL, "cb9", 144}, {G_NVFP4, "cb11", 144}, {G_Q1_0, "cb12", 36}, {G_Q2_0, "cb13", 72}};
static uint32_t even(uint32_t n, uint32_t lo, uint32_t hi, uint32_t best) { for (uint32_t s = lo; s <= hi; s++) if ((n + s - 1) / s * s < (n + best - 1) / best * best) best = s; return best; }
uint32_t split_of(uint32_t t, uint32_t n, uint32_t rows) { if (rows >= 12288) return t == G_IQ4_XS ? 4 : n < 4 ? n : 4; if (n < 8) return t == G_IQ4_XS ? 8 : n; return rows == 1 ? even(n, 8, 12, 8) : 8; }   // rows 1: experts; whole matrices gain nothing from an even split (JOURNAL E-078)
uint32_t split_big(uint32_t n) { return n <= 3 ? n : even(n, 3, 6, 4); }
std::string expert_tag(uint32_t t) { return t == G_Q8_0 ? "cb10" : tile_format(t)->tag; }
uint64_t pad_cols(uint64_t c) { return (c + 255) / 256 * 256; }
// Disk-backed Flash Next experts arrive in 64-row tiles. Write the four
// code planes and the scales directly, including zero padding for FF=640.
static void pack_q2_full(const uint8_t* src, uint64_t cols, uint32_t* dst) {
    const uint64_t stride = cols / 64 * 18;
    for (uint64_t c = 0; c < cols; c += 256) {
        uint8_t* out = reinterpret_cast<uint8_t*>(dst) + c / 256 * 72 * TILE;
        const bool half = cols - c == 128;
        if (half) std::memset(out + 32 * TILE, 0, 32 * TILE);
        for (uint64_t r = 0; r < TILE; ++r) {
            const uint8_t* s = src + r * stride + c / 64 * 18;
            uint8_t* q = out + r * 16;
            uint8_t* d = out + 64 * TILE + r * 8;
            std::memcpy(q, s + 2, 16);
            std::memcpy(q + 16 * TILE, s + 20, 16);
            std::memcpy(d, s, 2);
            std::memcpy(d + 2, s + 18, 2);
            if (half) {
                std::memset(d + 4, 0, 4);
            } else {
                std::memcpy(q + 32 * TILE, s + 38, 16);
                std::memcpy(q + 48 * TILE, s + 56, 16);
                std::memcpy(d + 4, s + 36, 2);
                std::memcpy(d + 6, s + 54, 2);
            }
        }
    }
}
void tile_pack_wide(uint32_t type, const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst) {
    if (type == G_Q2_0 && rows == TILE && cols == 640) {
        pack_q2_full(src + row0 * row_bytes(type, cols), cols, dst);
        return;
    }
    // Flash Next shared experts have 640 columns. Widen Q5_0 codes to
    // signed bytes with the original FP16 scales, padding only the last tile.
    if (type == G_Q5_0) {
        const uint64_t stride = row_bytes(G_Q8_0, pad_cols(cols));
        std::vector<uint8_t> buf(stride * rows, 0);
        for (uint64_t r = 0; r < rows; ++r) {
            const uint8_t* s = src + (row0 + r) * row_bytes(type, cols);
            uint8_t* q = buf.data() + r * stride;
            for (uint64_t j = 0; j < cols / 32; ++j, s += 22, q += 34) {
                std::memcpy(q, s, 2);
                uint32_t high;
                std::memcpy(&high, s + 2, 4);
                for (int i = 0; i < 16; ++i) {
                    q[2 + i] = uint8_t((s[6 + i] & 15) - 16 + 16 * ((high >> i) & 1));
                    q[18 + i] = uint8_t((s[6 + i] >> 4) - 16 + 16 * ((high >> (i + 16)) & 1));
                }
            }
        }
        tile_pack(G_Q8_0, buf.data(), 0, rows, pad_cols(cols), dst);
        return;
    }
    if (cols % 256 == 0) { tile_pack(type, src, row0, rows, cols, dst); return; }
    const uint64_t a = row_bytes(type, cols), b = row_bytes(type, pad_cols(cols)); std::vector<uint8_t> t(b * rows, 0); for (uint64_t r = 0; r < rows; r++) std::memcpy(t.data() + r * b, src + (row0 + r) * a, a); tile_pack(type, t.data(), 0, rows, pad_cols(cols), dst);
}
const TileFmt* tile_format(uint32_t t) { for (auto& f : FMT) if (f.type == t) return &f; return nullptr; }
static uint32_t codes(const uint8_t* c) { uint32_t x = 0; for (int k = 0; k < 4; k++) x |= uint32_t((c[k] & 15) | (c[4 + k] & 15) << 4) << (8 * k); return x; }   // 8 codes -> one dword
static uint32_t natural(const uint8_t* c) { uint32_t x = 0; for (int k = 0; k < 8; k++) x |= uint32_t(c[k] & 15) << (4 * k); return x; }
void tile_pack(uint32_t type, const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst) {
    const uint64_t sb = cols / 256, rb = row_bytes(type, cols); src += row0 * rb;
    if (type == G_Q4_K) { k4t64_pack(src, rows, cols, dst); return; }
    if (type == G_Q6_K) { k6t64_pack(src, 0, rows, cols, dst); return; }
    if (type == G_IQ2_XXS || type == G_IQ2_XS || type == G_IQ2_S || type == G_IQ1_S) {
        const uint64_t B = tile_format(type)->bytes; std::memset(dst, 0, size_t(sb * B * TILE));
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
            const uint8_t* s = src + r * rb + b * B; uint8_t* o = reinterpret_cast<uint8_t*>(dst) + b * B * TILE; const auto line = [&](uint64_t i, uint64_t from, uint64_t n) { std::memcpy(o + (i * TILE + r) * 16, s + 2 + from, n); };
            if (type == G_IQ2_XXS || type == G_IQ2_XS) { for (uint64_t i = 0; i < 4; i++) line(i, 16 * i, 16); if (type == G_IQ2_XS) std::memcpy(o + 4 * TILE * 16 + r * 8, s + 66, 8); }
            else if (type == G_IQ2_S) for (uint64_t i = 0; i < 5; i++) line(i, 16 * i, 16); else for (uint64_t i = 0; i < 3; i++) line(i, 16 * i, 16);
            std::memcpy(o + (B - 2) * TILE + r * 2, s, 2);
        }
        return;
    }
    if (type == G_IQ3_XXS || type == G_IQ3_S || type == G_Q3_K || type == G_Q2_K || type == G_IQ1_M) {
        const uint64_t B = tile_format(type)->bytes; std::memset(dst, 0, size_t(sb * B * TILE));
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
            const uint8_t* s = src + r * rb + b * B; uint8_t* o = reinterpret_cast<uint8_t*>(dst) + b * B * TILE; const auto line = [&](uint64_t i, const void* p, uint64_t n) { std::memcpy(o + (i * TILE + r) * 16, p, n); };
            if (type == G_IQ3_XXS) { for (uint64_t i = 0; i < 6; i++) line(i, s + 2 + 16 * i, 16); std::memcpy(o + 96 * TILE + r * 2, s, 2); continue; }
            if (type == G_IQ1_M) { for (uint64_t i = 0; i < 3; i++) line(i, s + 16 * i, 16); std::memcpy(o + 48 * TILE + r * 8, s + 48, 8); continue; }
            if (type == G_IQ3_S) { for (uint64_t i = 0; i < 4; i++) line(i, s + 2 + 16 * i, 16); line(4, s + 74, 16); line(5, s + 90, 16); std::memcpy(o + 96 * TILE + r * 12, s + 66, 8); std::memcpy(o + 96 * TILE + r * 12 + 8, s + 106, 4); std::memcpy(o + 108 * TILE + r * 2, s, 2); continue; }
            const uint8_t* q = s + (type == G_Q3_K ? 32 : 16); uint32_t lo[16] = {}, hi[8] = {};     // GGUF keeps 4 planes of 32 weights in the same bytes; here every block of 32 has its own words
            for (uint32_t i = 0; i < 256; i++) { lo[i / 16] |= uint32_t(q[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3) << (2 * (i % 16)); if (type == G_Q3_K) hi[i / 32] |= uint32_t(s[i % 32] >> (i / 32) & 1) << (i % 32); }
            for (uint64_t i = 0; i < 4; i++) line(i, lo + 4 * i, 16);
            if (type == G_Q2_K) { line(4, s, 16); std::memcpy(o + 80 * TILE + r * 4, s + 80, 4); continue; }
            line(4, hi, 16); line(5, hi + 4, 16); uint32_t z[3] = {}; const uint8_t* c = s + 96;
            for (uint32_t k = 0; k < 16; k++) { z[k / 8] |= uint32_t(c[k % 8] >> (k < 8 ? 0 : 4) & 15) << (4 * (k % 8)); z[2] |= uint32_t(c[8 + k % 4] >> (2 * (k / 4)) & 3) << (2 * k); }
            std::memcpy(o + 96 * TILE + r * 12, z, 12); std::memcpy(o + 108 * TILE + r * 2, s + 108, 2);
        }
        return;
    }
    if (type == G_IQ4_XS) {
        std::memset(dst, 0, size_t(sb * 136 * TILE));
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
            const uint8_t* s = src + r * rb + b * 136; uint32_t* o = dst + b * 34 * TILE; uint64_t v = uint64_t(s[0] | s[1] << 8);
            for (int j = 0; j < 8; j++) v |= uint64_t((s[4 + j / 2] >> (4 * (j & 1)) & 15) | ((s[2] | s[3] << 8) >> (2 * j) & 3) << 4) << (16 + 6 * j);
            std::memcpy(o + r * 2, &v, 8);
            for (size_t j = 0; j < 8; j++) for (size_t w = 0; w < 4; w++) { uint32_t x = 0; for (size_t i = 0; i < 8; i++) { const size_t k = 8 * w + i; x |= uint32_t(s[8 + 16 * j + (k & 15)] >> (k & 16 ? 4 : 0) & 15) << (4 * i); } o[2 * TILE + j * TILE * 4 + r * 4 + w] = x; }
        }
        return;
    }
    if (type == G_Q1_0 || type == G_Q2_0) {
        const uint64_t B = tile_format(type)->bytes, nb = type == G_Q1_0 ? 2 : 4; std::memset(dst, 0, size_t(sb * B * TILE));
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) { uint8_t* o = reinterpret_cast<uint8_t*>(dst) + b * B * TILE; for (uint64_t q = 0; q < nb; q++) { const uint8_t* s = src + r * rb + (b * nb + q) * 18; std::memcpy(o + (q * TILE + r) * 16, s + 2, 16); std::memcpy(o + nb * 16 * TILE + r * 2 * nb + 2 * q, s, 2); } }
        return;
    }
    if (type == G_NVFP4) {
        if (rows < TILE) std::memset(dst, 0, size_t(sb * 144 * TILE));
        // Each 8-byte group stores codes 0..7 low and 8..15 high.
        // Collapse adjacent nibbles, then interleave the two halves per group.
        const auto mask = _mm256_set1_epi8(15);
        const auto pairs = _mm256_set1_epi16(0x1001);
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
            auto* o = reinterpret_cast<uint8_t*>(dst) + b * 144 * TILE + r * 16;
            for (uint64_t q = 0; q < 4; q++) {
                const auto* s = src + r * rb + (b * 4 + q) * 36;
                std::memcpy(o + 4 * q, s, 4);
                const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 4));
                const auto lo = _mm256_maddubs_epi16(_mm256_and_si256(v, mask), pairs);
                const auto hi = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), mask), pairs);
                const auto packed = _mm256_shuffle_epi32(_mm256_packus_epi16(lo, hi), 0xd8);
                auto* d = o + (1 + 2 * q) * TILE * 16;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm256_castsi256_si128(packed));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(d + TILE * 16), _mm256_extracti128_si256(packed, 1));
            }
        }
        return;
    }
    const TileFmt* f = tile_format(type); const uint64_t lines = f->bytes / 16; std::memset(dst, 0, size_t(sb * lines * TILE * 16));
    for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < sb; b++) {
        uint32_t* o = dst + (b * lines * TILE + r) * 4; const auto line = [&](size_t i) { return o + i * TILE * 4; };
        if (type == G_Q5_K) {      // header like Q4_K, 16 bytes; then 32 bytes of fifth bits, then 128 bytes of nibbles
            const uint8_t* s = src + r * rb + b * 176; uint8_t q4[144]; std::memcpy(q4, s, 16); std::memcpy(q4 + 16, s + 48, 128); uint32_t t[9 * TILE * 4]; k4t64_pack(q4, 1, 256, t);
            for (size_t i = 0; i < 9; i++) std::memcpy(line(i), t + i * TILE * 4, 16);
            for (size_t j = 0; j < 8; j++) { uint32_t h = 0; for (int i = 0; i < 32; i++) h |= uint32_t(s[16 + i] >> j & 1) << (8 * (i & 3) + i / 4); line(9 + j / 4)[j & 3] = h; }
        } else for (size_t j = 0; j < 8; j++) {
            const uint8_t* s = src + r * rb + (b * 8 + j) * (type == G_Q8_0 ? 34 : 18); uint16_t d; std::memcpy(&d, s, 2); line(0)[j / 2] |= uint32_t(d) << (16 * (j & 1));
            if (type == G_Q8_0) std::memcpy(line(1 + 2 * j), s + 2, 16), std::memcpy(line(2 + 2 * j), s + 18, 16);
            else { uint8_t c[32]; for (int i = 0; i < 16; i++) { c[i] = s[2 + i] & 15; c[16 + i] = s[2 + i] >> 4; } for (size_t w = 0; w < 4; w++) line(1 + j)[w] = type == G_IQ4_NL ? natural(c + 8 * w) : codes(c + 8 * w); }
        }
    }
}
void up8_pack(const uint8_t* src, uint64_t rows, uint64_t cols, uint8_t* dst) {
    const uint64_t bl = cols / 32, tb = 64 * bl * 34;
    for (uint64_t r = 0; r < rows; r++) for (uint64_t j = 0; j < bl; j++) { const uint8_t* s = src + (r * bl + j) * 34; uint8_t* o = dst + r / 64 * tb; const uint64_t q = r % 64; for (uint64_t h = 0; h < 2; h++) std::memcpy(o + ((j * 2 + h) * 64 + q) * 16, s + 2 + 16 * h, 16); std::memcpy(o + bl * 2048 + (q * bl + j) * 2, s, 2); }
}
}
