#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "gguf.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
namespace rx {
#include "codebooks.inc"
static const int8_t KFP[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static const struct PairTable { uint16_t v[256]; explicit PairTable(bool fp) { static const int8_t N[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}; const int8_t* K = fp ? KFP : N; for (int i = 0; i < 256; i++) v[i] = uint16_t(uint8_t(K[i & 15]) | uint8_t(K[i >> 4]) << 8); } } NL2{false}, FP2{true};   // IQ4_NL: two codes -> two values
const uint16_t* code_book(uint32_t t, uint32_t& n) { if (t == G_IQ4_NL) { n = 256; return NL2.v; } if (t == G_NVFP4) { n = 256; return FP2.v; } n = t == G_IQ3_XXS ? 256 : t == G_IQ3_S ? 512 : t == G_IQ1_M ? 2048 : t == G_IQ2_XXS ? 256 : t == G_IQ2_XS ? 512 : t == G_IQ2_S ? 1024 : t == G_IQ1_S ? 2048 : 0; return t == G_IQ3_XXS ? CB_3XXS : t == G_IQ3_S ? CB_3S : t == G_IQ1_M ? CB_1S : t == G_IQ2_XXS ? CB_XXS : t == G_IQ2_XS ? CB_XS : t == G_IQ2_S ? CB_S : t == G_IQ1_S ? CB_1S : nullptr; }
float f16_to_f32(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
uint16_t f32_to_f16(float f) { return uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), 0))); }
uint64_t row_bytes(uint32_t t, uint64_t n) {
    switch (t) {
        case G_F32: return n * 4; case G_F16: case G_BF16: return n * 2; case G_Q4_0: case G_IQ4_NL: return n / 32 * 18; case G_Q5_0: return n / 32 * 22; case G_Q8_0: return n / 32 * 34;
        case G_Q4_K: return n / 256 * 144; case G_IQ4_XS: return n / 256 * 136; case G_IQ2_XXS: return n / 256 * 66; case G_IQ2_XS: return n / 256 * 74; case G_IQ2_S: return n / 256 * 82; case G_IQ1_S: return n / 256 * 50; case G_NVFP4: return n / 64 * 36; case G_Q1_0: return n / 128 * 18; case G_Q2_0: return n / 64 * 18; case G_Q2_K: return n / 256 * 84; case G_Q3_K: case G_IQ3_S: return n / 256 * 110; case G_IQ3_XXS: return n / 256 * 98; case G_IQ1_M: return n / 256 * 56; case G_Q5_K: return n / 256 * 176; case G_Q6_K: return n / 256 * 210; default: return 0;
    }
}
namespace {
struct Rd {
    const uint8_t *p, *e;
    template <class T> T v() { if (size_t(e - p) < sizeof(T)) throw std::runtime_error("GGUF: truncated"); T x; std::memcpy(&x, p, sizeof x); p += sizeof x; return x; }
    std::string s() { uint64_t n = v<uint64_t>(); if (uint64_t(e - p) < n) throw std::runtime_error("GGUF: truncated"); std::string r(reinterpret_cast<const char*>(p), size_t(n)); p += n; return r; }
    double num(uint32_t t) {
        switch (t) { case 0: return v<uint8_t>(); case 1: return v<int8_t>(); case 2: return v<uint16_t>(); case 3: return v<int16_t>(); case 4: return v<uint32_t>(); case 5: return v<int32_t>();
            case 6: return v<float>(); case 7: return v<uint8_t>(); case 10: return double(v<uint64_t>()); case 11: return double(v<int64_t>()); case 12: return v<double>(); default: throw std::runtime_error("GGUF: value type"); }
    }
};
}
Gguf::Gguf(const std::string& path) : path_(path) {
    file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open model file");
    LARGE_INTEGER sz; GetFileSizeEx(file_, &sz); size_ = uint64_t(sz.QuadPart);
    map_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    base_ = map_ ? static_cast<const uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0)) : nullptr;
    if (!base_) throw std::runtime_error("cannot map model file");
    Rd r{base_, base_ + size_};
    if (r.v<uint32_t>() != 0x46554747) throw std::runtime_error("not a GGUF file");
    if (r.v<uint32_t>() < 2) throw std::runtime_error("GGUF version too old");
    uint64_t nt = r.v<uint64_t>(), nk = r.v<uint64_t>();
    for (uint64_t i = 0; i < nk; i++) {
        std::string k = r.s(); Value x; x.type = r.v<uint32_t>();
        if (x.type == 8) x.str = r.s();
        else if (x.type == 9) { uint32_t et = r.v<uint32_t>(); uint64_t n = r.v<uint64_t>(); for (uint64_t j = 0; j < n; j++) if (et == 8) x.strs.push_back(r.s()); else x.nums.push_back(r.num(et)); }
        else x.num = r.num(x.type);
        kv.emplace(std::move(k), std::move(x));
    }
    std::vector<uint64_t> off;
    for (uint64_t i = 0; i < nt; i++) {
        Tensor t; t.name = r.s(); uint32_t d = r.v<uint32_t>(); if (d > 8) throw std::runtime_error("GGUF: tensor rank");
        for (uint32_t j = 0; j < d; j++) t.ne.push_back(r.v<uint64_t>());
        t.type = r.v<uint32_t>(); off.push_back(r.v<uint64_t>()); tensors.push_back(std::move(t));
    }
    uint64_t al = uint64_t(num("general.alignment", 32)), at = (uint64_t(r.p - base_) + al - 1) / al * al;
    for (size_t i = 0; i < tensors.size(); i++) {
        auto& t = tensors[i]; uint64_t rows = 1; for (size_t j = 1; j < t.ne.size(); j++) rows *= t.ne[j];
        t.bytes = row_bytes(t.type, t.ne[0]) * rows; t.data = base_ + at + off[i]; t.off = at + off[i];
        if (!headers_only) if (at + off[i] > size_ || t.bytes > size_ - at - off[i]) throw std::runtime_error("GGUF: tensor " + t.name + " lies outside the file");
        idx_[t.name] = i;
    }
}
Gguf::~Gguf() { unmap(); }
void Gguf::unmap() { if (base_) UnmapViewOfFile(base_); if (map_) CloseHandle(map_); if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle(file_); base_ = nullptr; map_ = file_ = nullptr; for (auto& t : tensors) t.data = nullptr; }
const Tensor* Gguf::find(const std::string& n) const { auto i = idx_.find(n); return i == idx_.end() ? nullptr : &tensors[i->second]; }
const Tensor& Gguf::get(const std::string& n) const { auto t = find(n); if (!t) throw std::runtime_error("missing tensor " + n); return *t; }
double Gguf::num(const std::string& k, double d) const { auto i = kv.find(k); return i == kv.end() ? d : i->second.num; }
std::string Gguf::str(const std::string& k, const std::string& d) const { auto i = kv.find(k); return i == kv.end() ? d : i->second.str; }

// Reference dequantisation, written after the block definitions in ggml-common.h (llama.cpp, MIT licence).
static const float KNL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void dequant_row(uint32_t t, const uint8_t* s, float* y, uint64_t n) {
    auto h = [](const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return f16_to_f32(v); };
    switch (t) {
        case G_F32: std::memcpy(y, s, n * 4); return;
        case G_F16: for (uint64_t i = 0; i < n; i++) y[i] = h(s + 2 * i); return;
        case G_BF16: for (uint64_t i = 0; i < n; i++) { uint16_t v; std::memcpy(&v, s + 2 * i, 2); uint32_t u = uint32_t(v) << 16; std::memcpy(y + i, &u, 4); } return;
        case G_Q5_0:
            for (uint64_t b = 0; b < n / 32; ++b, s += 22, y += 32) {
                const float d = h(s);
                for (int i = 0; i < 32; ++i) {
                    const int lo = (s[6 + i % 16] >> (4 * (i / 16))) & 15;
                    const int hi = (s[2 + i / 8] >> (i % 8)) & 1;
                    y[i] = d * float(lo + 16 * hi - 16);
                }
            }
            return;
        case G_Q4_0: for (uint64_t b = 0; b < n / 32; b++, s += 18, y += 32) { float d = h(s); for (int i = 0; i < 16; i++) { y[i] = d * float((s[2 + i] & 15) - 8); y[i + 16] = d * float((s[2 + i] >> 4) - 8); } } return;
        case G_IQ2_XXS: case G_IQ2_XS: case G_IQ2_S: case G_IQ1_S: {
            const uint64_t B = row_bytes(t, 256); static const float M[4] = {8, 25, 43, 0};
            for (uint64_t b = 0; b < n / 256; b++, s += B) for (uint32_t j = 0; j < 8; j++) for (uint32_t l = 0; l < 4; l++, y += 8) {
                const float d = h(s); uint32_t e, sg = 0; float sc, dl = 0; const uint8_t* q = s + 2; const auto par = [](uint32_t v) { uint32_t c = 0; for (uint32_t t = v; t; t >>= 1) c ^= t & 1; return v | c << 7; };
                if (t == G_IQ2_XXS) { uint32_t w; std::memcpy(&w, q + 8 * j + 4, 4); e = CB_XXS[q[8 * j + l]]; sg = par(w >> (7 * l) & 127); sc = d * (0.5f + float(w >> 28)) * 0.25f; }
                else if (t == G_IQ2_XS) { uint16_t w; std::memcpy(&w, q + 8 * j + 2 * l, 2); e = CB_XS[w & 511]; sg = par(w >> 9); sc = d * (0.5f + float(q[64 + j] >> (4 * (l / 2)) & 15)) * 0.25f; }
                else if (t == G_IQ2_S) { e = CB_S[q[4 * j + l] | (uint32_t(q[64 + j]) << (8 - 2 * l) & 0x300)]; sg = q[32 + 4 * j + l]; sc = d * (0.5f + float(q[72 + j] >> (4 * (l / 2)) & 15)) * 0.25f; }
                else { uint16_t w; std::memcpy(&w, q + 32 + 2 * j, 2); e = CB_1S[q[4 * j + l] | (w >> (3 * l) & 7) << 8]; sc = d * float(2 * (w >> 12 & 7) + 1); dl = w & 0x8000 ? -0.125f : 0.125f; }
                for (uint32_t i = 0; i < 8; i++) { const uint32_t c = e >> (2 * i) & 3; y[i] = t == G_IQ1_S ? sc * (float(c) - 1 + dl) : sc * M[c] * (sg >> i & 1 ? -1.f : 1.f); }
            }
            return;
        }
        case G_IQ3_XXS: case G_IQ3_S: {
            const bool X = t == G_IQ3_XXS; const uint64_t B = row_bytes(t, 256);
            for (uint64_t b = 0; b < n / 256; b++, s += B) for (uint32_t j = 0; j < 8; j++) for (uint32_t l = 0; l < 8; l++) {
                const float d = h(s); const uint8_t* q = s + 2; uint32_t e, sg; float sc;
                if (X) { uint32_t w; std::memcpy(&w, q + 64 + 4 * j, 4); e = CB_3XXS[q[8 * j + l]]; uint32_t v = w >> (7 * (l / 2)) & 127, c = 0; for (uint32_t u = v; u; u >>= 1) c ^= u & 1; sg = (v | c << 7) >> (4 * (l & 1)) & 15; sc = d * (0.5f + float(w >> 28)) * 0.5f; }
                else { e = CB_3S[q[8 * j + l] | uint32_t(q[64 + j] >> l & 1) << 8]; sg = q[72 + 4 * j + l / 2] >> (4 * (l & 1)) & 15; sc = d * float(1 + 2 * (q[104 + j / 2] >> (4 * (j & 1)) & 15)); }
                for (uint32_t i = 0; i < 4; i++) { const uint32_t c = e >> (4 * i) & 7; *y++ = sc * float(X ? 8 * c + 4 + (c == 7 ? 2 : 0) : 2 * c + 1) * (sg >> i & 1 ? -1.f : 1.f); }
            }
            return;
        }
        case G_Q1_0: for (uint64_t b = 0; b < n / 128; b++, s += 18, y += 128) { const float d = h(s); for (int i = 0; i < 128; i++) y[i] = s[2 + i / 8] >> (i % 8) & 1 ? d : -d; } return;
        case G_Q2_0: for (uint64_t b = 0; b < n / 64; b++, s += 18, y += 64) { const float d = h(s); for (int i = 0; i < 64; i++) y[i] = d * float(int(s[2 + i / 4] >> (2 * (i % 4)) & 3) - 1); } return;
        case G_NVFP4:                                            // 4 scales (unsigned E4M3, halved) and 64 codes, 16 per scale
            for (uint64_t b = 0; b < n / 64; b++, s += 36) for (int j = 0; j < 4; j++, y += 16) { const uint32_t x = s[j], e = x >> 3 & 15, f = x & 7; const float d = x == 0 || x == 0x7f ? 0.f : 0.5f * (e ? std::ldexp(1.f + float(f) / 8, int(e) - 7) : std::ldexp(float(f), -9)); for (int i = 0; i < 8; i++) { y[i] = d * KFP[s[4 + 8 * j + i] & 15]; y[i + 8] = d * KFP[s[4 + 8 * j + i] >> 4]; } }
            return;
        case G_IQ1_M:
            for (uint64_t b = 0; b < n / 256; b++, s += 56) {
                uint16_t sc[4]; std::memcpy(sc, s + 48, 8); const uint16_t dh = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000)); const float d = f16_to_f32(dh);
                for (uint32_t j = 0; j < 8; j++) for (uint32_t l = 0; l < 4; l++) { const uint32_t hb = uint32_t(s[32 + 2 * j + l / 2]) >> (4 * (l & 1)) & 15, e = CB_1S[s[4 * j + l] | (hb & 7) << 8]; const float dl = d * float(2 * (sc[j / 2] >> (6 * (j & 1) + 3 * (l / 2)) & 7) + 1); for (uint32_t i = 0; i < 8; i++) *y++ = dl * (float(e >> (2 * i) & 3) - 1 + (hb & 8 ? -0.125f : 0.125f)); }
            }
            return;
        case G_Q2_K:
            for (uint64_t b = 0; b < n / 256; b++, s += 84) { const float d = h(s + 80), m = h(s + 82); for (uint32_t i = 0; i < 256; i++) { const uint8_t c = s[i / 16]; *y++ = d * float(c & 15) * float(s[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3) - m * float(c >> 4); } }
            return;
        case G_Q3_K:
            for (uint64_t b = 0; b < n / 256; b++, s += 110) { const float d = h(s + 108); const uint8_t* c = s + 96; for (uint32_t i = 0; i < 256; i++) { const uint32_t k = i / 16, sc = (c[k % 8] >> (k < 8 ? 0 : 4) & 15) | uint32_t(c[8 + k % 4] >> (2 * (k / 4)) & 3) << 4; *y++ = d * float(int(sc) - 32) * float(int(s[32 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3) - (s[i % 32] >> (i / 32) & 1 ? 0 : 4)); } }
            return;
        case G_IQ4_XS:
            for (uint64_t b = 0; b < n / 256; b++, s += 136) for (int j = 0; j < 8; j++) { const float dl = h(s) * float(((s[4 + j / 2] >> (4 * (j & 1)) & 15) | ((s[2] | s[3] << 8) >> (2 * j) & 3) << 4) - 32); for (int i = 0; i < 32; i++) *y++ = dl * KNL[(s[8 + 16 * j + (i & 15)] >> (i & 16 ? 4 : 0)) & 15]; }
            return;
        case G_IQ4_NL: {
            const float* K = KNL;
            for (uint64_t b = 0; b < n / 32; b++, s += 18, y += 32) { float d = h(s); for (int i = 0; i < 16; i++) { y[i] = d * K[s[2 + i] & 15]; y[i + 16] = d * K[s[2 + i] >> 4]; } } return; }
        case G_Q8_0: for (uint64_t b = 0; b < n / 32; b++, s += 34, y += 32) { float d = h(s); for (int i = 0; i < 32; i++) y[i] = d * float(int8_t(s[2 + i])); } return;
        case G_Q4_K: case G_Q5_K:
            for (uint64_t b = 0; b < n / 256; b++, s += t == G_Q4_K ? 144 : 176) {
                float d = h(s), dm = h(s + 2); const uint8_t* c = s + 4; const uint8_t* hi = s + 16; const uint8_t* q = t == G_Q4_K ? s + 16 : s + 48;
                for (int j = 0; j < 8; j++) {
                    int sc = j < 4 ? c[j] & 63 : (c[j + 4] & 15) | ((c[j - 4] & 0xc0) >> 2), m = j < 4 ? c[j + 4] & 63 : (c[j + 4] >> 4) | ((c[j] & 0xc0) >> 2);
                    for (int i = 0; i < 32; i++) {
                        int v = (q[j / 2 * 32 + i] >> (j & 1 ? 4 : 0)) & 15; if (t == G_Q5_K) v |= ((hi[i] >> j) & 1) << 4;
                        *y++ = d * float(sc) * float(v) - dm * float(m);
                    }
                }
            }
            return;
        case G_Q6_K:
            for (uint64_t b = 0; b < n / 256; b++, s += 210) {
                const uint8_t *q = s, *qh = s + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(s + 192); float d = h(s + 208);
                for (int j = 0; j < 2; j++) for (int g = 0; g < 4; g++) for (int i = 0; i < 32; i++) {
                    int lo = (q[j * 64 + (g & 1) * 32 + i] >> (g >= 2 ? 4 : 0)) & 15, up = (qh[j * 32 + i] >> (2 * g)) & 3;
                    *y++ = d * float(sc[j * 8 + g * 2 + i / 16]) * float((lo | up << 4) - 32);
                }
            }
            return;
        default: throw std::runtime_error("dequant_row: type not supported");
    }
}
}
