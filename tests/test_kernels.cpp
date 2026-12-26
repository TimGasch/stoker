// GPU test: every weight format and every kernel width against a double-precision reference. Small sizes, a few milliseconds. Exit code 0 = passed.
#include "gguf.hpp"
#include "tile.hpp"
#include "vk.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace rx;
int main(int, char** argv) {
    int bad = 0;
    try {
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders"); std::mt19937 g(5); std::normal_distribution<float> nd; const uint64_t R = 192, K = 4096; const uint32_t CM = 128;
        std::vector<float> x(K * CM); for (auto& v : x) v = nd(g); for (size_t i = 0; i < x.size(); i += 97) x[i] *= 20;
        Buffer X = d.alloc(x.size() * 4, Mem::Device), XB = d.alloc(x.size() * 2, Mem::Device), XS = d.alloc(x.size() / 4, Mem::Device), XF = d.alloc(x.size() * 2, Mem::Device), Y = d.alloc(R * CM * 4, Mem::Device); d.upload(X, x.data(), x.size() * 4);
        Kernel kq = d.kernel("quant_x", {3, 4, {0}, 64}), kf = d.kernel("to_f16", {2, 4, {}, 64}); const uint32_t nb = uint32_t(x.size() / 32), ng = nb * 4;
        d.begin(); d.dispatch(kq, {{&X}, {&XB}, {&XS}}, &nb, (nb + 63) / 64); d.dispatch(kf, {{&X}, {&XF}}, &ng, (ng + 255) / 256); d.submit();
        const struct { uint32_t t; size_t block, weights; bool two; } T[] = {{G_Q4_K, 144, 256, true}, {G_Q5_K, 176, 256, true}, {G_Q6_K, 210, 256, false}, {G_Q8_0, 34, 32, false}, {G_Q4_0, 18, 32, false}, {G_IQ4_XS, 136, 256, false}, {G_IQ2_XXS, 66, 256, false}, {G_IQ2_XS, 74, 256, false}, {G_IQ2_S, 82, 256, false}, {G_IQ1_S, 50, 256, false}, {G_IQ3_XXS, 98, 256, false}, {G_IQ3_S, 110, 256, false}, {G_Q3_K, 110, 256, false}, {G_Q2_K, 84, 256, false}, {G_IQ1_M, 56, 256, false}, {G_IQ4_NL, 18, 32, false}, {G_NVFP4, 36, 64, false}, {G_Q1_0, 18, 128, false}, {G_Q2_0, 18, 64, false}};
        Buffer GB = d.alloc(8192, Mem::HostWrite), TB = d.alloc(256, Mem::HostWrite), ID = d.alloc(256, Mem::HostWrite), LI = d.alloc(256, Mem::HostWrite), UN = d.alloc(256, Mem::HostWrite);
        for (int i = 0; i < 64; i++) { static_cast<uint32_t*>(ID.map)[i] = 1; static_cast<uint32_t*>(LI.map)[i] = uint32_t(i); } { const uint32_t u[4] = {1, 0, 16, 0}; std::memcpy(UN.map, u, 16); }
        for (auto& t : T) {
            { uint32_t n = 0; if (const uint16_t* g2 = code_book(t.t, n)) std::memcpy(GB.map, g2, n * 2); }
            const TileFmt* f = tile_format(t.t); const uint64_t rb = K / t.weights * t.block; std::vector<uint8_t> src(R * rb); for (auto& b : src) b = uint8_t(g());
            for (size_t i = 0; i < src.size(); i += t.block) { const uint16_t s = f32_to_f16(0.001f + float(g() % 1000) * 1e-6f), m = f32_to_f16(0.004f + float(g() % 1000) * 1e-6f); if (t.t == G_IQ1_M) { for (size_t k = 0; k < 4; k++) src[i + 49 + 2 * k] = uint8_t((src[i + 49 + 2 * k] & 15) | (s >> (4 * k) & 15) << 4); } else if (t.t == G_NVFP4) for (int k = 0; k < 4; k++) src[i + size_t(k)] = uint8_t(g() % 0x60); else std::memcpy(&src[t.t == G_Q6_K ? i + 208 : t.t == G_Q3_K ? i + 108 : t.t == G_Q2_K ? i + 80 : i], &s, 2); if (t.t == G_Q2_K) std::memcpy(&src[i + 82], &m, 2); if (t.two) std::memcpy(&src[i + 2], &m, 2); if (t.t == G_Q8_0) for (int k = 2; k < 34; k++) if (src[i + size_t(k)] == 128) src[i + size_t(k)] = 0; }
            std::vector<double> ref(R * CM); std::vector<float> a(K), y(R * CM); for (uint64_t r = 0; r < R; r++) { dequant_row(t.t, &src[r * rb], a.data(), K); for (uint32_t c = 0; c < CM; c++) { double s = 0; for (uint64_t k = 0; k < K; k++) s += double(a[k]) * x[c * K + k]; ref[c * R + r] = s; } }
            const size_t tb = f->bytes * 64 * (K / 256); std::vector<uint32_t> p(tb / 4 * (R / 64)); for (uint64_t i = 0; i < R / 64; i++) tile_pack(t.t, src.data(), i * 64, 64, K, p.data() + i * tb / 4);
            Buffer W = d.alloc(p.size() * 4, Mem::Device); d.upload(W, p.data(), p.size() * 4);
            for (uint32_t sp : {4u, 8u, 11u}) for (uint32_t C : {1u, 2u, 3u, 4u, 6u, 8u, 128u}) {
                const bool gt = f->tag[0] == 'c'; if ((sp >= 8 && C > 8) || (C > 4 && C <= 8 && (t.t == G_IQ4_NL || t.t == G_NVFP4))) continue;
                const bool mm = C > 8, dot = t.t == G_Q6_K || t.t == G_Q8_0; Kernel k = mm ? d.kernel(std::string("mm_wg_") + f->tag + "_n1", {gt ? 4u : 3u, 12, {}, 32}) : d.kernel(std::string("mv_") + f->tag + "_c" + std::to_string(C), {gt ? 5u : 4u, 16, dot ? std::vector<uint32_t>{sp, 64 * sp} : std::vector<uint32_t>{sp, 0, 64 * sp}, 64});
                struct { uint32_t rows, sb, xs, ys; } pv{uint32_t(R), uint32_t(K / 256), uint32_t(K / 32), uint32_t(R)}; struct { uint32_t rows, sb, cols; } pm{uint32_t(R), uint32_t(K / 256), C};
                d.begin(); if (mm && gt) d.dispatch(k, {{&W}, {&XF}, {&Y}, {&GB}}, &pm, uint32_t(R / 64), 1); else if (mm) d.dispatch(k, {{&W}, {&XF}, {&Y}}, &pm, uint32_t(R / 64), 1); else if (gt) d.dispatch(k, {{&W}, {&XB}, {&XS}, {&Y}, {&GB}}, &pv, uint32_t(R / 64)); else d.dispatch(k, {{&W}, {&XB}, {&XS}, {&Y}}, &pv, uint32_t(R / 64)); d.submit(); d.download(Y, y.data(), R * C * 4);
                double e = 0, n = 0; for (size_t i = 0; i < R * C; i++) { const double v = y[i] - ref[i]; e += v * v; n += ref[i] * ref[i]; } e = std::sqrt(e / n); const bool ok = e < (mm ? 3e-3 : 3e-4); bad += !ok; std::printf("%s %-4s %3u columns split %u  rel.err %.2e\n", ok ? "ok  " : "FAIL", f->tag, C, sp, e); if (!ok) { std::printf("     per column:"); for (uint32_t c = 0; c < C && c < 8; c++) { double u = 0, w = 0; for (size_t i = 0; i < R; i++) { const double v = y[c * R + i] - ref[c * R + i]; u += v * v; w += ref[c * R + i] * ref[c * R + i]; } std::printf(" %.1e", std::sqrt(u / w)); } std::printf("\n"); } d.free(k);
            }
            // narrow matrices (256 and 512 columns, as in the hyper-connections and experts) with the split the engine chooses, every width and the matrix cores
            for (uint64_t KK : {uint64_t(256), uint64_t(512), uint64_t(1024)}) {
                const uint64_t rb2 = KK / t.weights * t.block; const size_t tb2 = f->bytes * 64 * (KK / 256); std::vector<uint32_t> p2(tb2 / 4 * (R / 64)); for (uint64_t i = 0; i < R / 64; i++) tile_pack(t.t, src.data(), i * 64, 64, KK, p2.data() + i * tb2 / 4); Buffer W2 = d.alloc(p2.size() * 4, Mem::Device); d.upload(W2, p2.data(), p2.size() * 4);
                std::vector<double> rf(R * 8); std::vector<float> a2(KK); for (uint64_t r = 0; r < R; r++) { dequant_row(t.t, &src[r * rb2], a2.data(), KK); for (uint32_t c = 0; c < 8; c++) { double q = 0; for (uint64_t i = 0; i < KK; i++) q += double(a2[i]) * x[c * KK + i]; rf[c * R + r] = q; } }
                for (uint32_t C : {1u, 2u, 3u, 4u, 6u, 8u, 16u}) {
                    const bool gt = f->tag[0] == 'c', mm = C > 8, dot = t.t == G_Q6_K || t.t == G_Q8_0; if (C > 4 && !mm && (t.t == G_IQ4_NL || t.t == G_NVFP4)) continue; const uint32_t sp = split_of(t.t, uint32_t(KK / 256), uint32_t(R));
                    Kernel k = mm ? d.kernel(std::string("mm_wg_") + f->tag + "_n1", {gt ? 4u : 3u, 12, {}, 32}) : d.kernel(std::string("mv_") + f->tag + "_c" + std::to_string(C), {gt ? 5u : 4u, 16, dot ? std::vector<uint32_t>{sp, 64 * sp} : std::vector<uint32_t>{sp, 0, 64 * sp}, 64});
                    struct { uint32_t rows, sb, xs, ys; } pv{uint32_t(R), uint32_t(KK / 256), uint32_t(KK / 32), uint32_t(R)}; struct { uint32_t rows, sb, cols; } pm{uint32_t(R), uint32_t(KK / 256), C}; std::vector<Bind> b = mm ? std::vector<Bind>{{&W2}, {&XF}, {&Y}} : std::vector<Bind>{{&W2}, {&XB}, {&XS}, {&Y}}; if (gt) b.push_back({&GB});
                    d.begin(); d.dispatch(k, b, mm ? static_cast<const void*>(&pm) : &pv, uint32_t(R / 64), 1); d.submit(); const uint32_t cc = std::min(C, 8u); d.download(Y, y.data(), R * cc * 4);
                    double e = 0, n = 0; for (size_t i = 0; i < R * cc; i++) { const double v = y[i] - rf[i]; e += v * v; n += rf[i] * rf[i]; } e = std::sqrt(e / n); const bool ok = e < (mm ? 3e-3 : 3e-4); bad += !ok; std::printf("%s %-5s narrow K %4llu %2u columns split %u  rel.err %.2e\n", ok ? "ok  " : "FAIL", f->tag, (unsigned long long)KK, C, mm ? 0 : sp, e); d.free(k);
                }
                d.free(W2);
            }
            d.free(W);
            // the same through the expert path: address table, one column per instance (me_*) and 16 columns on the matrix cores (mm_moe_*)
            if (t.weights == 256 || t.t == G_IQ4_NL || t.t == G_NVFP4 || t.t == G_Q8_0 || t.t == G_Q1_0 || t.t == G_Q2_0) for (uint64_t KK : {uint64_t(4096), uint64_t(768), uint64_t(2304), uint64_t(1280), uint64_t(2560), uint64_t(2816)}) {
                const uint64_t rb2 = KK / t.weights * t.block; const bool cb = expert_tag(t.t)[0] == 'c'; std::vector<double> rf(R * 16); std::vector<float> a2(KK);
                for (uint64_t r = 0; r < R; r++) { dequant_row(t.t, &src[r * rb2], a2.data(), KK); for (uint32_t c = 0; c < 16; c++) { double q = 0; for (uint64_t i = 0; i < KK; i++) q += double(a2[i]) * x[c * KK + i]; rf[c * R + r] = q; } }
                const size_t tb2 = f->bytes * 64 * (KK / 256); std::vector<uint32_t> p2(tb2 / 4 * (R / 64)); for (uint64_t i = 0; i < R / 64; i++) tile_pack(t.t, src.data(), i * 64, 64, KK, p2.data() + i * tb2 / 4);
                Buffer W2 = d.alloc(p2.size() * 4, Mem::Device); d.upload(W2, p2.data(), p2.size() * 4); static_cast<uint64_t*>(TB.map)[1] = d.address(W2);
                for (int mm = 0; mm < 2; mm++) {
                    const uint32_t sb = uint32_t(KK / 256), sp = mm ? split_big(sb) : split_of(t.t, sb, 1); const bool dot = t.t == G_Q6_K;
                    Kernel k = d.kernel(std::string(mm ? "mm_moe_" : "me_") + expert_tag(t.t), {cb ? 6u : 5u, mm ? 20u : 28u, mm ? std::vector<uint32_t>{sp, 32 * sp} : dot ? std::vector<uint32_t>{sp, 64 * sp} : std::vector<uint32_t>{sp, 0, 64 * sp}, mm ? 32u : 64u});
                    struct { uint32_t rows, sb, xst, yst, first, off, per; } pe{uint32_t(R), sb, uint32_t(KK / 32), uint32_t(R), 0, 0, 1}; struct { uint32_t rows, sb, first, off, per; } pm{uint32_t(R), sb, 0, 0, 1};
                    std::vector<Bind> bd = mm ? std::vector<Bind>{{&TB}, {&XF}, {&LI}, {&UN}, {&Y}} : std::vector<Bind>{{&TB}, {&XB}, {&XS}, {&Y}, {&ID}}; if (cb) bd.push_back({&GB});
                    d.begin(); d.dispatch(k, bd, mm ? static_cast<const void*>(&pm) : &pe, uint32_t(R / 64), mm ? 1 : 16); d.submit(); d.download(Y, y.data(), R * 16 * 4);
                    double e = 0, n = 0; for (size_t i = 0; i < R * 16; i++) { const double v = y[i] - rf[i]; e += v * v; n += rf[i] * rf[i]; } e = std::sqrt(e / n); const bool ok = e < (mm ? 3e-3 : 3e-4); bad += !ok; std::printf("%s %-5s expert %s K %4llu  rel.err %.2e\n", ok ? "ok  " : "FAIL", f->tag, mm ? "prefill" : "single ", (unsigned long long)KK, e); d.free(k);
                }
                d.free(W2);
            }
        }
        d.free(X); d.free(XB); d.free(XS); d.free(XF); d.free(Y); d.free(kq); d.free(kf);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    std::printf("failed: %d\n", bad); return bad ? 1 : 0;
}
