// GPU test: the kernels for the dimensions of Qwen3.8 Flash Next (suffix _fn, attn_q12*) against double-precision references with random data, called
// exactly as in src/qwen4.cpp, for small passes and for prefill. No model file is needed. Exit code 0 = passed.
#include "gguf.hpp"
#include "ops.hpp"
#include "tile.hpp"
#include "vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
using namespace rx;
using V = std::vector<float>; using D = std::vector<double>;
static constexpr uint32_t N = 2560, W = 10240, EX = 512, USED = 10, FF = 640, FP = 768, NV = 48, QH = 24; static constexpr float EPS = 1e-6f;
static int bad = 0; static std::mt19937 g(11);
static double sig(double x) { return 1 / (1 + std::exp(-x)); }
static V rnd(size_t n, float s = 1) { std::normal_distribution<float> nd; V v(n); for (auto& x : v) x = nd(g) * s; return v; }
template <class A> static void chk(const std::string& n, const A& got, const D& ref, double tol) { double e = 0, s = 0; for (size_t i = 0; i < ref.size(); i++) { const double v = double(got[i]) - ref[i]; e += v * v; s += ref[i] * ref[i]; } e = std::sqrt(e / std::max(s, 1e-300)); const bool ok = e < tol && s > 0; bad += !ok; std::printf("%s %-46s rel.err %.2e\n", ok ? "ok  " : "FAIL", n.c_str(), e); std::fflush(stdout); }
static void chk(const std::string& n, bool ok) { bad += !ok; std::printf("%s %s\n", ok ? "ok  " : "FAIL", n.c_str()); std::fflush(stdout); }
struct Rig {
    Device& d; Ops ops; std::vector<Buffer> all; explicit Rig(Device& x) : d(x), ops(x) {} ~Rig() { for (auto& b : all) d.free(b); }
    Buffer dev(size_t bytes) { all.push_back(d.alloc(bytes, Mem::Device)); return all.back(); }
    template <class T> Buffer up(const std::vector<T>& v) { Buffer b = dev(v.size() * sizeof(T)); d.upload(b, v.data(), v.size() * sizeof(T)); return b; }
    V down(const Buffer& b, size_t n, size_t off = 0) { V v(n); d.download(b, v.data(), n * 4, off * 4); return v; }
    // values of a matrix input: block fixed point (T <= 8) or permuted half floats
    V input(const Buffer& xb, const Buffer& xs, size_t n, bool P) {
        std::vector<uint32_t> b(n / 2); d.download(xb, b.data(), n * 2); V s(n / 16), v(n); if (!P) d.download(xs, s.data(), n / 4); static const uint32_t O[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        for (size_t i = 0; i < n; i++) { const size_t k = i / 32, j = i % 32; if (P) { size_t q = 0; while (O[q] != i % 8) q++; const size_t h = i / 8 * 8 + q; v[i] = f16_to_f32(uint16_t(b[h / 2] >> (16 * (h & 1)))); } else { const auto y = [&](size_t o) { return int(int8_t(b[k * 16 + o + j / 4] >> (8 * (j % 4)))); }; v[i] = s[k * 2] * float(256 * y(0) + y(8)); } }
        return v;
    }
    const Kernel& k(const std::string& n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, bool P) { return ops.get(n, {binds, push, P ? std::vector<uint32_t>{c0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{c0}, sg}); }
    void put(const Buffer& x, const Buffer& xb, const Buffer& xs, size_t n, bool P) { if (P) { const uint32_t c = uint32_t(n / 8); d.dispatch(ops.get("to_f16", {2, 4, {}, 64}), {{&x}, {&xb}}, &c, (c + 255) / 256); } else { const uint32_t c = uint32_t(n / 32); d.dispatch(ops.get("quant_x", {3, 4, {0}, 64}), {{&x}, {&xb}, {&xs}}, &c, (c + 63) / 64); } d.barrier(); }
};
// random rows of a format with sensible scales
static std::vector<uint8_t> blocks(uint32_t t, uint64_t weights) {
    const uint64_t B = t == G_Q8_0 ? 34 : t == G_Q2_0 ? 18 : row_bytes(t, 256), w = t == G_Q8_0 ? 32 : t == G_Q2_0 ? 64 : 256; std::vector<uint8_t> v(weights / w * B); for (auto& b : v) b = uint8_t(g());
    for (size_t i = 0; i < v.size(); i += B) { const uint16_t s = f32_to_f16(0.001f + float(g() % 1000) * 1e-6f), m = f32_to_f16(0.004f + float(g() % 1000) * 1e-6f); std::memcpy(&v[t == G_Q6_K ? i + 208 : i], &s, 2); if (t == G_Q5_K) std::memcpy(&v[i + 2], &m, 2); if (t == G_Q8_0) for (size_t k = 2; k < 34; k++) if (v[i + k] == 128) v[i + k] = 0; } return v;
}
static D matmul(uint32_t t, const uint8_t* src, uint64_t R, uint64_t K, const V& x, uint64_t stride, uint32_t T) { D y(R * T); V a(K); const uint64_t rb = row_bytes(t, K); for (uint64_t r = 0; r < R; r++) { dequant_row(t, src + r * rb, a.data(), K); for (uint32_t c = 0; c < T; c++) { double s = 0; for (uint64_t k = 0; k < K; k++) s += double(a[k]) * x[c * stride + k]; y[c * R + r] = s; } } return y; }

static void matrices(Rig& r) {   // every matrix shape of the file, with the paths the engine takes
    const struct { const char* n; uint32_t t, K, R; } M[] = {{"attn_qkv", G_Q5_K, N, W}, {"attn_gate", G_Q6_K, N, 6144}, {"attn_q", G_Q6_K, N, 12288}, {"attn_k", G_Q6_K, N, 512}, {"attn_output", G_Q6_K, 6144, N}, {"ssm_out", G_Q5_K, 6144, N}, {"hc_down", G_Q8_0, W, 320}, {"ffn_up_shexp", G_Q8_0, N, FF}, {"ffn_down_shexp", G_Q8_0, FF, N}};
    for (auto& m : M) {
        const auto src = blocks(m.t, uint64_t(m.K) * m.R); Tensor t; t.name = m.n; t.type = m.t; t.ne = {m.K, m.R}; t.data = src.data(); t.bytes = src.size(); uint64_t wb = 0; Mat q = r.ops.load(t, wb); r.all.push_back(q.b); const uint32_t C = q.cols;
        V x(size_t(C) * 16, 0.f); { const V z = rnd(size_t(m.K) * 16); for (uint32_t c = 0; c < 16; c++) std::copy_n(z.data() + size_t(c) * m.K, m.K, x.data() + size_t(c) * C); } const Buffer X = r.up(x), XB = r.dev(x.size() * 2), XS = r.dev(x.size() / 4), Y = r.dev(size_t(m.R) * 64); const D ref = matmul(m.t, src.data(), m.R, m.K, x, C, 16);
        for (uint32_t T : {1u, 3u, 8u, 16u}) { r.d.begin(); r.put(X, XB, XS, size_t(C) * T, T > 8); r.ops.mul(q, XB, XS, Y, T); r.d.submit(); chk(std::string(m.n) + " " + std::to_string(T) + " tokens", r.down(Y, size_t(m.R) * T), D(ref.begin(), ref.begin() + ptrdiff_t(size_t(m.R) * T)), T > 8 ? 3e-3 : 3e-4); }
    }
}
static void mixer(Rig& r, uint32_t T) {
    const bool P = T > 8; const std::string tag = " " + std::to_string(T) + " tokens"; V res = rnd(size_t(T) * W), y = rnd(size_t(T) * N), in = rnd(T * 4), gm = rnd(W, .3f), iw = rnd(W * 4, .02f), lo = rnd(T * 320, 4); for (auto& x : gm) x += 1;
    const auto src = blocks(G_Q8_0, uint64_t(W) * 320); std::vector<uint8_t> pk(up8_bytes(W, 320)); up8_pack(src.data(), W, 320, pk.data());
    const Buffer R = r.up(res), Y = r.up(y), I = r.up(in), G = r.up(gm), XN = r.dev(size_t(T) * W * 4), XB = r.dev(size_t(T) * W * 2), XS = r.dev(size_t(T) * W / 4), IW = r.up(iw), IR = r.dev(T * 16), U = r.up(pk), L = r.up(lo), F = r.dev(size_t(T) * N * 4), MB = r.dev(size_t(T) * N * 2), MS = r.dev(size_t(T) * N / 4);
    D rr(res.size()), xn(res.size()), inj(T * 4), mix(size_t(T) * N, 0.0);
    for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < 4; s++) { double e = 0; const size_t o = (size_t(t) * 4 + s) * N; for (uint32_t i = 0; i < N; i++) { rr[o + i] = res[o + i] + 2 * sig(.25 * in[t * 4 + s]) * y[size_t(t) * N + i]; e += rr[o + i] * rr[o + i]; } e = 1 / std::sqrt(e / N + EPS); for (uint32_t i = 0; i < N; i++) xn[o + i] = rr[o + i] * e * gm[size_t(s) * N + i]; }
    for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < 4; s++) for (uint32_t i = 0; i < W; i++) inj[t * 4 + s] += xn[size_t(t) * W + i] * iw[size_t(s) * W + i];
    V act(lo.size()); for (size_t i = 0; i < lo.size(); i++) act[i] = float(.25 * lo[i] * sig(.25 * lo[i])); const D gate = matmul(G_Q8_0, src.data(), W, 320, act, 320, T); for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < 4; s++) for (uint32_t i = 0; i < N; i++) mix[size_t(t) * N + i] += .25 * xn[(size_t(t) * 4 + s) * N + i] * sig(gate[(size_t(t) * 4 + s) * N + i]);
    struct { float eps; uint32_t is, io; } p{EPS, 4, 0}; struct { uint32_t K, s; } pi{W, 4}; const uint32_t st = 320;
    r.d.begin(); r.d.dispatch(r.k("hc_norm_fn", 7, 12, 3, 64, P), {{&R}, {&Y}, {&I}, {&G}, {&XN}, {&XB}, {&XS}}, &p, 4, T); r.d.barrier(); r.d.dispatch(r.ops.get("mv_f32", {3, 8, {}, 64}), {{&IW}, {&XN}, {&IR}}, &pi, 4, T); r.d.dispatch(r.k("hc_up_fn", 6, 4, 0, 64, P), {{&U}, {&L}, {&XN}, {&F}, {&MB}, {&MS}}, &st, N / 64, T); r.d.submit();
    chk("hc_norm_fn streams" + tag, r.down(R, rr.size()), rr, 1e-5); chk("hc_norm_fn normalised" + tag, r.down(XN, xn.size()), xn, 1e-5); chk("hc_norm_fn matrix input" + tag, r.input(XB, XS, xn.size(), P), xn, 1e-3); chk("hc inject" + tag, r.down(IR, T * 4), inj, 1e-5); chk("hc_up_fn" + tag, r.down(F, mix.size()), mix, 1e-5); chk("hc_up_fn matrix input" + tag, r.input(MB, MS, mix.size(), P), mix, 1e-3);
}
static void delta(Rig& r, uint32_t T) {
    const bool P = T > 8; const std::string tag = " " + std::to_string(T) + " tokens"; const V xq = rnd(size_t(T) * W), sc = rnd(3 * W), cw = rnd(W * 4, .5f), ab = rnd(T * 128), dt = rnd(NV, .5f), ng = rnd(128, .5f), z = rnd(size_t(T) * NV * 128), s0 = rnd(size_t(NV) * 16384, .1f); V sa = rnd(NV, .3f); for (auto& x : sa) x = -std::fabs(x);
    D c(size_t(T) * W), S(s0.begin(), s0.end()), y(size_t(T) * NV * 128), o(y.size());
    for (uint32_t t = 0; t < T; t++) { for (uint32_t i = 0; i < W; i++) { double a = 0; for (uint32_t k = 0; k < 4; k++) a += double(cw[size_t(i) * 4 + k]) * (t + k >= 3 ? xq[size_t(t + k - 3) * W + i] : sc[size_t(t + k) * W + i]); c[size_t(t) * W + i] = a * sig(a); } for (uint32_t h = 0; h < 32; h++) { double e = 0; double* q = &c[size_t(t) * W + h * 128]; for (int i = 0; i < 128; i++) e += q[i] * q[i]; e = 1 / std::sqrt(e + EPS); for (int i = 0; i < 128; i++) q[i] *= e; } }
    for (uint32_t t = 0; t < T; t++) for (uint32_t h = 0; h < NV; h++) { const double *q = &c[size_t(t) * W + h % 16 * 128], *k = q + 2048, *v = &c[size_t(t) * W + 4096 + h * 128], a = double(ab[t * 128 + 64 + h]) + dt[h], b = sig(ab[t * 128 + h]), gm = std::exp(std::log1p(std::exp(a)) * sa[h]); double e = 0; for (uint32_t j = 0; j < 128; j++) { double* s = &S[size_t(h) * 16384 + j * 128]; double u = 0, w = 0; for (int i = 0; i < 128; i++) { s[i] *= gm; u += s[i] * k[i]; } for (int i = 0; i < 128; i++) { s[i] += k[i] * b * (v[j] - u); w += s[i] * q[i]; } w /= std::sqrt(128.0); y[(size_t(t) * NV + h) * 128 + j] = w; e += w * w; } e = 1 / std::sqrt(e / 128 + EPS); for (uint32_t j = 0; j < 128; j++) { const size_t i = (size_t(t) * NV + h) * 128 + j; o[i] = y[i] * e * ng[j] * sig(z[i]); } }
    const Buffer XQ = r.up(xq), SC = r.up(sc), CW = r.up(cw), AB = r.up(ab), DT = r.up(dt), SA = r.up(sa), NG = r.up(ng), Z = r.up(z), SS = r.up(s0), CO = r.dev(c.size() * 4), O1 = r.dev(y.size() * 4), XB = r.dev(o.size() * 2), XS = r.dev(o.size() / 4), PX = r.dev(8 * W * 4), PC = r.dev(8 * W * 4), PA = r.dev(8 * 512), CT = r.up(std::vector<uint32_t>(64, 0));
    struct { uint32_t ch, nk, T; float eps; uint32_t commit, xs; } pc{W, 16, T, EPS, 1, W}; struct { uint32_t ch, nk, nv, T, commit, as; } pg{W, 16, NV, T, 1, 128}; struct { uint32_t nv; float eps; uint32_t zs, zo; } po{NV, EPS, NV * 128, 0};
    r.d.begin(); if (P) r.d.dispatch(r.ops.get("gdn_conv_p", {4, 24, {}, 64}), {{&XQ}, {&SC}, {&CW}, {&CO}}, &pc, W / 128, T); else r.d.dispatch(r.ops.get("gdn_conv", {6, 24, {}, 64}), {{&XQ}, {&SC}, {&CW}, {&CO}, {&PX}, {&CT}}, &pc, W / 128); r.d.barrier();
    r.d.dispatch(r.ops.get("gdn_step", {11, 24, {}, 64}), {{&CO}, {&SS}, {&AB, 256}, {&AB}, {&DT}, {&SA}, {&O1}, {&PC}, {&PA, 256}, {&PA}, {&CT}}, &pg, 32, NV); r.d.barrier(); r.d.dispatch(r.k("gdn_out_q", 5, 16, 1, 0, P), {{&O1}, {&Z}, {&NG}, {&XB}, {&XS}}, &po, NV, T); r.d.submit();
    chk("delta net convolution" + tag, r.down(CO, c.size()), c, 1e-5); chk("delta net 48 heads" + tag, r.down(O1, y.size()), y, 2e-5); chk("delta net state" + tag, r.down(SS, S.size()), S, 2e-5); chk("delta net output" + tag, r.input(XB, XS, o.size(), P), o, 1e-3);
}
static void attention(Rig& r, uint32_t n, uint32_t T, bool kv4, bool list) {   // 24 query heads on 2 key/value heads; n = positions in the cache before the pass
    const bool P = T > 8; const uint32_t ctx = 4096, bud = list ? 64 : 1u << 20; const V q = rnd(size_t(T) * QH * 256, 4), gt = rnd(size_t(T) * QH * 512); std::vector<uint16_t> kc, vc; std::vector<uint32_t> kq, vq; V k, v;
    if (kv4) { for (auto* b : {&kq, &vq}) { b->resize(2 * size_t(ctx) * 34); for (size_t i = 0; i < b->size(); i++) (*b)[i] = i % 34 < 32 ? uint32_t(g()) : uint32_t(f32_to_f16(.5f + float(g() % 100) * .01f)) * 0x10001u; } } else { k = rnd(2 * size_t(ctx) * 256); v = rnd(2 * size_t(ctx) * 256); kc.resize(k.size()); vc.resize(v.size()); for (size_t i = 0; i < k.size(); i++) { kc[i] = f32_to_f16(k[i]); vc[i] = f32_to_f16(v[i]); k[i] = f16_to_f32(kc[i]); v[i] = f16_to_f32(vc[i]); } }
    std::vector<uint32_t> li(size_t(T) * std::min(bud, 512u)); if (list) for (uint32_t t = 0; t < T; t++) { std::vector<uint32_t> a((n + 1) / 4); std::iota(a.begin(), a.end(), 0u); std::shuffle(a.begin(), a.end(), g); std::sort(a.begin(), a.begin() + bud); std::copy_n(a.begin(), bud, li.begin() + size_t(t) * bud); }
    const Buffer Q = r.up(q), GT = r.up(gt), KC = kv4 ? r.up(kq) : r.up(kc), VC = kv4 ? r.up(vq) : r.up(vc), LI = r.up(li), XB = r.dev(size_t(T) * QH * 512), XS = r.dev(size_t(T) * QH * 64), XF = r.dev(size_t(T) * QH * 1024); std::vector<uint32_t> ct(64, 0); ct[0] = n; const Buffer CT = r.up(ct);
    struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } pa{QH, 12, ctx, 0, bud}; r.d.begin(); r.d.dispatch(r.k(kv4 ? "attn_q12q" : "attn_q12", 8, 20, 0, 64, P), {{&Q}, {&KC}, {&VC}, {&GT}, {&XB}, {&XS}, {&CT}, {&LI}}, &pa, 2, T); r.d.submit(); const V got = r.input(XB, XS, size_t(T) * QH * 256, P);
    const std::string tag = std::string(kv4 ? " 4-bit cache " : " 16-bit cache ") + std::to_string(n) + "+" + std::to_string(T) + (list ? " selected" : "");
    if (kv4) {   // reference: the kernel for 4 heads per key head that the 9B uses, three times. It has no selection
        V all(got.size()); for (uint32_t j = 0; j < 3; j++) { V q3(size_t(T) * 8 * 256), g3(size_t(T) * 8 * 512); for (uint32_t t = 0; t < T; t++) for (uint32_t kh = 0; kh < 2; kh++) for (uint32_t h = 0; h < 4; h++) { std::copy_n(&q[(size_t(t) * QH + kh * 12 + j * 4 + h) * 256], 256, &q3[(size_t(t) * 8 + kh * 4 + h) * 256]); std::copy_n(&gt[(size_t(t) * QH + kh * 12 + j * 4 + h) * 512], 512, &g3[(size_t(t) * 8 + kh * 4 + h) * 512]); }
            const Buffer Q3 = r.up(q3), G3 = r.up(g3); struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } p3{8, 4, ctx, 0, 0}; r.d.begin(); r.d.dispatch(r.k("attn_q4q", 8, 20, 0, 64, P), {{&Q3}, {&KC}, {&VC}, {&G3}, {&XB}, {&XS}, {&CT}, {&LI}}, &p3, 2, T); r.d.submit(); const V o = r.input(XB, XS, size_t(T) * 8 * 256, P); for (uint32_t t = 0; t < T; t++) for (uint32_t kh = 0; kh < 2; kh++) for (uint32_t h = 0; h < 4; h++) std::copy_n(&o[(size_t(t) * 8 + kh * 4 + h) * 256], 256, &all[(size_t(t) * QH + kh * 12 + j * 4 + h) * 256]); }
        chk("attention 12 heads" + tag, got, D(all.begin(), all.end()), 1e-3); return;
    }
    D ref(got.size()); for (uint32_t t = 0; t < T; t++) for (uint32_t h = 0; h < QH; h++) {
        const uint32_t last = n + t + 1; std::vector<uint32_t> at; if (last / 4 > bud) { for (uint32_t i = 0; i < bud; i++) for (uint32_t j = 0; j < 4; j++) at.push_back(li[size_t(t) * bud + i] * 4 + j); for (uint32_t j = last / 4 * 4; j < last; j++) at.push_back(j); } else for (uint32_t j = 0; j < last; j++) at.push_back(j);
        const size_t kb = size_t(h / 12) * ctx * 256; D s(at.size()); double mx = -1e300, zz = 0; for (size_t i = 0; i < at.size(); i++) { for (int e = 0; e < 256; e++) s[i] += double(q[(size_t(t) * QH + h) * 256 + size_t(e)]) * k[kb + size_t(at[i]) * 256 + size_t(e)]; s[i] /= 16; mx = std::max(mx, s[i]); } double* o = &ref[(size_t(t) * QH + h) * 256];
        for (size_t i = 0; i < at.size(); i++) { const double w = std::exp(s[i] - mx); zz += w; for (int e = 0; e < 256; e++) o[e] += w * v[kb + size_t(at[i]) * 256 + size_t(e)]; } for (int e = 0; e < 256; e++) o[e] = o[e] / zz * sig(gt[(size_t(t) * QH + h) * 512 + 256 + size_t(e)]);
    }
    chk("attention 12 heads" + tag, got, ref, 1e-3);
}
static void experts(Rig& r, uint32_t T, uint32_t tg, uint32_t tu) {   // router, both matrix paths, sum: 16 real experts of 640 x 2560 behind 512 table entries
    const bool P = T > 8, two = tg != tu; const std::string tag = " " + std::to_string(T) + " tokens, gate " + tile_format(tg)->tag + " up " + tile_format(tu)->tag; const uint32_t E = 16; const uint64_t gb = tile_format(tg)->bytes * FF * 10, ub = tile_format(tu)->bytes * FF * 10, db = tile_format(G_Q2_0)->bytes * N * 3, size = (gb + ub + db + 255) / 256 * 256;
    const auto a = blocks(tg, uint64_t(E) * FF * N), b = blocks(tu, uint64_t(E) * FF * N), c = blocks(G_Q2_0, uint64_t(E) * FF * N); std::vector<uint32_t> pk(size * E / 4);
    for (uint64_t e = 0; e < E; e++) { uint32_t* o = pk.data() + e * size / 4; for (uint64_t i = 0; i < 10; i++) { tile_pack(tg, a.data() + a.size() / E * e, i * 64, 64, N, o + i * gb / 40); tile_pack(tu, b.data() + b.size() / E * e, i * 64, 64, N, o + gb / 4 + i * ub / 40); } for (uint64_t i = 0; i < 40; i++) tile_pack_wide(G_Q2_0, c.data() + c.size() / E * e, i * 64, 64, FF, o + (gb + ub) / 4 + i * db / 160); }
    const Buffer X = r.up(pk); std::vector<uint64_t> tab(EX); for (uint32_t i = 0; i < EX; i++) tab[i] = r.d.address(X) + size * (i * 7 % E); const Buffer TB = r.up(tab), US = r.dev(EX * 4);
    const V x = rnd(size_t(T) * N), rl = rnd(size_t(T) * (EX + 1)), sh = rnd(size_t(T) * N, .1f), sg = rnd(size_t(T) * FF), su = rnd(size_t(T) * FF); const size_t I = size_t(T) * USED;
    std::vector<uint32_t> ids(I); D wt(size_t(T) * 11), sum(size_t(T) * N), sw(size_t(T) * FP, 0.0);
    for (uint32_t t = 0; t < T; t++) {
        std::vector<uint32_t> o(EX); std::iota(o.begin(), o.end(), 0u); const float* l = &rl[size_t(t) * (EX + 1)]; std::stable_sort(o.begin(), o.end(), [&](uint32_t i, uint32_t j) { return l[i] > l[j]; }); double z = 0; for (uint32_t e = 0; e < USED; e++) z += std::exp(double(l[o[e]])); for (uint32_t e = 0; e < USED; e++) { ids[t * USED + e] = o[e]; wt[t * 11 + e] = std::exp(double(l[o[e]])) / z; } wt[t * 11 + 10] = sig(l[EX]);
        const V xt(x.begin() + ptrdiff_t(size_t(t) * N), x.begin() + ptrdiff_t(size_t(t + 1) * N)); for (uint32_t i = 0; i < FF; i++) sw[size_t(t) * FP + i] = double(sg[size_t(t) * FF + i]) * sig(sg[size_t(t) * FF + i]) * su[size_t(t) * FF + i]; for (uint32_t i = 0; i < N; i++) sum[size_t(t) * N + i] = wt[t * 11 + 10] * sh[size_t(t) * N + i];
        for (uint32_t e = 0; e < USED; e++) { const uint64_t q = o[e] * 7 % E; const D ga = matmul(tg, a.data() + a.size() / E * q, FF, N, xt, N, 1), u = matmul(tu, b.data() + b.size() / E * q, FF, N, xt, N, 1); V m(FF); for (uint32_t i = 0; i < FF; i++) m[i] = float(ga[i] * sig(ga[i]) * u[i]); const D y = matmul(G_Q2_0, c.data() + c.size() / E * q, N, FF, m, FF, 1); for (uint32_t i = 0; i < N; i++) sum[size_t(t) * N + i] += wt[t * 11 + e] * y[i]; }
    }
    const Buffer XX = r.up(x), XB = r.dev(x.size() * 2), XS = r.dev(x.size() / 4), RL = r.up(rl), ID = r.dev(I * 4), WT = r.dev(wt.size() * 4), YE = r.dev(I * FF * 8), XE = r.dev(I * FP * 2), XES = r.dev(I * FP / 4), YD = r.dev(I * N * 4), SH = r.up(sh), Y = r.dev(sum.size() * 4), SG = r.up(sg), SU = r.up(su), SB = r.dev(sw.size() * 2), SS = r.dev(sw.size() / 4), LI = r.dev(I * 4), UN = r.dev((I / 16 + EX) * 16), AR = r.dev(256);
    const uint32_t il = 0, bl = T * FP / 32, n = uint32_t(I); for (uint32_t t : {tg, tu, uint32_t(G_Q2_0)}) r.ops.book(t, true); r.d.begin(); r.d.fill(US, 0); r.d.barrier(); r.put(XX, XB, XS, x.size(), P);
    r.d.dispatch(r.ops.get("moe_top_fn", {4, 4, {}, 64}), {{&RL}, {&ID}, {&WT}, {&US}}, &il, T); r.d.dispatch(r.k("swiglu_q_fn", 4, 4, 0, 64, P), {{&SG}, {&SU}, {&SB}, {&SS}}, &bl, (bl + 63) / 64); r.d.barrier();
    if (!P) {
        const auto ex = [&](uint32_t t, uint32_t rows, uint32_t K, uint64_t off, uint32_t per, const Buffer& xb, const Buffer& xs, const Buffer& y, uint32_t yst, uint64_t yo) { struct { uint32_t rows, sb, xst, yst, first, off, per; } p{rows, K / 256, K / 32, yst, 0, uint32_t(off), per}; const uint32_t s = split_of(t, K / 256, 1); const Buffer* bk = r.ops.book(t, true); r.d.dispatch(r.ops.get("me_" + expert_tag(t), {6, 28, {s, 0u, 64 * s}, 64}), std::vector<Bind>{{&TB}, {&xb}, {&xs}, {&y, yo}, {&ID}, {bk}}, &p, rows / 64, n); };
        ex(tg, two ? FF : 2 * FF, N, 0, USED, XB, XS, YE, 2 * FF, 0); if (two) ex(tu, FF, N, gb, USED, XB, XS, YE, 2 * FF, FF * 4); r.d.barrier(); r.d.dispatch(r.k("moe_act_fn", 3, 0, 0, 0, P), {{&YE}, {&XE}, {&XES}}, nullptr, n); r.d.barrier(); ex(G_Q2_0, N, FP, gb + ub, 1, XE, XES, YD, N, 0);
    } else {
        r.d.dispatch(r.ops.get("moe_sort_fn", {4, 4, {}, 0}), {{&ID}, {&LI}, {&UN}, {&AR}}, &n, 1); r.d.barrier();
        const auto big = [&](uint32_t t, uint32_t rows, uint32_t K, uint64_t off, uint32_t per, const Buffer& xb, const Buffer& y, uint64_t arg, uint64_t yo) { struct { uint32_t rows, sb, first, off, per; } p{rows, K / 256, 0, uint32_t(off), per}; const uint32_t s = split_big(K / 256); r.d.dispatch_indirect(r.ops.get("mm_moe_" + expert_tag(t), {6, 20, {s, 32 * s}, 32}), std::vector<Bind>{{&TB}, {&xb}, {&LI}, {&UN}, {&y, yo}, {r.ops.book(t, true)}}, &p, AR, arg); };
        big(tg, 2 * FF, N, 0, USED, XB, YE, two ? 24 : 0, 0); if (two) big(tu, 2 * FF, N, gb, USED, XB, YE, 24, FF * 4); r.d.barrier(); r.d.dispatch(r.k("moe_act_fn", 3, 0, 0, 0, P), {{&YE}, {&XE}, {&XES}}, nullptr, n); r.d.barrier(); big(G_Q2_0, N, FP, gb + ub, 1, XE, YD, 12, 0);
    }
    r.d.barrier(); r.d.dispatch(r.ops.get("moe_sum_fn", {4, 0, {}, 0}), {{&YD}, {&WT}, {&SH}, {&Y}}, nullptr, T); r.d.submit();
    std::vector<uint32_t> gi(I), us(EX), want(EX, 0); r.d.download(ID, gi.data(), I * 4); r.d.download(US, us.data(), EX * 4); for (auto i : ids) want[i]++; chk("router 10 of 512" + tag, gi == ids); chk("use counts" + tag, us == want); chk("router weights" + tag, r.down(WT, wt.size()), wt, 1e-5); chk("shared expert input, padded" + tag, r.input(SB, SS, sw.size(), P), sw, 1e-3); chk("expert layer" + tag, r.down(Y, sum.size()), sum, P ? 5e-3 : 1e-3);
}
static void table(Rig& r, uint32_t T) {   // gate and convolution of the n-gram layer; the ring starts at position 5
    const uint32_t RING = 2048, pos = 5; const V res = rnd(size_t(T) * W), key = rnd(size_t(T) * W), val = rnd(size_t(T) * N), nk = rnd(W), nq = rnd(W), nc = rnd(W), cw = rnd(W * 4, .5f); V ring0(size_t(RING) * W, 0.f); { const V z = rnd(size_t(pos) * W); std::copy(z.begin(), z.end(), ring0.begin()); }
    D R1(res.begin(), res.end()), H(size_t(pos + T) * W); for (size_t i = 0; i < size_t(pos) * W; i++) H[i] = ring0[i];
    for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < 4; s++) { const size_t o = (size_t(t) * 4 + s) * N, w = size_t(s) * N; double a = 0, b = 0, d = 0, e = 0; for (uint32_t i = 0; i < N; i++) { a += double(key[o + i]) * key[o + i]; b += double(res[o + i]) * res[o + i]; } a = 1 / std::sqrt(a / N + EPS); b = 1 / std::sqrt(b / N + EPS); for (uint32_t i = 0; i < N; i++) d += key[o + i] * a * nk[w + i] * res[o + i] * b * nq[w + i]; d /= std::sqrt(double(N)); const double gt = sig((d < 0 ? -1 : 1) * std::sqrt(std::max(std::fabs(d), 1e-6))); for (uint32_t i = 0; i < N; i++) { const double v = val[size_t(t) * N + i] * gt; R1[o + i] += v; e += v * v; } e = 1 / std::sqrt(e / N + EPS); for (uint32_t i = 0; i < N; i++) H[(size_t(pos + t) * 4 + s) * N + i] = val[size_t(t) * N + i] * gt * e * nc[w + i]; }
    for (uint32_t t = 0; t < T; t++) for (uint32_t c = 0; c < W; c++) { double a = 0; for (uint32_t j = 0; j < 4; j++) if (pos + t >= (3 - j) * 3) a += cw[size_t(c) * 4 + j] * H[size_t(pos + t - (3 - j) * 3) * W + c]; R1[size_t(t) * W + c] += a * sig(a); }
    std::vector<uint32_t> ct(64, 0); ct[0] = pos; const Buffer R = r.up(res), K = r.up(key), VL = r.up(val), NK = r.up(nk), NQ = r.up(nq), NC = r.up(nc), RG = r.up(ring0), CW = r.up(cw), CT = r.up(ct); struct { float eps; uint32_t ring; } pg{EPS, RING};
    r.d.begin(); r.d.dispatch(r.ops.get("ple_gate_fn", {8, 8, {}, 64}), {{&R}, {&K}, {&VL}, {&NK}, {&NQ}, {&NC}, {&RG}, {&CT}}, &pg, 4, T); r.d.barrier(); r.d.dispatch(r.ops.get("ple_conv_fn", {4, 4, {}, 0}), {{&R}, {&RG}, {&CW}, {&CT}}, &RING, 4, T); r.d.submit(); chk("n-gram layer " + std::to_string(T) + " tokens", r.down(R, R1.size()), R1, 1e-5);
}
int main(int, char** argv) {
    try {
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/")); Device d(dir + "/shaders");
        for (uint32_t T : {1u, 3u, 8u, 20u}) { Rig r(d); mixer(r, T); delta(r, T); table(r, T); }
        for (bool q : {false, true}) for (uint32_t T : {1u, 8u, 20u}) { Rig r(d); attention(r, 700, T, q, false); if (!q) attention(r, 1501, T, false, true); }
        for (uint32_t T : {1u, 3u, 20u}) { Rig r(d); experts(r, T, G_IQ2_XXS, G_IQ2_XXS); experts(r, T, G_IQ2_S, G_IQ2_S); experts(r, T, G_IQ2_S, G_IQ2_XXS); }
        { Rig r(d); matrices(r); }
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    std::printf("failed: %d\n", bad); return bad ? 1 : 0;
}
