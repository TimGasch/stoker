#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "inkling.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
namespace rx {
Inkling::Inkling(Device& d, const ModelOpts& o) : d_(d), ops_(d), f_(o.path), ex_(d) {
    const double t0 = now(); ctx = (o.ctx + 1023) / 1024 * 1024; PMAX = std::clamp((o.pass ? o.pass : 512u) / 64 * 64, 64u, 1024u); const auto num = [&](const char* k, double def = 0) { return f_.num(std::string("inkling2_loop.") + k, def); };
    np_ = uint32_t(num("block_count")); start_ = uint32_t(num("loop.start")); end_ = uint32_t(num("loop.end")); passes_ = uint32_t(num("loop.count")); win_ = uint32_t(num("attention.sliding_window")); scale_ = float(num("expert_weights_scale", 1)); cap_ = float(num("final_logit_softcapping")); tq_ = float(num("attention.qk_clip")); tr_ = float(num("attention.relative_clip")); lfloor_ = float(num("attention.log_scale_floor")); lalpha_ = float(num("attention.log_scale_alpha"));
    if (num("embedding_length") != N || num("attention.key_length") != HD || num("expert_count") != EX || num("expert_used_count") != 8 || num("expert_feed_forward_length") != FF || num("shortconv.l_cache") != 4 || num("attention.relative_length") != 16 || num("attention.relative_extent") != 1024 || num("attn_res.block_size") != 6 || num("loop.gate_rank") != 64 || num("activation.situ_beta") != 4 || num("activation.situ_linear_beta") != 25 || num("loop.varying") != 0 || start_ != 6 || end_ != 18 || passes_ < 2) throw std::runtime_error("unsupported inkling2_loop geometry");
    for (double x : f_.kv.at("inkling2_loop.attention.head_count").nums) if (x != NH) throw std::runtime_error("unsupported head count"); for (double x : f_.kv.at("inkling2_loop.attention.head_count_kv").nums) if (x != KH) throw std::runtime_error("unsupported head count");
    emb_ = &f_.get("token_embd.weight"); rows_ = uint32_t(emb_->ne[1]); vocab = uint32_t(num("vocab_size_unpadded", rows_)); uint64_t& wb = stats.weight_bytes; const auto dev = [&](uint64_t b) { return d_.alloc(b, Mem::Device); }; L_.resize(np_); const auto& pat = f_.kv.at("inkling2_loop.attention.sliding_window_pattern").nums;
    for (uint32_t i = 0; i < np_; i++) {
        Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + "."; const auto mat = [&](const char* n) { return ops_.load(f_.get(p + n), wb); }; const auto vec = [&](const char* n) { return ops_.load_f32(f_.get(p + n), wb); }; const auto half = [&](const char* n) { return ops_.load_f16(f_.get(p + n), wb); };
        const auto ones = [&](const char* n, uint32_t c) { if (f_.find(p + n)) return vec(n); std::vector<float> v(c, 1.f); Buffer b = dev(c * 4); d_.upload(b, v.data(), c * 4); return b; };
        l.swa = pat.at(i) != 0; l.q = mat("attn_q.weight"); l.k = mat("attn_k.weight"); l.v = mat("attn_v.weight"); l.gate = mat("attn_gate.weight"); l.out = mat("attn_output.weight"); l.rel = mat("attn_rel.weight");
        if (l.swa) l.an[0] = vec("attn_norm.weight"); else { l.an[0] = vec("attn_q_inp_norm.weight"); l.an[1] = vec("attn_k_inp_norm.weight"); l.an[2] = vec("attn_v_inp_norm.weight"); l.kd = half("attn_k_conv_proj.weight"); l.vd = half("attn_v_conv_proj.weight"); }
        if (f_.find(p + "attn_res_query.weight")) l.qr = vec("attn_res_query.weight"); l.fr = vec("ffn_res_query.weight"); l.fn = vec("ffn_norm.weight"); l.qc = vec("attn_q_clip.weight"); l.rc = vec("attn_rel_clip.weight"); l.rb = vec("attn_rel_bias.weight"); l.sink = half("attn_sink_proj.weight");
        l.kc = vec("attn_k_conv.weight"); l.vc = vec("attn_v_conv.weight"); l.pc = vec("attn_post_conv.weight"); l.fc = vec("ffn_post_conv.weight"); l.router = vec("ffn_gate_inp.weight"); l.bias = vec("exp_probs_b.bias"); l.s1 = ones("ffn_gate_up_exps.scale", EX); l.s2 = ones("ffn_down_exps.scale", EX);
        if (i >= start_ && i < end_) { l.msg = vec("loop_msg_query.weight"); const char* c[4] = {"q", "k", "v", "ffn"}; for (int j = 0; j < 4; j++) { const std::string s = std::string("loop_") + c[j] + "_ctrl_"; l.down[j] = vec((s + "down.weight").c_str()); l.gain[j] = vec((s + "gain.weight").c_str()); l.forget[j] = vec((s + "forget.weight").c_str()); l.hd[j] = half((s + "down.weight").c_str()); l.hg[j] = half((s + "gain.weight").c_str()); l.hf[j] = half((s + "forget.weight").c_str()); } }
        const Tensor &g = f_.get(p + "ffn_gate_up_exps.weight"), &q = f_.get(p + "ffn_down_exps.weight"); if (!tile_format(g.type) || !tile_format(q.type)) throw std::runtime_error(p + "*_exps: format " + std::to_string(g.type) + "/" + std::to_string(q.type) + " is not supported"); l.gu = g.type; l.dn = q.type; ops_.book(l.gu, true); ops_.book(l.dn, true); l.gub = tile_format(l.gu)->bytes * 64 * 9 * 36;
    }
    onorm_ = ops_.load_f32(f_.get("output_norm.weight"), wb); oq_ = ops_.load_f32(f_.get("output_res_query.weight"), wb); head_ = ops_.load(f_.get("output.weight"), wb); { const Tensor& t = f_.get("token_embd_norm.weight"); tnorm_.resize(N); dequant_row(t.type, t.data, tnorm_.data(), N); }
    const auto run = [&](uint32_t ip, uint32_t ps) { Run r; r.ip = ip; r.pass = ps; r.ring = L_[ip].swa ? std::min(ctx, win_ + PMAX) : ctx; for (Buffer* b : {&r.kc, &r.vc}) { *b = dev(uint64_t(KH) * r.ring * HD * 2); stats.state_bytes += b->size; } for (Buffer& b : r.st) { b = dev(CH * 12); stats.state_bytes += b.size; } R_.push_back(r); };
    for (uint32_t i = 0; i < end_; i++) run(i, 0); for (uint32_t s = 1; s < passes_; s++) for (uint32_t i = start_; i < end_; i++) run(i, s); for (uint32_t i = end_; i < np_; i++) run(i, 0);
    const uint64_t T = PMAX, I = T * 8, V = T * N * 4; const struct { Buffer* b; uint64_t n; } B[] = {{&h_, V}, {&pre_, V}, {&nb_, V * 6}, {&m_, V * 4}, {&m2_, V * 4}, {&ms_, V * 4}, {&g_, T * 256 * 3}, {&z_, V * 3}, {&gh_, T * 128 * 3}, {&gy_, V * 3}, {&fy_, V * 3}, {&f0_, V * 3}, {&xb_, T * N * 2 * 3}, {&xs_, T * N / 4 * 3}, {&xo_, T * 3072 * 2}, {&xos_, T * 3072 / 4}, {&qa_, T * 3072 * 4}, {&ka_, T * 1024 * 4}, {&va_, T * 1024 * 4}, {&ga_, T * 3072 * 4}, {&ra_, T * 384 * 4}, {&sk_, T * 96}, {&kd_, T * 128}, {&vd_, T * 128}, {&qn_, T * 3072 * 4}, {&rn_, T * 384 * 4}, {&y_, V},
        {&rl_, T * 512}, {&id_, I * 4}, {&wt_, I * 4}, {&ye_, I * N * 4}, {&xe_, I * 1280 * 2}, {&xes_, TMAX * 8 * 320}, {&yd_, I * N * 4}, {&slist_, I * 4}, {&unit_, (I / 16 + EX + 1) * 16}, {&args_, 256}, {&lg_, uint64_t(TMAX) * rows_ * 4}, {&am_, TMAX * 1024}, {&pb_, uint64_t(TMAX) * KH * 128 * 3 * 65 * 8}}; for (auto& b : B) *b.b = dev(b.n);
    em_ = d_.alloc(V, Mem::DeviceMapped); ctl_ = d_.alloc((16 + T) * 4 + 256, Mem::DeviceMapped); logits_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::HostRead); ids_ = d_.alloc(256, Mem::HostRead);
    long_ = std::make_unique<LongAttn>(d_, ops_, "ink", NH, HD, PMAX, ctx); d_.begin(); for (auto& r : R_) for (Buffer* b : {&r.kc, &r.vc}) d_.fill(*b, 0); d_.submit();
    Experts::Spec E; E.per = EX; E.used = 8; for (auto& l : L_) E.size.push_back((l.gub + tile_format(l.dn)->bytes * 64 * 5 * 36 + 255) / 256 * 256); if (!o.usage.empty()) { std::ifstream u(o.usage); double x; while (u >> x) E.use.push_back(x); }
    const double total = std::getenv("RX_VRAM_TOTAL") ? std::min(12.2, atof(std::getenv("RX_VRAM_TOTAL"))) * 1e9 : 11.2e9;/* the driver adds about 1.3 GB for this model: many small buffers, recorded passes */ E.room = std::min(double(d_.vram_budget()) - 1.6e9, total - double(d_.allocated())); if (o.vram_gb > 0) E.room = std::min(E.room, o.vram_gb * 1e9);
    E.pack = [&](uint32_t i, uint32_t e, uint32_t* dst) {
        const Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + ".ffn_"; const Tensor &g = f_.get(p + "gate_up_exps.weight"), &q = f_.get(p + "down_exps.weight"); const uint64_t tg = tile_format(l.gu)->bytes * 64 * 9 / 4, td = tile_format(l.dn)->bytes * 64 * 5 / 4;
        for (uint32_t t = 0; t < 36; t++) { tile_pack_wide(l.gu, g.data + uint64_t(e) * N * row_bytes(l.gu, N), t * 64, 64, N, dst + tg * t); tile_pack_wide(l.dn, q.data + uint64_t(e) * N * row_bytes(l.dn, FF), t * 64, 64, FF, dst + l.gub / 4 + td * t); }
    };
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); ex_.load(E); wb += ex_.vram_bytes; stats.host_bytes = ex_.host_bytes; SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); reset(); stats.load_s = now() - t0;
}
Inkling::~Inkling() {
    for (auto& r : rec_) d_.free(r.second); for (auto& s : snap_) d_.free(s.b); for (auto& r : R_) for (Buffer* b : {&r.kc, &r.vc, &r.st[0], &r.st[1]}) d_.free(*b);
    for (auto& l : L_) { for (Mat* m : {&l.q, &l.k, &l.v, &l.gate, &l.out, &l.rel}) d_.free(m->b); for (Buffer* b : {&l.an[0], &l.an[1], &l.an[2], &l.fn, &l.qr, &l.fr, &l.qc, &l.rc, &l.rb, &l.sink, &l.kc, &l.vc, &l.pc, &l.fc, &l.kd, &l.vd, &l.router, &l.bias, &l.s1, &l.s2, &l.msg}) d_.free(*b); for (int j = 0; j < 4; j++) for (Buffer* b : {&l.down[j], &l.gain[j], &l.forget[j], &l.hd[j], &l.hg[j], &l.hf[j]}) d_.free(*b); }
    d_.free(head_.b); for (Buffer* b : {&onorm_, &oq_, &h_, &pre_, &nb_, &m_, &m2_, &ms_, &g_, &z_, &gh_, &gy_, &fy_, &f0_, &xb_, &xs_, &xo_, &xos_, &qa_, &ka_, &va_, &ga_, &ra_, &sk_, &kd_, &vd_, &qn_, &rn_, &y_, &rl_, &id_, &wt_, &ye_, &xe_, &xes_, &yd_, &slist_, &unit_, &args_, &em_, &ctl_, &lg_, &logits_, &ids_, &am_, &pb_}) d_.free(*b);
}
void Inkling::reset() { pos = 0; toks_.clear(); d_.begin(); for (auto& r : R_) for (Buffer& b : r.st) d_.fill(b, 0); d_.submit(); }
void Inkling::step(const char* n) { d_.barrier(); if (profile) { marks_.push_back({n, ops_.read, d_.stamp()}); ops_.read = 0; } }
void Inkling::hash(const char* n, uint32_t e, const Buffer& b, uint64_t c) { std::vector<float> v(c); d_.submit(); d_.download(b, v.data(), c * 4); double s = 0, q = 0; for (float x : v) { s += x; q += double(x) * x; } std::fprintf(stderr, "  %-12s %2u sum %14.6f  rms %12.6f  first %.5f %.5f %.5f  last %.5f\n", n, e, s, std::sqrt(q / double(c)), v[0], v[1], v[2], v[c - 1]); d_.begin(); }
void Inkling::mix(const std::vector<uint32_t>& s, bool use_h, const Buffer& q, uint32_t nq, const Buffer& out, uint32_t T) { struct { uint32_t slots, T; } p{0, T}; for (size_t i = 0; i < s.size(); i++) p.slots |= s[i] << (4 * i); d_.dispatch(ops_.get("in_mix", {4, 8, {nq, uint32_t(s.size()), uint32_t(use_h)}, 64}), {{&h_}, {&nb_}, {&q}, {&out}}, &p, T); step("mix"); }
void Inkling::ctl(Layer& l, uint32_t c0, uint32_t n, const std::vector<Bind>& cur, uint32_t T) {
    const uint64_t gb = uint64_t(PMAX) * 256, ny = uint64_t(PMAX) * N * 4; const auto each = [&](const auto& f) { for (uint32_t j = 0; j < n; j++) f(j, c0 + j); d_.barrier(); }; const auto msg = [&](uint32_t c) { return at(ms_, c, T, 16); }; const auto out = [&](uint32_t j) { return at(m2_, j, T, 16); };
    if (T <= TMAX) {
        for (const char* k : {"in_ctl0", "in_ctl1"}) each([&](uint32_t j, uint32_t c) { d_.dispatch(ops_.get(k, {7, 0, {}, k[6] == '0' ? 64u : 0u}), {cur[j], msg(c), {&l.down[c]}, {&l.gain[c]}, {&l.forget[c]}, {&g_, j * gb}, out(j)}, nullptr, k[6] == '0' ? 4 : 9, T); });
    } else {                                                      // matrix cores
        const uint32_t Tg = (T + 63) / 64; struct { uint32_t K, rows; } pd{2 * N, 64}, pg{64, N}; const Kernel& mm = ops_.get("mm_f16", {3, 8, {}, 32}); const auto z = [&](uint32_t j) { return Bind{&z_, j * uint64_t(PMAX) * N * 4}; };
        each([&](uint32_t j, uint32_t c) { d_.dispatch(ops_.get("in_ctlx", {7, 0, {}, 64}), {cur[j], msg(c), {&l.down[c]}, {&l.gain[c]}, {&l.forget[c]}, {&g_}, z(j)}, nullptr, 1, T); });
        each([&](uint32_t j, uint32_t c) { d_.dispatch(mm, {{&l.hd[c]}, z(j), {&g_, j * gb}}, &pd, 1, Tg); });
        each([&](uint32_t j, uint32_t) { const uint32_t nv = T * 64; d_.dispatch(ops_.get("nc_half", {2, 0, {}, 0}), {{&g_, j * gb}, {&gh_, j * gb / 2}}, nullptr, (nv + 255) / 256); });
        each([&](uint32_t j, uint32_t c) { d_.dispatch(mm, {{&l.hg[c]}, {&gh_, j * gb / 2}, {&gy_, j * ny}}, &pg, N / 64, Tg); d_.dispatch(mm, {{&l.hf[c]}, {&gh_, j * gb / 2}, {&fy_, j * ny}}, &pg, N / 64, Tg); });
        each([&](uint32_t j, uint32_t c) { d_.dispatch(ops_.get("in_ctly", {7, 0, {}, 0}), {cur[j], msg(c), {&l.down[c]}, {&gy_, j * ny}, {&fy_, j * ny}, {&g_}, out(j)}, nullptr, 9, T); });
    }
    step("messages");
}
void Inkling::prep(Bind x, const Buffer& w, uint32_t slot, uint32_t T, bool fixed) { const bool half = T > TMAX && !fixed; d_.dispatch(ops_.get("in_prep", {5, 0, half ? std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{}, 64}), {x, {&w}, at(xb_, slot, T, 8), at(xs_, slot, T, 1), at(f0_, slot, T, 16)}, nullptr, T); }
void Inkling::conv(Run& r, const Buffer& x, uint32_t first, uint32_t n, uint32_t mode, const Buffer& w, const Buffer* dyn, const Buffer* cache, bool add, uint32_t T) {
    struct { uint32_t first, n, T, add, ring, ds; float lim; } p{first, n, T, add, r.ring, 32u, tq_}; d_.dispatch(ops_.get("in_conv", {8, 28, {mode, uint32_t(dyn != nullptr)}, 64}), {{&x}, {&r.st[cur_]}, {&r.st[1 - cur_]}, {&w}, {dyn ? dyn : &kd_}, {&h_}, {cache ? cache : &r.kc}, {&ctl_}}, &p, n / 128, T);
}
void Inkling::moe(Layer& l, uint32_t e, uint32_t T) {
    const bool P = T > TMAX; const uint32_t n = T * 8, il = R_[e].ip; struct { uint32_t K, s; } pr{N, EX}; d_.dispatch(ops_.get("mv_f32", {3, 8, {}, 64}), {{&l.router}, {&f0_}, {&rl_}}, &pr, EX, T); step("moe route"); struct { uint32_t layer; float scale; } pt{il, scale_}; d_.dispatch(ops_.get("in_top", {6, 8, {}, 64}), {{&rl_}, {&l.bias}, {&l.s2}, {&id_}, {&wt_}, {&ex_.use}}, &pt, T); step("moe route");
    const auto ex = [&](uint32_t type, uint32_t K, uint32_t off, uint32_t per, const Buffer& x, const Buffer& xs, const Buffer& y, uint64_t arg) {
        const std::string tag = expert_tag(type); const Buffer* g = ops_.book(type, true); const uint32_t nb = g ? 6u : 5u; std::vector<Bind> v;
        if (P) { struct { uint32_t rows, sb, first, off, per; } p{N, K / 256, il * EX, off, per}; const uint32_t s = split_big(K / 256); v = {{&ex_.table2}, {&x}, {&slist_}, {&unit_}, {&y}}; if (g) v.push_back({g}); d_.dispatch_indirect(ops_.get("mm_moe_" + tag, {nb, 20, {s, 32 * s}, 32}), v, &p, args_, arg); return; }
        struct { uint32_t rows, sb, xst, yst, first, off, per; } p{N, K / 256, K / 32, N, il * EX, off, per}; const uint32_t s = split_of(type, K / 256, 1); v = {{&ex_.table}, {&x}, {&xs}, {&y}, {&id_}}; if (g) v.push_back({g}); d_.dispatch(ops_.get("me_" + tag, {nb, 28, type == G_Q6_K ? std::vector<uint32_t>{s, 64 * s} : std::vector<uint32_t>{s, 0u, 64 * s}, 64}), v, &p, N / 64, n);
    };
    if (P) { d_.dispatch(ops_.get("moe_sort_in", {4, 4, {}, 0}), {{&id_}, {&slist_}, {&unit_}, {&args_}}, &n, 1); if (async_) d_.compute_part(e, false); else for (auto& c : ex_.cold(il)) d_.copy(*c.src, *c.dst, c.n, c.so, c.dof); step("experts copy"); }
    ex(l.gu, N, 0, 8, xb_, xs_, ye_, 0); step("experts gate+up"); d_.dispatch(ops_.get("in_act", {5, 0, P ? std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{}, 0}), {{&ye_}, {&id_}, {&l.s1}, {&xe_}, {&xes_}}, nullptr, n); step("moe act"); ex(l.dn, 1280, uint32_t(l.gub), 1, xe_, xes_, yd_, 12); step("experts down");
    if (P && async_) { d_.compute_part(e + 1, false); if (e + 1 < R_.size()) d_.copy_part(ex_.cold(R_[e + 1].ip), 2 * (e + 1)); }
    const uint32_t c = N; d_.dispatch(ops_.get("gm_sum", {3, 4, {}, 0}), {{&yd_}, {&wt_}, {&y_}}, &c, (N + 255) / 256, T); step("moe sum");
}
// Slots of nb_: 0 input of layer 0, 1 input of the core, 2 and 3 middle of the core (this pass and the one before, in turns), 4 output of the core, 5 its output again as a block of the tail.
void Inkling::layer(uint32_t e, uint32_t T, std::vector<uint32_t>& blocks) {
    Run& r = R_[e]; Layer& l = L_[r.ip]; const bool loop = r.pass > 0, first = r.ip % 6 == 0; const bool P = T > TMAX; const uint32_t ni = !l.swa || loop ? 3 : 1;
    if (loop) mix(bank_, false, l.msg, 4, ms_, T); if (l.qr.h) mix(blocks, true, l.qr, l.swa ? 1 : 3, m_, T); uint32_t fresh = 0;
    if (first) { fresh = r.ip == 0 ? 0 : r.ip == start_ ? 1 : r.ip < end_ ? 2 + (r.pass & 1) : 5; struct { uint32_t slot, T; } p{fresh, T}; d_.dispatch(ops_.get("in_save", {2, 8, {}, 64}), {{&h_}, {&nb_}}, &p, T); }
    const auto src = [&](uint32_t j) { return l.qr.h ? at(m_, l.swa ? 0 : j, T, 16) : Bind{&h_}; }; if (loop) ctl(l, 0, 3, {src(0), src(1), src(2)}, T);
    for (uint32_t j = 0; j < ni; j++) { const Bind in = src(j); prep(loop ? at(m2_, j, T, 16) : in, l.an[l.swa ? 0 : j], j, T); } step("prepare");
    const uint32_t jk = ni == 3 ? 1 : 0, jv = ni == 3 ? 2 : 0; const Bind x0 = at(xb_, 0, T, 8), s0 = at(xs_, 0, T, 1); ops_.mul_b(l.q, x0, s0, {&qa_}, T); ops_.mul_b(l.gate, x0, s0, {&ga_}, T); ops_.mul_b(l.rel, x0, s0, {&ra_}, T); ops_.mul_b(l.k, at(xb_, jk, T, 8), at(xs_, jk, T, 1), {&ka_}, T); ops_.mul_b(l.v, at(xb_, jv, T, 8), at(xs_, jv, T, 1), {&va_}, T);
    struct { uint32_t K, s; } ps{N, NH}, pd{N, 32u}; d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.sink}, at(f0_, 0, T, 16), {&sk_}}, &ps, NH, T); if (!l.swa) { d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.kd}, at(f0_, 1, T, 16), {&kd_}}, &pd, 32, T); d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.vd}, at(f0_, 2, T, 16), {&vd_}}, &pd, 32, T); } step("attn in");
    conv(r, ka_, 0, 1024, 1, l.kc, l.swa ? nullptr : &kd_, &r.kc, false, T); conv(r, va_, 1024, 1024, 2, l.vc, l.swa ? nullptr : &vd_, &r.vc, false, T); struct { uint32_t full; float tq, tr; } pq{!l.swa, tq_, tr_}; d_.dispatch(ops_.get("in_q", {7, 12, {}, 64}), {{&qa_}, {&l.qc}, {&ra_}, {&l.rc}, {&qn_}, {&rn_}, {&ctl_}}, &pq, NH, T); step("attn conv");
    const uint32_t len = pos + T, slices = P || l.swa || len < 1024 ? 1 : len < 4096 ? 4 : 16; struct { uint32_t ring, win, ss, slices; } pa{r.ring, l.swa ? win_ : 0, NH, slices}; std::vector<Bind> ab{{&qn_}, {&r.kc}, {&r.vc}, {&rn_}, {&l.rb}, {&sk_}, {&ga_}, {&xo_}, {&xos_}, {&ctl_}};
    if (P && !l.swa) long_->run(KH, T, pos, qn_, r.kc, r.vc, ctl_, {{&rn_}, {&l.rb}, {&sk_}}, ga_, xo_, xos_);
    else if (slices > 1) { ab.push_back({&pb_}); d_.dispatch(ops_.get("in_attnp", {11, 16, {}, 64}), ab, &pa, KH, T, slices); d_.barrier(); const uint32_t np = slices * 8; d_.dispatch(ops_.get("in_merge", {4, 4, {}, 0}), {{&pb_}, {&ga_}, {&xo_}, {&xos_}}, &np, NH, T); }
    else d_.dispatch(ops_.get("in_attn", {10, 16, P ? std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{}, 64}), ab, &pa, KH, T);
    step(l.swa ? "attn window" : "attn full");
    ops_.mul(l.out, xo_, xos_, y_, T); step("attn out"); conv(r, y_, 2048, N, 0, l.pc, nullptr, nullptr, !first, T); step("post conv"); if (first) blocks.push_back(fresh);
    mix(blocks, true, l.fr, 1, m_, T); if (loop) ctl(l, 3, 1, {{&m_}}, T); prep(loop ? Bind{&m2_} : Bind{&m_}, l.fn, 0, T); step("prepare"); moe(l, e, T); conv(r, y_, 2048 + N, N, 0, l.fc, nullptr, nullptr, true, T); step("post conv");
}
void Inkling::pass(uint32_t T, bool want) {
    ex_.before(T, T <= TMAX); const double t0 = now(); const bool P = T > TMAX; static const bool dbg = std::getenv("RX_DEBUG_SUMS") != nullptr; static_cast<uint32_t*>(ctl_.map)[0] = pos; for (uint32_t i = 0; i < T; i++) static_cast<float*>(ctl_.map)[16 + i] = 1.f + lalpha_ * std::log(std::max(1.f, float(pos + i + 1) / lfloor_));
    const uint64_t rb = row_bytes(emb_->type, N); std::vector<std::thread> th; const uint32_t nt = P ? 4 : 1; const auto rows = [&](uint32_t w) { std::vector<float> e(N); for (uint32_t i = w; i < T; i += nt) { dequant_row(emb_->type, emb_->data + uint64_t(toks_[pos + i]) * rb, e.data(), N); double s = 0; for (float x : e) s += double(x) * x; const float f = 1.f / std::sqrt(float(s / N) + 1e-6f); float* q = static_cast<float*>(em_.map) + size_t(i) * N; for (uint32_t k = 0; k < N; k++) q[k] = e[k] * f * tnorm_[k]; } };
    if (P) { for (uint32_t w = 0; w < nt; w++) th.emplace_back(rows, w); for (auto& x : th) x.join(); } else rows(0);
    const bool keep = !P && !profile && !dbg; const uint32_t len = pos + T; const uint64_t key = uint64_t(len < 1024 ? 0 : len < 4096 ? 1 : 2) << 8 | T << 2 | cur_ << 1 | uint32_t(want);   // attention takes more workgroups for longer texts
    if (keep) if (auto i = rec_.find(key); i != rec_.end()) { const double w = d_.replay(i->second); gpu_s = d_.between(0, 1); cur_ = 1 - cur_; pos += T; cpu_s = now() - t0 - w; return; }
    async_ = P && !profile && !dbg && !std::getenv("RX_NO_ASYNC"); if (async_) { d_.parts_begin(); d_.copy_part(ex_.cold(0), 0); } else if (keep) d_.begin_static(); else d_.begin(); const uint32_t a = d_.stamp(); d_.copy(em_, h_, uint64_t(T) * N * 4); step("embed");
    std::vector<uint32_t> blocks; const uint64_t V = uint64_t(T) * N * 4; const auto save = [&](uint32_t slot) { struct { uint32_t slot, T; } p{slot, T}; d_.dispatch(ops_.get("in_save", {2, 8, {}, 64}), {{&h_}, {&nb_}}, &p, T); };
    for (uint32_t e = 0; e < R_.size(); e++) {
        const Run& r = R_[e]; if (r.ip == start_ && r.pass == 0) { d_.copy(h_, pre_, V); step("embed"); } else if (r.ip == start_) { save(4); bank_ = {2 + ((r.pass - 1) & 1), 4}; d_.barrier(); d_.copy(pre_, h_, V); step("embed"); blocks = {0}; }
        layer(e, T, blocks); if (dbg) hash("layer", e, h_, uint64_t(T) * N);
    }
    mix(blocks, true, oq_, 1, m_, T); prep({&m_}, onorm_, 0, T, true); step("prepare"); uint32_t nl = T;
    if (!P || want) {
        if (P) nl = 1; const uint64_t r = P ? T - 1 : 0; ops_.mul_at(head_, {&xb_, r * N * 2}, {&xs_, r * N / 4}, {&lg_}, nl, vocab); step("lm head"); if (cap_ > 0) { struct { uint32_t n; float cap; } pc{vocab, cap_}; d_.dispatch(ops_.get("gm_cap", {1, 8, {}, 0}), {{&lg_}}, &pc, (vocab + 63) / 64, nl); d_.barrier(); }
        struct { uint32_t n, dst; } pm{vocab, 0}; d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (vocab + 4095) / 4096, nl); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, nl); if (want) d_.copy(lg_, logits_, uint64_t(nl) * vocab * 4); step("argmax");
    }
    d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); double w; if (async_) { d_.compute_part(R_.size(), true); w = d_.parts_wait(); async_ = false; } else w = d_.submit(); if (keep) rec_[key] = d_.recording();
    if (profile) { uint32_t q = a; for (auto& m : marks_) { auto& x = prof[m.n]; x.first += d_.between(q, m.s); x.second += m.bytes; q = m.s; } marks_.clear(); } gpu_s = d_.between(a, b); cur_ = 1 - cur_; pos += T; cpu_s = now() - t0 - w;
}
void Inkling::eval(const int32_t* t, uint32_t T, bool want) { if (!T || T != batch(T) || pos + T > ctx) throw std::runtime_error("eval: bad batch or context full"); toks_.resize(pos); for (uint32_t i = 0; i < T; i++) { if (t[i] < 0 || uint32_t(t[i]) >= rows_) throw std::runtime_error("token out of range"); toks_.push_back(t[i]); } pass(T, want); }
void Inkling::prefill(const int32_t* t, uint32_t n) {
    if (!n || pos + n > ctx) throw std::runtime_error("prefill: empty prompt or context full"); double g = 0; const double t0 = now(); for (uint32_t i = 0; i < n; i++) if (t[i] < 0 || uint32_t(t[i]) >= rows_) throw std::runtime_error("token out of range");
    static const bool small = std::getenv("RX_SMALL_PASSES") != nullptr; while (n > 24 && !small) { const uint32_t c = std::min(n, PMAX); toks_.resize(pos); toks_.insert(toks_.end(), t, t + c); pass(c, c == n); g += gpu_s; t += c; n -= c; if (n > 48) rest(true); } rest(false);
    while (n) { const uint32_t c = batch(n); eval(t, c, c == n); g += gpu_s; t += c; n -= c; if (!n && c > 1) { static_cast<uint32_t*>(ids_.map)[0] = argmax()[c - 1]; auto* l = static_cast<float*>(logits_.map); std::memcpy(l, l + uint64_t(c - 1) * vocab, uint64_t(vocab) * 4); } }
    gpu_s = g; cpu_s = now() - t0 - g;
}
void Inkling::warmup(uint32_t) { std::vector<int32_t> x(200, 1); for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) for (int i = 0; i < 2; i++) eval(x.data(), k, k == 1); reset(); prefill(x.data(), 200); reset(); ex_.reset(); }
void Inkling::ranges(uint32_t p, const std::function<void(const Buffer&, uint64_t, uint64_t)>& f) const {
    for (auto& r : R_) { f(r.st[cur_], 0, CH * 12); if (r.ring < ctx) { const uint32_t n = std::min(p, win_), a = (p - n) % r.ring, c = std::min(n, r.ring - a); const uint64_t z = HD * 2; for (const Buffer* b : {&r.kc, &r.vc}) for (uint32_t h = 0; h < KH; h++) { if (c) f(*b, (uint64_t(h) * r.ring + a) * z, c * z); if (n > c) f(*b, uint64_t(h) * r.ring * z, (n - c) * z); } } }
}
void Inkling::save(uint32_t s) { Snap& n = snap_[s]; uint64_t o = 0; if (!n.b.h) { uint64_t z = 0; for (auto& r : R_) z += CH * 12 + (r.ring < ctx ? 2ull * KH * win_ * HD * 2 : 0); n.b = d_.alloc(z, Mem::HostRead); } d_.begin(); ranges(pos, [&](const Buffer& b, uint64_t a, uint64_t c) { d_.copy(b, n.b, c, a, o); o += c; }); d_.submit(); n.pos = pos; n.toks = toks_; }
void Inkling::restore(uint32_t s) { Snap& n = snap_[s]; if (!n.b.h) throw std::runtime_error("restore: empty slot"); uint64_t o = 0; d_.begin(); ranges(n.pos, [&](const Buffer& b, uint64_t a, uint64_t c) { d_.copy(n.b, b, c, o, a); o += c; }); d_.submit(); pos = n.pos; toks_ = n.toks; }
}
