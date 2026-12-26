#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "gemma.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
namespace rx {
Gemma::Gemma(Device& d, const ModelOpts& o) : d_(d), ops_(d), f_(o.path), ex_(d) {
    const double t0 = now(); ctx = (o.ctx + 1023) / 1024 * 1024; PMAX = std::clamp((o.pass ? o.pass : 512u) / 64 * 64, 64u, 1024u); const auto num = [&](const char* k, double def = 0) { return f_.num(std::string("gemma4.") + k, def); }; const auto arr = [&](const char* k) -> const std::vector<double>& { return f_.kv.at(std::string("gemma4.") + k).nums; };
    nl_ = uint32_t(num("block_count")); n_ = uint32_t(num("embedding_length")); nff_ = uint32_t(num("feed_forward_length")); heads_ = uint32_t(num("attention.head_count")); win_ = uint32_t(num("attention.sliding_window")); eps_ = float(num("attention.layer_norm_rms_epsilon")); cap_ = float(num("final_logit_softcapping"));
    moe_ = num("expert_count") != 0;
    if (num("attention.key_length") != 512 || num("attention.key_length_swa") != 256 || n_ % 256 || n_ > 8192 || nff_ % 64 || num("embedding_length_per_layer_input") != 0 || num("attention.shared_kv_layers") != 0 || (moe_ && (num("expert_count") != 128 || num("expert_used_count") != 8 || num("expert_feed_forward_length") != 704 || n_ != 2816))) throw std::runtime_error("this gemma4 model is not supported (12B, 26B-A4B and 31B only)"); nfp_ = uint32_t(pad_cols(nff_));
    emb_ = &f_.get("token_embd.weight"); vocab = uint32_t(emb_->ne[1]); uint64_t& wb = stats.weight_bytes; L_.resize(nl_); const auto dev = [&](uint64_t b) { return d_.alloc(b, Mem::Device); };
    for (uint32_t i = 0; i < nl_; i++) {
        Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + "."; const auto mat = [&](const char* n) { return ops_.load(f_.get(p + n), wb); }; const auto vec = [&](const char* n) { return ops_.load_f32(f_.get(p + n), wb); };
        l.swa = arr("attention.sliding_window_pattern").at(i) != 0; l.hd = l.swa ? 256 : 512; l.kvh = uint32_t(arr("attention.head_count_kv").at(i)); l.ring = l.swa ? std::min(ctx, win_ + PMAX) : ctx; if (heads_ / l.kvh % (l.swa ? 2 : 4)) throw std::runtime_error("unsupported head geometry");
        l.q = mat("attn_q.weight"); l.k = mat("attn_k.weight"); if (f_.find(p + "attn_v.weight")) l.v = mat("attn_v.weight"); l.out = mat("attn_output.weight"); l.gate = mat("ffn_gate.weight"); l.up = mat("ffn_up.weight"); l.down = mat("ffn_down.weight");
        l.an = vec("attn_norm.weight"); l.pan = vec("post_attention_norm.weight"); l.fn = vec("ffn_norm.weight"); l.pfn = vec("post_ffw_norm.weight"); l.qn = vec("attn_q_norm.weight"); l.kn = vec("attn_k_norm.weight");
        if (moe_) {
            l.pre2 = vec("pre_ffw_norm_2.weight"); l.post1 = vec("post_ffw_norm_1.weight"); l.post2 = vec("post_ffw_norm_2.weight"); l.rs = vec("ffn_gate_inp.scale"); l.router = vec("ffn_gate_inp.weight"); l.es = vec("ffn_down_exps.scale");
            const Tensor &g = f_.get(p + "ffn_gate_up_exps.weight"), &q = f_.get(p + "ffn_down_exps.weight"); if (!tile_format(g.type) || !tile_format(q.type)) throw std::runtime_error(p + "*_exps: format not supported"); l.gu = g.type; l.dn = q.type; ops_.book(l.gu, true); ops_.book(l.dn, true); l.gub = tile_format(l.gu)->bytes * 64 * 11 * 22;
        }
        if (const Tensor* t = f_.find(p + "layer_output_scale.weight")) dequant_row(t->type, t->data, &l.scale, 1); for (Buffer* b : {&l.kc, &l.vc}) { *b = dev(uint64_t(l.kvh) * l.ring * l.hd * 2); stats.state_bytes += b->size; }
    }
    onorm_ = ops_.load_f32(f_.get("output_norm.weight"), wb); head_ = ops_.load(f_.get(f_.find("output.weight") ? "output.weight" : "token_embd.weight"), wb);
    { std::vector<float> fac(256, 1.f); if (const Tensor* t = f_.find("rope_freqs.weight")) dequant_row(t->type, t->data, fac.data(), 256); const double base[2] = {num("rope.freq_base_swa", 1e4), num("rope.freq_base", 1e6)};
      for (int m = 0; m < 2; m++) { const uint32_t H = m ? 256 : 128; std::vector<float> v(H); for (uint32_t i = 0; i < H; i++) v[i] = float(std::pow(base[m], -double(i) / H) / (m ? fac[i] : 1.f)); fr_[m] = dev(H * 4); d_.upload(fr_[m], v.data(), H * 4); } }
    const uint64_t T = PMAX, hw = uint64_t(heads_) * 512, kw = 8192, wide = std::max({uint64_t(nfp_), hw, uint64_t(n_) * 2}); const struct { Buffer* b; uint64_t n; } B[] = {{&h_, T * n_ * 4}, {&y_, T * wide * 4}, {&y2_, T * nff_ * 4}, {&qa_, T * hw * 4}, {&ka_, T * kw * 4}, {&va_, T * kw * 4}, {&qn_, T * hw * 4}, {&xb_, T * wide * 2}, {&xs_, T * wide / 4}, {&lg_, uint64_t(TMAX) * vocab * 4}, {&am_, TMAX * 1024}}; for (auto& b : B) *b.b = dev(b.n);
    em_ = d_.alloc(T * n_ * 4, Mem::DeviceMapped); ctl_ = d_.alloc(256, Mem::DeviceMapped); logits_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::HostRead); ids_ = d_.alloc(256, Mem::HostRead); long_ = std::make_unique<LongAttn>(d_, ops_, "gem", heads_, 512, PMAX, ctx); d_.begin(); for (auto& l : L_) for (Buffer* b : {&l.kc, &l.vc}) d_.fill(*b, 0); d_.submit();
    if (moe_) {
        const uint64_t I = T * 8; const struct { Buffer* b; uint64_t n; } C[] = {{&re_, T * n_ * 4}, {&rl_, T * 512}, {&id_, I * 4}, {&wt_, I * 4}, {&ye_, I * 1408 * 4}, {&xe_, I * 768 * 2}, {&xes_, TMAX * 8 * 768 / 4}, {&yd_, I * n_ * 4}, {&slist_, I * 4}, {&unit_, (I / 16 + 129) * 16}, {&args_, 256}}; for (auto& b : C) *b.b = dev(b.n);
        Experts::Spec E; E.per = 128; E.used = 8; for (auto& l : L_) E.size.push_back((l.gub + tile_format(l.dn)->bytes * 64 * 3 * 44 + 255) / 256 * 256); if (!o.usage.empty()) { std::ifstream u(o.usage); double x; while (u >> x) E.use.push_back(x); }
        const double total = std::getenv("RX_VRAM_TOTAL") ? std::min(12.2, atof(std::getenv("RX_VRAM_TOTAL"))) * 1e9 : 11.8e9; E.room = std::min(double(d_.vram_budget()) - 1.6e9, total - double(d_.allocated())); if (o.vram_gb > 0) E.room = std::min(E.room, o.vram_gb * 1e9);
        E.pack = [&](uint32_t il, uint32_t e, uint32_t* dst) {
            const Layer& l = L_[il]; const std::string p = "blk." + std::to_string(il) + ".ffn_"; const Tensor &g = f_.get(p + "gate_up_exps.weight"), &q = f_.get(p + "down_exps.weight"); const uint64_t tg = tile_format(l.gu)->bytes * 64 * 11 / 4, td = tile_format(l.dn)->bytes * 64 * 3 / 4;
            for (uint32_t t = 0; t < 22; t++) tile_pack_wide(l.gu, g.data + uint64_t(e) * 1408 * row_bytes(l.gu, n_), t * 64, 64, n_, dst + tg * t); for (uint32_t t = 0; t < 44; t++) tile_pack_wide(l.dn, q.data + uint64_t(e) * n_ * row_bytes(l.dn, 704), t * 64, 64, 704, dst + l.gub / 4 + td * t);
        };
        SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); ex_.load(E); wb += ex_.vram_bytes; stats.host_bytes = ex_.host_bytes; SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
    }
    stats.load_s = now() - t0;
}
Gemma::~Gemma() {
    for (auto& r : rec_) d_.free(r.second); for (auto& s : snap_) d_.free(s.b);
    for (auto& l : L_) { for (Mat* m : {&l.q, &l.k, &l.v, &l.out, &l.gate, &l.up, &l.down}) d_.free(m->b); for (Buffer* b : {&l.an, &l.pan, &l.fn, &l.pfn, &l.qn, &l.kn, &l.kc, &l.vc, &l.pre2, &l.post1, &l.post2, &l.rs, &l.router, &l.es}) d_.free(*b); }
    d_.free(head_.b); for (Buffer* b : {&onorm_, &fr_[0], &fr_[1], &h_, &y_, &y2_, &qa_, &ka_, &va_, &qn_, &xb_, &xs_, &em_, &ctl_, &lg_, &logits_, &ids_, &am_, &re_, &rl_, &id_, &wt_, &ye_, &xe_, &xes_, &yd_, &slist_, &unit_, &args_}) d_.free(*b);
}
void Gemma::step(const char* n) { d_.barrier(); if (profile) { marks_.push_back({n, ops_.read, d_.stamp()}); ops_.read = 0; } }
const Kernel& Gemma::k(const char* n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, bool half) { return ops_.get(n, {binds, push, half ? std::vector<uint32_t>{c0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{c0}, sg}); }
void Gemma::norm(uint32_t flags, const Buffer& wy, const Buffer& wx, float scale, uint32_t T, bool fixed, const Buffer* w2, const Buffer* wr) { struct { uint32_t n; float eps, scale; uint32_t T; } p{n_, eps_, scale, T}; const Buffer& z = w2 ? re_ : y2_; d_.dispatch(k("gm_norm", 9, 16, flags, 64, T > TMAX && !fixed), {{&h_}, {&y_}, {&wy}, {&wx}, {&xb_}, {&xs_}, {w2 ? w2 : &wx}, {wr ? wr : &wx}, {&z}}, &p, T); step("norm"); }
// Experts beside the ordinary FFN: input behind the ordinary one in xb_, router input in re_. The result goes to re_.
void Gemma::moe(Layer& l, uint32_t il, uint32_t T) {
    const bool P = T > TMAX; const uint32_t n = T * 8; const uint64_t R = uint64_t(T) * n_; struct { uint32_t K, s; } pr{n_, 128}; d_.dispatch(ops_.get("mv_f32", {3, 8, {}, 64}), {{&l.router}, {&re_}, {&rl_}}, &pr, 128, T); step("moe route");
    d_.dispatch(ops_.get("gm_top", {5, 4, {}, 64}), {{&rl_}, {&l.es}, {&id_}, {&wt_}, {&ex_.use}}, &il, T); step("moe route");
    const auto ex = [&](uint32_t type, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, Bind x, Bind xs, const Buffer& y, uint64_t arg) {
        const std::string tag = expert_tag(type); const Buffer* g = ops_.book(type, true); const uint32_t nb = g ? 6u : 5u; std::vector<Bind> v;
        if (P) { struct { uint32_t rows, sb, first, off, per; } p{rows, K / 256, il * 128, off, per}; const uint32_t s = split_big(K / 256); v = {{&ex_.table2}, x, {&slist_}, {&unit_}, {&y}}; if (g) v.push_back({g}); d_.dispatch_indirect(ops_.get("mm_moe_" + tag, {nb, 20, {s, 32 * s}, 32}), v, &p, args_, arg); return; }
        struct { uint32_t rows, sb, xst, yst, first, off, per; } p{rows, K / 256, K / 32, rows, il * 128, off, per}; const uint32_t s = split_of(type, K / 256, 1); v = {{&ex_.table}, x, xs, {&y}, {&id_}}; if (g) v.push_back({g}); d_.dispatch(ops_.get("me_" + tag, {nb, 28, type == G_Q6_K ? std::vector<uint32_t>{s, 64 * s} : std::vector<uint32_t>{s, 0u, 64 * s}, 64}), v, &p, rows / 64, n);
    };
    if (P) { d_.dispatch(ops_.get("moe_sort_gm", {4, 4, {}, 0}), {{&id_}, {&slist_}, {&unit_}, {&args_}}, &n, 1); if (async_) d_.compute_part(il, false); else for (auto& c : ex_.cold(il)) d_.copy(*c.src, *c.dst, c.n, c.so, c.dof); step("experts copy"); }
    ex(l.gu, 1408, n_, 0, 8, {&xb_, R * 2}, {&xs_, P ? 0 : R / 4}, ye_, 0); step("experts gate+up"); d_.dispatch(k("gm_act", 3, 0, 0, 0, P), {{&ye_}, {&xe_}, {&xes_}}, nullptr, n); step("moe act"); ex(l.dn, n_, 768, uint32_t(l.gub), 1, {&xe_}, {&xes_}, yd_, 12); step("experts down");
    if (P && async_) { d_.compute_part(il + 1, false); if (il + 1 < nl_) d_.copy_part(ex_.cold(il + 1), 2 * (il + 1)); }
    d_.dispatch(ops_.get("gm_sum", {3, 4, {}, 0}), {{&yd_}, {&wt_}, {&re_}}, &n_, (n_ + 255) / 256, T); step("moe sum");
}
void Gemma::attn(Layer& l, uint32_t T) {
    ops_.mul(l.q, xb_, xs_, qa_, T); ops_.mul(l.k, xb_, xs_, ka_, T); if (l.v.rows) ops_.mul(l.v, xb_, xs_, va_, T); step("attn in"); const char* kv = l.swa ? "gm_kv" : "gm_kv5"; const Buffer &fr = fr_[l.swa ? 0 : 1], &va = l.v.rows ? va_ : ka_;
    struct { uint32_t heads, ring; float eps; } pq{heads_, l.ring, eps_}, pk{l.kvh, l.ring, eps_};
    d_.dispatch(ops_.get(kv, {6, 12, {0}, 64}), {{&qa_}, {&l.qn}, {&fr}, {&qn_}, {&l.kc}, {&ctl_}}, &pq, heads_, T); d_.dispatch(ops_.get(kv, {6, 12, {1}, 64}), {{&ka_}, {&l.kn}, {&fr}, {&qn_}, {&l.kc}, {&ctl_}}, &pk, l.kvh, T); d_.dispatch(ops_.get(kv, {6, 12, {2}, 64}), {{&va}, {&l.kn}, {&fr}, {&qn_}, {&l.vc}, {&ctl_}}, &pk, l.kvh, T); step("attn rope");
    if (T > TMAX && !l.swa) { long_->run(l.kvh, T, pos, qn_, l.kc, l.vc, ctl_, {}, qn_, xb_, xs_); step("attn full"); ops_.mul(l.out, xb_, xs_, y_, T); step("attn out"); return; }
    struct { uint32_t heads, share, ring, win; } pa{heads_, heads_ / l.kvh, l.ring, l.swa ? win_ : 0}; d_.dispatch(k(l.swa ? "gm_attn" : "gm_attn5", 6, 16, 0, 64, T > TMAX), {{&qn_}, {&l.kc}, {&l.vc}, {&xb_}, {&xs_}, {&ctl_}}, &pa, l.kvh, T, pa.share / (l.swa ? 2 : 4)); step(l.swa ? "attn window" : "attn full");
    ops_.mul(l.out, xb_, xs_, y_, T); step("attn out");
}
void Gemma::pass(uint32_t T, bool want) {
    if (moe_) ex_.before(T, T <= TMAX); const double t0 = now(); const bool P = T > TMAX; static_cast<uint32_t*>(ctl_.map)[0] = pos; const uint64_t rb = row_bytes(emb_->type, n_); const float es = std::sqrt(float(n_)); std::vector<std::thread> th; const uint32_t nt = P ? 4 : 1;
    const auto rows = [&](uint32_t w) { std::vector<float> e(n_); for (uint32_t i = w; i < T; i += nt) { dequant_row(emb_->type, emb_->data + uint64_t(toks_[pos + i]) * rb, e.data(), n_); for (auto& x : e) x *= es; std::memcpy(static_cast<float*>(em_.map) + size_t(i) * n_, e.data(), n_ * 4); } }; if (P) { for (uint32_t w = 0; w < nt; w++) th.emplace_back(rows, w); for (auto& x : th) x.join(); } else rows(0);
    const bool keep = !P && !profile; const uint64_t key = T << 1 | uint32_t(want); if (keep) if (auto i = rec_.find(key); i != rec_.end()) { const double w = d_.replay(i->second); gpu_s = d_.between(0, 1); pos += T; cpu_s = now() - t0 - w; return; }
    async_ = P && moe_ && !profile && !std::getenv("RX_NO_ASYNC"); if (async_) { d_.parts_begin(); d_.copy_part(ex_.cold(0), 0); } else if (keep) d_.begin_static(); else d_.begin(); const uint32_t a = d_.stamp(); d_.copy(em_, h_, uint64_t(T) * n_ * 4); step("embed"); const Buffer* wy = &onorm_; float sc = 1; uint32_t add = 0; const Layer* last = nullptr; const auto w2 = [&] { return moe_ && last ? &last->post1 : nullptr; }; const auto wr = [&] { return moe_ && last ? &last->post2 : nullptr; };
    for (auto& l : L_) {
        norm(add, *wy, l.an, sc, T, false, w2(), wr()); attn(l, T); norm(moe_ ? 3 : 1, l.pan, l.fn, 1, T, false, moe_ ? &l.pre2 : nullptr, moe_ ? &l.rs : nullptr); if (moe_) moe(l, uint32_t(&l - L_.data()), T);   // the shared FFN writes xb_ only after the experts have read it
        ops_.mul(l.gate, xb_, xs_, y_, T); ops_.mul(l.up, xb_, xs_, y2_, T); step("ffn in"); struct { uint32_t b, in, out; } pg{T * nfp_ / 32, nff_ / 32, nfp_ / 32}; d_.dispatch(k("gm_gelu", 4, 12, 0, 0, P), {{&y_}, {&y2_}, {&xb_}, {&xs_}}, &pg, (pg.b + 63) / 64); step("ffn act"); ops_.mul(l.down, xb_, xs_, y_, T); step("ffn out"); wy = &l.pfn; sc = l.scale; add = moe_ ? 5 : 1; last = &l;
    }
    norm(add, *wy, onorm_, sc, T, true, w2(), wr());
    if (!P || want) {
        const uint32_t nl = P ? 1 : T; const uint64_t r = P ? T - 1 : 0; ops_.mul_at(head_, {&xb_, r * n_ * 2}, {&xs_, r * n_ / 4}, {&lg_}, nl); step("lm head"); if (cap_ > 0) { struct { uint32_t n; float cap; } pc{vocab, cap_}; d_.dispatch(ops_.get("gm_cap", {1, 8, {}, 0}), {{&lg_}}, &pc, (vocab + 63) / 64, nl); d_.barrier(); }
        struct { uint32_t n, dst; } pm{vocab, 0}; d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (vocab + 4095) / 4096, nl); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, nl); if (want) d_.copy(lg_, logits_, uint64_t(nl) * vocab * 4); step("argmax");
    }
    if (moe_) d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); double w; if (async_) { d_.compute_part(nl_, true); w = d_.parts_wait(); async_ = false; } else w = d_.submit(); if (keep) rec_[key] = d_.recording(); if (profile) { uint32_t q = a; for (auto& m : marks_) { auto& x = prof[m.n]; x.first += d_.between(q, m.s); x.second += m.bytes; q = m.s; } marks_.clear(); }
    gpu_s = d_.between(a, b); pos += T; cpu_s = now() - t0 - w;
}
void Gemma::eval(const int32_t* t, uint32_t T, bool want) { if (!T || T != batch(T) || pos + T > ctx) throw std::runtime_error("eval: bad batch or context full"); toks_.resize(pos); for (uint32_t i = 0; i < T; i++) { if (t[i] < 0 || uint32_t(t[i]) >= vocab) throw std::runtime_error("token out of range"); toks_.push_back(t[i]); } pass(T, want); }
void Gemma::prefill(const int32_t* t, uint32_t n) {
    if (!n || pos + n > ctx) throw std::runtime_error("prefill: empty prompt or context full"); double g = 0; const double t0 = now(); for (uint32_t i = 0; i < n; i++) if (t[i] < 0 || uint32_t(t[i]) >= vocab) throw std::runtime_error("token out of range");
    while (n > 24) { const uint32_t c = std::min(n, PMAX); toks_.resize(pos); toks_.insert(toks_.end(), t, t + c); pass(c, c == n); g += gpu_s; t += c; n -= c; if (n > 48) rest(true); } rest(false);
    while (n) { const uint32_t c = batch(n); eval(t, c, c == n); g += gpu_s; t += c; n -= c; if (!n && c > 1) { static_cast<uint32_t*>(ids_.map)[0] = argmax()[c - 1]; auto* l = static_cast<float*>(logits_.map); std::memcpy(l, l + uint64_t(c - 1) * vocab, uint64_t(vocab) * 4); } }
    gpu_s = g; cpu_s = now() - t0 - g;
}
void Gemma::warmup(uint32_t) { std::vector<int32_t> x(200, 2); for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) eval(x.data(), k, k == 1); reset(); prefill(x.data(), 200); reset(); if (moe_) ex_.reset(); }
void Gemma::ranges(uint32_t p, const std::function<void(const Buffer&, uint64_t, uint64_t)>& f) const {
    for (auto& l : L_) if (l.swa && l.ring < ctx) { const uint32_t n = std::min(p, win_), a = (p - n) % l.ring, c = std::min(n, l.ring - a); const uint64_t z = l.hd * 2; for (const Buffer* b : {&l.kc, &l.vc}) for (uint32_t h = 0; h < l.kvh; h++) { if (c) f(*b, (uint64_t(h) * l.ring + a) * z, c * z); if (n > c) f(*b, uint64_t(h) * l.ring * z, (n - c) * z); } }
}
void Gemma::save(uint32_t s) { Snap& n = snap_[s]; uint64_t z = 0, o = 0; for (auto& l : L_) if (l.swa && l.ring < ctx) z += 2ull * l.kvh * win_ * l.hd * 2; if (z && !n.b.h) n.b = d_.alloc(z, Mem::HostRead); d_.begin(); ranges(pos, [&](const Buffer& b, uint64_t at, uint64_t c) { d_.copy(b, n.b, c, at, o); o += c; }); d_.submit(); n.pos = pos; n.toks = toks_; }
void Gemma::restore(uint32_t s) { Snap& n = snap_[s]; uint64_t o = 0; d_.begin(); ranges(n.pos, [&](const Buffer& b, uint64_t at, uint64_t c) { d_.copy(n.b, b, c, o, at); o += c; }); d_.submit(); pos = n.pos; toks_ = n.toks; }
}
