#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "nemo.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
namespace rx {
static const char* const CBT[4] = {"cb0", "cb1", "cb2", "cb3"};
static int book_of(uint32_t t) { return t == G_IQ2_XXS ? 0 : t == G_IQ2_XS ? 1 : t == G_IQ2_S ? 2 : t == G_IQ1_S ? 3 : -1; }
Nemo::Nemo(Device& d, const ModelOpts& o) : d_(d), ops_(d), f_(o.path), ex_(d) {
    const double t0 = now(); ctx = (o.ctx + 63) / 64 * 64; PMAX = std::clamp((o.pass ? o.pass : 1024u) / 64 * 64, 64u, 1024u); kvq_ = o.kv_bits == 4; const auto num = [&](const char* k, double def = 0) { return f_.num(std::string("nemochonk.") + k, def); };
    nl_ = uint32_t(num("block_count")); eps_ = float(num("attention.layer_norm_rms_epsilon")); epsl_ = float(num("attention.layer_norm_epsilon")); scale_ = float(num("expert_weights_scale", 1));
    if (num("embedding_length") != N || num("expert_count") != EX || num("expert_used_count") != USED || num("attention.head_count") != 16 || num("attention.key_length") != 256 || num("attention.indexer.head_count") != 4 || num("attention.indexer.key_length") != 128 || num("attention.indexer.top_k") != BUDGET || num("moe_latent_size") != LAT || num("ssm.group_count") != 24 || num("ssm.state_size") != 128 || num("ssm.inner_size") != 1536 || num("hyper_connection.count") != 3 || f_.str("nemochonk.router_bias_space") != "score") throw std::runtime_error("unsupported nemochonk geometry");
    emb_ = &f_.get("token_embd.weight"); vocab = uint32_t(emb_->ne[1]); uint64_t& wb = stats.weight_bytes; L_.resize(nl_);
    const auto mat = [&](const std::string& n) { return ops_.load(f_.get(n), wb); }; const auto vec = [&](const std::string& n) { return ops_.load_f32(f_.get(n), wb); }; const auto dev = [&](uint64_t b) { return d_.alloc(b, Mem::Device); };
    const auto val = [&](const std::string& n) { const Tensor& t = f_.get(n); uint64_t c = 1; for (auto e : t.ne) c *= e; std::vector<float> v(c); dequant_row(t.type, t.data, v.data(), c); return v; };
    // coefficient sets: what the previous sublayer writes, then what this one reads
    std::vector<float> C; std::vector<float> mix{1, 0, 0, 0, 1, 0, 0, 0, 1}, wr{0, 0, 0}; const auto set = [&](const std::vector<float>& r1, const std::vector<float>& r2) { const uint32_t i = uint32_t(C.size() / 64); C.insert(C.end(), mix.begin(), mix.end()); C.insert(C.end(), wr.begin(), wr.end()); C.insert(C.end(), r1.begin(), r1.end()); C.insert(C.end(), r2.begin(), r2.end()); C.resize(size_t(i + 1) * 64); return i; };
    Experts::Spec E; E.per = EX; std::vector<uint32_t> ml;
    for (uint32_t i = 0; i < nl_; i++) {
        Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + "."; l.attn = f_.find(p + "ssm_conv1d.weight") == nullptr; l.ffn = f_.find(p + "ffn_norm.weight") != nullptr; l.moe = f_.find(p + "ffn_up_exps.weight") != nullptr;
        l.an = vec(p + "attn_norm.weight"); l.q = mat(p + "attn_q.weight"); l.k = mat(p + "attn_k.weight"); l.v = mat(p + "attn_v.weight"); l.out = mat(p + "attn_output.weight"); l.cr = set(val(p + "hc_attn_read.weight"), l.moe ? val(p + "hc_moe_read.weight") : wr); mix = val(p + "hc_attn_mix.weight"); wr = val(p + "hc_attn_write.weight");
        if (l.attn) {
            for (Buffer* b : {&l.kc, &l.vc}) { *b = dev(uint64_t(ctx) * (kvq_ ? 136 : 512)); stats.state_bytes += b->size; } l.pk = dev(uint64_t(ctx + 128) * 256); stats.state_bytes += l.pk.size;
            l.ik = mat(p + "indexer.attn_k.weight"); l.iq = mat(p + "indexer.attn_q_b.weight"); l.ikw = vec(p + "indexer.k_norm.weight"); l.ikb = vec(p + "indexer.k_norm.bias"); l.iqw = vec(p + "indexer.q_norm.weight"); l.iqb = vec(p + "indexer.q_norm.bias"); l.proj = vec(p + "indexer.proj.weight");
        } else {
            l.gate = mat(p + "attn_gate.weight"); l.al = mat(p + "ssm_alpha.weight"); l.be = mat(p + "ssm_beta.weight"); l.conv = vec(p + "ssm_conv1d.weight"); l.dt = vec(p + "ssm_dt.bias"); l.sa = vec(p + "ssm_a.weight"); l.sn = vec(p + "ssm_norm.weight");
            for (Buffer& b : l.st_c) { b = dev(CH * 12); stats.state_bytes += b.size; } l.st_s = dev(24 * 8192 * 4); stats.state_bytes += l.st_s.size;
        }
        if (!l.ffn) continue;
        l.fn = vec(p + "ffn_norm.weight"); l.cf = set(val(p + "hc_ffn_read.weight"), {0, 0, 0}); mix = val(p + "hc_ffn_mix.weight"); wr = val(p + "hc_ffn_write.weight");
        if (!l.moe) { l.fu = mat(p + "ffn_up.weight"); l.fd = mat(p + "ffn_down.weight"); continue; }
        l.fu = mat(p + "ffn_up_shexp.weight"); l.fd = mat(p + "ffn_down_shexp.weight"); l.ld = mat(p + "ffn_latent_down.weight"); l.lu = mat(p + "ffn_latent_up.weight"); l.en = vec(p + "ffn_pre_exp_norm.weight"); l.rn = vec(p + "ffn_routed_norm.weight"); l.router = ops_.load_f16(f_.get(p + "ffn_gate_inp.weight"), wb); l.bias = vec(p + "exp_probs_b.bias");
        const Tensor &u = f_.get(p + "ffn_up_exps.weight"), &dn = f_.get(p + "ffn_down_exps.weight"); if (book_of(u.type) < 0 || book_of(dn.type) < 0) throw std::runtime_error(p + "*_exps: only IQ2_XXS, IQ2_XS, IQ2_S and IQ1_S are supported");
        l.m = uint32_t(ml.size()); ml.push_back(i); l.ut = u.type; l.dt_ = dn.type; l.ub = tile_format(u.type)->bytes * 64 * 64 * 3; E.size.push_back((l.ub + tile_format(dn.type)->bytes * 64 * 12 * 16 + 255) / 256 * 256);
    }
    const uint32_t last = set(val("hc_head_read.weight"), {0, 0, 0}); (void)last; coef_ = dev(C.size() * 4); d_.upload(coef_, C.data(), C.size() * 4); hn_ = vec("output_norm.weight"); head_ = mat("output.weight");
    for (int i = 0; i < 4; i++) { const uint32_t t[4] = {G_IQ2_XXS, G_IQ2_XS, G_IQ2_S, G_IQ1_S}; uint32_t n = 0; const uint16_t* g = code_book(t[i], n); book_[i] = dev(n * 2); d_.upload(book_[i], g, n * 2); }
    const uint64_t T = PMAX, I = T * USED; const struct { Buffer* b; uint64_t n; } B[] = {{&st_, T * N * 12}, {&y_, T * N * 4}, {&y2_, T * N * 4}, {&f0_, T * N * 8}, {&xm_, T * N * 4}, {&xms_, T * N / 2}, {&xo_, T * 12288 * 2}, {&xos_, T * 12288 / 4}, {&y1_, T * 12288 * 4}, {&qa_, T * N * 4}, {&ka_, T * 9216 * 4}, {&va_, T * 4608 * 4}, {&ga_, T * 1536 * 4}, {&al_, T * 512}, {&be_, T * 512}, {&cv_, T * CH * 4}, {&go_, T * 1536 * 4}, {&rl_, T * EX * 4}, {&id_, I * 4}, {&wt_, I * 4},
        {&y3_, T * LAT * 4}, {&xl_, T * LAT * 2}, {&xls_, T * LAT / 4}, {&ye_, TMAX * USED * uint64_t(FF) * 4}, {&xe_, I * FF * 2}, {&xes_, TMAX * USED * FF / 4}, {&yd_, I * LAT * 4}, {&qn_, T * 4096 * 4}, {&q5_, T * 512 * 4}, {&qh_, T * 1024}, {&hw_, T * 64}, {&sc_, std::max<uint64_t>(64u << 20, 8ull * (ctx + 1) * 4)}, {&hist_, 128 * 8192 * 4}, {&zz_, T * 8}, {&list_, T * BUDGET * 4}, {&map_, 256ull * (ctx / 32 + 2) * 4}, {&slist_, I * 4}, {&unit_, (I / 16 + EX + 1) * 16}, {&args_, 256}, {&lg_, uint64_t(TMAX) * vocab * 4}, {&am_, TMAX * 1024}};
    for (auto& b : B) *b.b = dev(b.n); em_ = d_.alloc(T * N * 4, Mem::DeviceMapped); ctl_ = d_.alloc(256, Mem::DeviceMapped); std::memset(ctl_.map, 0, 256); logits_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::HostRead); ids_ = d_.alloc(256, Mem::HostRead);
    if (!o.usage.empty()) { std::ifstream u(o.usage); double x; while (u >> x) E.use.push_back(x); }
    static const double total = std::getenv("RX_VRAM_TOTAL") ? std::min(12.2, atof(std::getenv("RX_VRAM_TOTAL"))) * 1e9 : 11.8e9; E.room = std::min(double(d_.vram_budget()) - 1.6e9, total - double(d_.allocated())); if (o.vram_gb > 0) E.room = std::min(E.room, o.vram_gb * 1e9);
    // Bring both contiguous tensor slices into the file cache before the six
    // packing tasks would otherwise interleave random faults on a hard disk.
    E.prefetch = [&](uint32_t m, uint32_t first, uint32_t count) {
        const std::string p = "blk." + std::to_string(ml[m]) + ".ffn_";
        const auto range = [&](const Tensor& t) {
            const size_t stride = t.bytes / EX;
            return WIN32_MEMORY_RANGE_ENTRY{const_cast<uint8_t*>(t.data + first * stride), count * stride};
        };
        WIN32_MEMORY_RANGE_ENTRY ranges[]{range(f_.get(p + "up_exps.weight")), range(f_.get(p + "down_exps.weight"))};
        PrefetchVirtualMemory(GetCurrentProcess(), 2, ranges, 0);
    };
    E.pack = [&](uint32_t m, uint32_t e, uint32_t* dst) {
        const Layer& l = L_[ml[m]]; const std::string p = "blk." + std::to_string(ml[m]) + ".ffn_"; const Tensor &u = f_.get(p + "up_exps.weight"), &dn = f_.get(p + "down_exps.weight"); const uint64_t ur = row_bytes(u.type, LAT), dr = row_bytes(dn.type, FF);
        for (uint32_t t = 0; t < 64; t++) tile_pack(u.type, u.data + uint64_t(e) * FF * ur, uint64_t(t) * 64, 64, LAT, dst + tile_format(u.type)->bytes * 64 * 3 / 4 * t); for (uint32_t t = 0; t < 12; t++) tile_pack(dn.type, dn.data + uint64_t(e) * LAT * dr, uint64_t(t) * 64, 64, FF, dst + l.ub / 4 + tile_format(dn.type)->bytes * 64 * 16 / 4 * t);
    };
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); ex_.load(E); nm_ = uint32_t(ml.size()); wb += ex_.vram_bytes; stats.host_bytes = ex_.host_bytes; SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); reset(); stats.load_s = now() - t0;
}
Nemo::~Nemo() {
    for (auto& r : rec_) d_.free(r.second); for (auto& s : snap_) d_.free(s.b);
    for (auto& l : L_) { for (Mat* m : {&l.q, &l.k, &l.v, &l.gate, &l.al, &l.be, &l.out, &l.ik, &l.iq, &l.fu, &l.fd, &l.ld, &l.lu}) d_.free(m->b); for (Buffer* b : {&l.an, &l.fn, &l.en, &l.rn, &l.conv, &l.dt, &l.sa, &l.sn, &l.st_c[0], &l.st_c[1], &l.st_s, &l.kc, &l.vc, &l.pk, &l.ikw, &l.ikb, &l.iqw, &l.iqb, &l.proj, &l.router, &l.bias}) d_.free(*b); }
    d_.free(head_.b); for (Buffer* b : {&hn_, &coef_, &st_, &y_, &y2_, &f0_, &xm_, &xms_, &xo_, &xos_, &y1_, &qa_, &ka_, &va_, &ga_, &al_, &be_, &cv_, &go_, &rl_, &id_, &wt_, &y3_, &xl_, &xls_, &ye_, &xe_, &xes_, &yd_, &qn_, &q5_, &qh_, &hw_, &sc_, &hist_, &zz_, &list_, &map_, &slist_, &unit_, &args_, &em_, &ctl_, &lg_, &logits_, &ids_, &am_, &book_[0], &book_[1], &book_[2], &book_[3]}) d_.free(*b);
}
void Nemo::reset() { pos = 0; toks_.clear(); d_.begin(); for (auto& l : L_) if (!l.attn) { d_.fill(l.st_c[0], 0); d_.fill(l.st_c[1], 0); d_.fill(l.st_s, 0); } d_.fill(hist_, 0); d_.submit(); }
void Nemo::step(const char* n) { d_.barrier(); if (profile) { marks_.push_back({n, ops_.read, d_.stamp()}); ops_.read = 0; } }
const Kernel& Nemo::k(const char* n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, uint32_t T) { return ops_.get(n, {binds, push, T > TMAX ? std::vector<uint32_t>{c0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{c0}, sg}); }
uint32_t Nemo::cand(uint32_t T) const { const uint32_t n = pos + T; return n <= BUDGET ? 0 : T > TMAX ? n : std::min((n + 4095) / 4096 * 4096, ctx); }
void Nemo::hc(uint32_t set, uint32_t flags, const Buffer& n1, const Buffer& n2, uint32_t T) { struct { uint32_t T; float eps; } p{T, eps_}; d_.dispatch(k("nc_hc", 9, 8, flags, 32, T), {{&st_}, {&y_}, {&y2_}, {&coef_, uint64_t(set) * 256}, {&n1}, {&n2}, {&f0_}, {&xm_}, {&xms_}}, &p, T); step("streams"); }
void Nemo::act(const Buffer& y, const Buffer& xb, const Buffer& xs, uint32_t values, uint32_t T) { const uint32_t b = values / 32; d_.dispatch(k("nc_act", 3, 4, 0, 0, T), {{&y}, {&xb}, {&xs}}, &b, (b + 63) / 64); }
void Nemo::block(const Buffer& y, uint64_t off, const Buffer& xb, const Buffer& xs, uint32_t values, uint32_t T) {
    if (T > TMAX) { const uint32_t g = values / 8; d_.dispatch(ops_.get("to_f16", {2, 4, {}, 64}), {{&y, off}, {&xb}}, &g, (g + 255) / 256); } else { const uint32_t b = values / 32; d_.dispatch(ops_.get("quant_x", {3, 4, {0}, 64}), {{&y, off}, {&xb}, {&xs}}, &b, (b + 63) / 64); }
}
void Nemo::gdp(Layer& l, uint32_t T) {
    const bool P = T > TMAX; ops_.mul(l.q, xm_, xms_, qa_, T); ops_.mul(l.k, xm_, xms_, ka_, T); ops_.mul(l.v, xm_, xms_, va_, T); ops_.mul(l.gate, xm_, xms_, ga_, T); ops_.mul(l.al, xm_, xms_, al_, T); ops_.mul(l.be, xm_, xms_, be_, T); step("gdp in");
    const struct { const Buffer* x; uint32_t first, heads, dim, stride, norm; } C[3] = {{&qa_, 0, 24, 128, 3072, 1}, {&ka_, 3072, 72, 128, 9216, 1}, {&va_, 12288, 72, 64, 4608, 0}};
    for (auto& c : C) { struct { uint32_t first, dim, stride, T, norm; } p{c.first, c.dim, c.stride, T, c.norm}; d_.dispatch(ops_.get("nc_conv", {5, 20, {}, 64}), {{c.x}, {&l.st_c[cur_]}, {&l.st_c[1 - cur_]}, {&l.conv}, {&cv_}}, &p, c.heads, T); } step("gdp conv");
    struct { uint32_t T, as, bs; } ps{T, P ? 64u : 24u, P ? 128u : 72u}; d_.dispatch(ops_.get("nc_step", {7, 12, {}, 64}), {{&cv_}, {&l.st_s}, {&al_}, {&be_}, {&l.dt}, {&l.sa}, {&go_}}, &ps, 16, 24); step("gdp state");
    struct { uint32_t gs; float eps; } po{1536, eps_}; d_.dispatch(k("nc_out", 5, 8, 0, 64, T), {{&go_}, {&ga_}, {&l.sn}, {&xo_}, {&xos_}}, &po, 24, T); step("gdp norm"); ops_.mul(l.out, xo_, xos_, y_, T); step("gdp out");
}
void Nemo::mqa(Layer& l, uint32_t T) {
    const bool P = T > TMAX; ops_.mul(l.q, xm_, xms_, y1_, T); ops_.mul(l.k, xm_, xms_, ka_, T); ops_.mul(l.v, xm_, xms_, va_, T); ops_.mul(l.ik, xm_, xms_, al_, T); step("attn in");
    struct { uint32_t heads, rot, ctx; float eps, base; int32_t off; } pq{16, 0, ctx, 0, 0, 0}, pk{1, 0, ctx, 0, 0, 0}; const uint32_t q4 = kvq_;
    d_.dispatch(ops_.get("attn_kvp", {7, 24, {0, q4}, 64}), {{&y1_}, {&l.an}, {&va_}, {&qn_}, {&l.kc}, {&l.vc}, ctl()}, &pq, 16, T); d_.dispatch(ops_.get("attn_kvp", {7, 24, {1, q4}, 64}), {{&ka_}, {&l.an}, {&va_}, {&qn_}, {&l.kc}, {&l.vc}, ctl()}, &pk, 1, T);
    struct { uint32_t n, stride; float eps; } pn{128, 128, epsl_}; d_.dispatch(k("nc_ln", 7, 12, 1, 32, T), {{&al_}, {&l.ikw}, {&l.ikb}, {&xo_}, {&xos_}, {&l.pk}, ctl()}, &pn, T); const uint32_t nb = cand(T);
    if (nb) {
        struct { uint32_t n, stride; float eps; } pi{N, N, epsl_}; d_.dispatch(k("nc_ln", 7, 12, 0, 32, T), {{&f0_}, {&l.iqw}, {&l.iqb}, {&xo_}, {&xos_}, {&l.pk}, ctl()}, &pi, T); struct { uint32_t K, s; } pw{N, 4}; d_.dispatch(ops_.get("mv_f32", {3, 8, {}, 64}), {{&l.proj}, {&f0_}, {&hw_}}, &pw, 4, T); step("attn index");
        ops_.mul(l.iq, xo_, xos_, q5_, T); step("attn index"); d_.dispatch(ops_.get("nc_half", {2, 0, {}, 0}), {{&q5_}, {&qh_}}, nullptr, T * 2); step("attn index");
        const uint32_t cap = ctx + 1, bud = BUDGET, words = cap / 32 + 1, C = std::min<uint32_t>(128, uint32_t(sc_.size / 4 / cap) / 4 * 4);
        for (uint32_t t0 = 0; t0 < T; t0 += C) {
            const uint32_t n = std::min(C, T - t0); struct { uint32_t cap, t0; } ps{cap, t0};
            static const bool slow = std::getenv("RX_SCORE_OLD") != nullptr; if (P || !slow) d_.dispatch(ops_.get("nc_scorem", {5, 8, {}, 32}), {{&qh_}, {&l.pk}, {&sc_}, ctl(), {&hw_}}, &ps, (nb + 127) / 128, (n + 3) / 4); else d_.dispatch(ops_.get("nc_score", {5, 8, {}, 64}), {{&qh_}, {&l.pk}, {&sc_}, ctl(), {&hw_}}, &ps, (nb + 63) / 64, n); d_.fill(map_, 0); step("attn index");
            for (uint32_t q = 0; q < 3; q++) { d_.dispatch(ops_.get("qsa_hist", {4, 8, {q, 1}, 0}), {{&sc_}, {&hist_}, {&zz_}, ctl()}, &ps, (nb + 16383) / 16384, n); step("attn index"); d_.dispatch(ops_.get("qsa_find", {2, 4, {q}, 64}), {{&hist_}, {&zz_}}, &bud, 1, n); step("attn index"); }
            struct { uint32_t cap, t0, words; } pp{cap, t0, words}; d_.dispatch(ops_.get("qsa_pick", {4, 12, {1}, 0}), {{&sc_}, {&zz_}, {&map_}, ctl()}, &pp, (nb + 255) / 256, n); step("attn index"); struct { uint32_t words, t0, used; } pl{words, t0, (nb + 31) / 32}; d_.dispatch(ops_.get("qsa_list", {3, 12, {BUDGET}, 0}), {{&map_}, {&list_}, {&zz_}}, &pl, 1, n); step("attn index");
        }
    } else step("attn index");
    struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } pa{16, 8, ctx, 0, BUDGET}; d_.dispatch(k(kvq_ ? "attn_ncq" : "attn_nc", 8, 20, 0, 64, T), {{&qn_}, {&l.kc}, {&l.vc}, {&y1_}, {&xo_}, {&xos_}, ctl(), {&list_}}, &pa, 2, T); step("attn"); ops_.mul(l.out, xo_, xos_, y_, T); step("attn");
}
void Nemo::moe(Layer& l, uint32_t T) {
    const bool P = T > TMAX; const uint64_t R = uint64_t(T) * N; const uint32_t n = T * USED;   // the routed input lies behind the ordinary one
    struct { uint32_t K, s; } pr{N, EX}; d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.router}, {&f0_, R * 4}, {&rl_}}, &pr, EX, T); ops_.mul_b(l.ld, {&xm_, R * 2}, {&xms_, R / 4}, {&y3_}, T); ops_.mul(l.fu, xm_, xms_, y1_, T); step("moe route");
    struct { uint32_t layer; float scale; } pt{l.m, scale_}; d_.dispatch(ops_.get("nc_top", {5, 8, {}, 64}), {{&rl_}, {&l.bias}, {&id_}, {&wt_}, {&ex_.use}}, &pt, T); block(y3_, 0, xl_, xls_, T * LAT, T); act(y1_, xo_, xos_, T * FF, T); step("moe top");
    const uint32_t bu = uint32_t(book_of(l.ut)), bd = uint32_t(book_of(l.dt_));
    if (P) {
        d_.dispatch(ops_.get("moe_sort_nc", {4, 4, {}, 0}), {{&id_}, {&slist_}, {&unit_}, {&args_}}, &n, 1);
        // The copy queue brings the cold experts while the layers before them compute: part 2m + 1 = experts of row m, part 2m + 2 = what follows them.
        if (async_) d_.compute_part(l.m, false); else for (auto& c : ex_.cold(l.m)) d_.copy(*c.src, *c.dst, c.n, c.so, c.dof); step("experts copy");
        const auto big = [&](uint32_t b, bool a, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, const Buffer& x, const Buffer& y, uint64_t arg) { struct { uint32_t rows, sb, first, off, per; } p{rows, K / 256, l.m * EX, off, per}; const uint32_t s = split_big(K / 256); d_.dispatch_indirect(ops_.get(std::string("mm_moe_") + CBT[b] + (a ? "a" : ""), {6, 20, {s, 32 * s}, 32}), {{&ex_.table2}, {&x}, {&slist_}, {&unit_}, {&y}, {&book_[b]}}, &p, args_, arg); };
        big(bu, true, FF, LAT, 0, USED, xl_, xe_, 0); ops_.mul(l.fd, xo_, xos_, y_, T); step("experts up"); big(bd, false, LAT, FF, uint32_t(l.ub), 1, xe_, yd_, 12); step("experts down");
        if (async_) { d_.compute_part(l.m + 1, false); if (l.m + 1 < nm_) d_.copy_part(ex_.cold(l.m + 1), 2 * (l.m + 1)); }
    } else {
        const auto one = [&](uint32_t b, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, const Buffer& x, const Buffer& xs, const Buffer& y) { struct { uint32_t rows, sb, xst, yst, first, off, per; } p{rows, K / 256, K / 32, rows, l.m * EX, off, per}; const uint32_t s = split_of(b == 3 ? G_IQ1_S : G_IQ2_S, K / 256, 1); d_.dispatch(ops_.get(std::string("me_") + CBT[b], {6, 28, {s, 0u, 64 * s}, 64}), {{&ex_.table}, {&x}, {&xs}, {&y}, {&id_}, {&book_[b]}}, &p, rows / 64, n); };
        one(bu, FF, LAT, 0, USED, xl_, xls_, ye_); ops_.mul(l.fd, xo_, xos_, y_, T); ops_.read += n * l.ub; step("experts up"); act(ye_, xe_, xes_, n * FF, T); step("moe act"); one(bd, LAT, FF, uint32_t(l.ub), 1, xe_, xes_, yd_); ops_.read += n * tile_format(l.dt_)->bytes * 16 * LAT; step("experts down");
    }
    d_.dispatch(k("nc_sum", 5, 4, 0, 64, T), {{&yd_}, {&wt_}, {&l.rn}, {&xl_}, {&xls_}}, &eps_, T); step("moe sum"); ops_.mul(l.lu, xl_, xls_, y2_, T); step("moe latent up");
}
void Nemo::hash(const char* n, const Buffer& b, uint64_t c) { std::vector<float> v(c); d_.submit(); d_.download(b, v.data(), c * 4); double s = 0, q = 0; for (float x : v) { s += x; q += double(x) * x; } std::fprintf(stderr, "  %-14s sum %14.6f  rms %12.6f  first %.5f %.5f %.5f  last %.5f\n", n, s, std::sqrt(q / double(c)), v[0], v[1], v[2], v[c - 1]); d_.begin(); }
void Nemo::pass(uint32_t T, bool want) {
    ex_.before(T, T <= TMAX); const double t0 = now(); const bool P = T > TMAX; static_cast<uint32_t*>(ctl_.map)[0] = pos; static const bool dbg = std::getenv("RX_DEBUG_SUMS") != nullptr; const uint64_t rb = row_bytes(emb_->type, N); std::vector<std::thread> th; const uint32_t nt = P ? 4 : 1;
    const auto rows = [&](uint32_t w) { std::vector<float> e(N); for (uint32_t i = w; i < T; i += nt) { dequant_row(emb_->type, emb_->data + uint64_t(toks_[pos + i]) * rb, e.data(), N); std::memcpy(static_cast<float*>(em_.map) + i * N, e.data(), N * 4); } }; if (P) { for (uint32_t w = 0; w < nt; w++) th.emplace_back(rows, w); for (auto& x : th) x.join(); } else rows(0);
    const bool keep = !P && !profile && !dbg; const uint64_t key = uint64_t(cand(T)) << 24 | T << 4 | cur_ << 1 | uint32_t(want);
    if (keep) { if (auto i = rec_.find(key); i != rec_.end()) { const double w = d_.replay(i->second); gpu_s = d_.between(0, 1); cur_ = 1 - cur_; pos += T; cpu_s = now() - t0 - w; return; } if (rec_.size() > 32) { for (auto& r : rec_) d_.free(r.second); rec_.clear(); } }
    async_ = P && !profile && !dbg && !std::getenv("RX_NO_ASYNC"); if (async_) { d_.parts_begin(); d_.copy_part(ex_.cold(0), 0); } else if (keep) d_.begin_static(); else d_.begin(); const uint32_t a = d_.stamp(); for (uint32_t i = 0; i < T; i++) for (uint32_t s = 0; s < 3; s++) d_.copy(em_, st_, N * 4, uint64_t(i) * N * 4, (uint64_t(i) * 3 + s) * N * 4); step("embed");
    uint32_t wrote = 0;                                          // flags for the pending update: 1 = y_, 3 = y_ and y2_
    for (uint32_t i = 0; i < nl_; i++) {
        Layer& l = L_[i]; hc(l.cr, wrote | (l.moe ? 4 : 0), l.an, l.moe ? l.en : l.an, T); if (dbg) hash(("attn_norm-" + std::to_string(i)).c_str(), f0_, uint64_t(T) * N);
        if (l.attn) mqa(l, T); else gdp(l, T); wrote = 1; if (dbg) hash(("mixer-" + std::to_string(i)).c_str(), y_, uint64_t(T) * N); if (!l.ffn) continue;
        hc(l.cf, wrote, l.fn, l.fn, T); if (l.moe) { moe(l, T); wrote = 3; if (dbg) { hash("  shared", y_, uint64_t(T) * N); hash("  routed", y2_, uint64_t(T) * N); } } else { ops_.mul(l.fu, xm_, xms_, y1_, T); step("ffn"); act(y1_, xo_, xos_, T * 12288, T); step("ffn"); ops_.mul(l.fd, xo_, xos_, y_, T); step("ffn"); if (dbg) hash("  ffn", y_, uint64_t(T) * N); }
    }
    uint32_t nl = T; hc(uint32_t(coef_.size / 256) - 1, wrote, hn_, hn_, T); if (dbg) hash("result_norm", f0_, uint64_t(T) * N);
    if (!P || want) {
        if (P) { nl = 1; block(f0_, uint64_t(T - 1) * N * 4, xm_, xms_, N, 1); d_.barrier(); }
        ops_.mul(head_, xm_, xms_, lg_, nl); step("lm head"); struct { uint32_t n, dst; } pm{vocab, 0}; d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (vocab + 4095) / 4096, nl); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, nl); if (want) d_.copy(lg_, logits_, uint64_t(nl) * vocab * 4); step("argmax");
    }
    d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); double w; if (async_) { d_.compute_part(nm_, true); w = d_.parts_wait(); } else w = d_.submit(); async_ = false; if (keep) rec_[key] = d_.recording(); if (profile) { uint32_t q = a; for (auto& m : marks_) { auto& x = prof[m.n]; x.first += d_.between(q, m.s); x.second += m.bytes; q = m.s; } marks_.clear(); }
    gpu_s = d_.between(a, b); cur_ = 1 - cur_; pos += T; cpu_s = now() - t0 - w;
}
void Nemo::eval(const int32_t* t, uint32_t T, bool want) { if (!T || T != batch(T) || pos + T > ctx) throw std::runtime_error("eval: bad batch or context full"); toks_.resize(pos); for (uint32_t i = 0; i < T; i++) { if (t[i] < 0 || uint32_t(t[i]) >= vocab) throw std::runtime_error("token out of range"); toks_.push_back(t[i]); } pass(T, want); }
void Nemo::prefill(const int32_t* t, uint32_t n) {
    if (!n || pos + n > ctx) throw std::runtime_error("prefill: empty prompt or context full"); double g = 0; const double t0 = now(); for (uint32_t i = 0; i < n; i++) if (t[i] < 0 || uint32_t(t[i]) >= vocab) throw std::runtime_error("token out of range");
    while (n > 48) { const uint32_t c = std::min(n, PMAX); toks_.resize(pos); toks_.insert(toks_.end(), t, t + c); pass(c, c == n); g += gpu_s; t += c; n -= c; if (n > 48) rest(true); } rest(false);
    while (n) { const uint32_t c = batch(n); eval(t, c, c == n); g += gpu_s; t += c; n -= c; if (!n && c > 1) { static_cast<uint32_t*>(ids_.map)[0] = argmax()[c - 1]; auto* l = static_cast<float*>(logits_.map); std::memcpy(l, l + uint64_t(c - 1) * vocab, uint64_t(vocab) * 4); } }
    gpu_s = g; cpu_s = now() - t0 - g;
}
void Nemo::warmup(uint32_t) { std::vector<int32_t> x(200, 1); for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) eval(x.data(), k, k == 1); reset(); prefill(x.data(), 200); reset(); ex_.reset(); }
void Nemo::save(uint32_t s) { Snap& n = snap_[s]; uint64_t z = 0; for (auto& l : L_) if (!l.attn) z += l.st_c[0].size + l.st_s.size; if (!n.b.h) n.b = d_.alloc(z, Mem::Device); d_.begin(); z = 0; for (auto& l : L_) if (!l.attn) { d_.copy(l.st_c[cur_], n.b, l.st_c[0].size, 0, z); z += l.st_c[0].size; d_.copy(l.st_s, n.b, l.st_s.size, 0, z); z += l.st_s.size; } d_.submit(); n.pos = pos; n.toks = toks_; }
void Nemo::restore(uint32_t s) { Snap& n = snap_[s]; if (!n.b.h) throw std::runtime_error("restore: empty slot"); d_.begin(); uint64_t z = 0; for (auto& l : L_) if (!l.attn) { d_.copy(n.b, l.st_c[cur_], l.st_c[0].size, z, 0); z += l.st_c[0].size; d_.copy(n.b, l.st_s, l.st_s.size, z, 0); z += l.st_s.size; } d_.submit(); pos = n.pos; toks_ = n.toks; }
}
