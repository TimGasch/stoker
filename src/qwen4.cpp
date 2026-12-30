#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "gemma.hpp"
#include "inkling.hpp"
#include "nemo.hpp"
#include "qwen4.hpp"
#include "model.hpp"
#include "tile.hpp"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
namespace rx {
std::unique_ptr<LM> load_model(Device& d, const ModelOpts& o) {
    std::string a; { Gguf f(o.path); a = f.str("general.architecture"); }
    if (a == "qwen35" || a == "qwen35moe") return std::make_unique<Model>(d, o.path, o.ctx, o.mtp, 65536, o.kv_bits, &o);
    if (a == "qwen4exp") return std::make_unique<Qwen4>(d, o);
    if (a == "inkling2_loop") return std::make_unique<Inkling>(d, o);
    if (a == "gemma4") return std::make_unique<Gemma>(d, o);
    if (a == "nemochonk") return std::make_unique<Nemo>(d, o);
    throw std::runtime_error("architecture '" + a + "' is not supported yet (qwen35, qwen35moe (untested), qwen4exp, nemochonk, gemma4, inkling2_loop)");
}
bool Qwen4::has(const std::string& n) const { return f_->find(n) || (f2_ && f2_->find(n)) || (f3_ && f3_->find(n)); }
const Tensor& Qwen4::T_(const std::string& n) const { const Tensor* t = f_->find(n); if (!t && f2_) t = f2_->find(n); if (!t && f3_) t = f3_->find(n); if (!t) throw std::runtime_error("missing tensor " + n); return *t; }

Qwen4::Qwen4(Device& d, const ModelOpts& o) : d_(d), ops_(d), ex_(d) {
    const double t0 = now(); ctx = o.ctx / 4 * 4; const auto passes = [&] { PMAX = std::clamp((o.pass ? o.pass : ctx >= 32768 || fn_ ? 1024u : 512u) / 64 * 64, 64u, 1536u); }; passes(); kvq_ = o.kv_bits == 4; kvram_ = o.kv_in_ram; f_ = std::make_unique<Gguf>(o.path);
    const std::string ng = !o.ngram.empty() ? o.ngram : std::getenv("RX_NGRAM") ? std::getenv("RX_NGRAM") : "";
    if (const size_t s = o.path.find("-00001-of-"); s != std::string::npos) { std::string p = o.path; p.replace(s, 10, "-00002-of-"); const bool three = o.path.compare(s + 10, 5, "00003") == 0; if (!ng.empty() && !three) p = ng; f2_ = std::make_unique<Gguf>(p); if (three) { p = o.path; p.replace(s, 10, "-00003-of-"); f3_ = std::make_unique<Gguf>(ng.empty() ? p : ng); } } else if (!ng.empty()) f2_ = std::make_unique<Gguf>(ng);   // the n-gram table may be a file of its own
    // Capture every shard before the disk reader can unmap it.
    for (auto* part : {f_.get(), f2_.get(), f3_.get()}) if (part && !d_.dry) {
        const auto path = std::filesystem::canonical(part->path());
        state_id_ += path.string() + '\n' + std::to_string(std::filesystem::file_size(path)) + ':'
                   + std::to_string(std::filesystem::last_write_time(path).time_since_epoch().count()) + '\n';
    }
    const auto num = [&](const char* k, double def = 0) { return f_->num(std::string("qwen4exp.") + k, def); }; const auto arr = [&](const char* k) -> const std::vector<double>& { return f_->kv.at(std::string("qwen4exp.") + k).nums; };
    nl_ = uint32_t(num("block_count") - num("nextn_predict_layers")); eps_ = float(num("attention.layer_norm_rms_epsilon")); base_ = float(num("rope.freq_base"));
    if (num("embedding_length") == 2560) { fn_ = true; N = 2560; W = 10240; EX = 512; USED = 10; QH = 24; NV = 48; FF = 640; FP = 768; XQ = 10240; LR = 320; passes(); }   // every reading pass goes through most experts on the disk once: longer passes read faster
    if (num("embedding_length") != N || num("hyper_connection.count") != 4 || num("hyper_connection.low_rank") != LR || num("expert_count") != EX || num("expert_used_count") != USED || num("expert_feed_forward_length") != FF || num("ssm.time_step_rank", NV) != NV || num("ssm.group_count", 16) != 16 || num("embedding_length_per_layer_input", N / 16) != N / 16 || num("attention.head_count") != QH || num("attention.head_count_kv") != 2 || num("attention.indexer.head_count") != 4 || num("attention.indexer.key_length") != 128 || num("attention.indexer.top_k") != 2048 || num("ssm.state_size") != 128 || num("rope.dimension_count") != 64) throw std::runtime_error("this Qwen 4 variant has other dimensions than the 35B-A3B and Qwen3.8 Flash Next");
    if (auto i = f_->kv.find("qwen4exp.rope.dimension_sections"); i != f_->kv.end() && i->second.nums.size() >= 3) { h_end_ = 3 * uint32_t(i->second.nums[1]); w_end_ = 3 * uint32_t(i->second.nums[2]); }
    ple_layer_ = uint32_t(arr("ple.layers").at(0)); ple_eos_ = int32_t(num("ple.eos_token_id")); for (int i = 0; i < 16; i++) { hoff_[i] = uint64_t(arr("ple.head_offsets").at(size_t(i))); hsize_[i] = uint64_t(arr("ple.head_vocab_sizes").at(size_t(i))); } for (int i = 0; i < 3; i++) mult_[i] = uint64_t(arr("ple.layer_multipliers").at(size_t(i)));
    emb_ = &T_("token_embd.weight"); ple_ = &T_("per_layer_token_embd.weight"); vocab = uint32_t(emb_->ne[1]); uint64_t& wb = stats.weight_bytes;
    const auto mat = [&](const std::string& n) { return ops_.load(T_(n), wb); }; const auto vec = [&](const std::string& n) { return ops_.load_f32(T_(n), wb); }; const auto half = [&](const std::string& n) { return ops_.load_f16(T_(n), wb); };
    const auto dev = [&](uint64_t bytes) { return d_.alloc(bytes, Mem::Device); };
    mtp_ = num("nextn_predict_layers") == 1 && has("blk." + std::to_string(nl_) + ".nextn.eh_proj.weight") && !std::getenv("RX_NO_MTP"); if (fn_ && mtp_) throw std::runtime_error("the draft block of this size is not supported yet; RX_NO_MTP=1 leaves it out"); const uint32_t all = nl_ + mtp_; L_.resize(all);
    for (uint32_t i = 0; i < all; i++) {
        Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + "."; l.attn = has(p + "attn_q.weight");
        const auto mixer = [&](const std::string& q) { return fn_ ? Mix{mat(q + "down.weight"), load_up8(T_(q + "up.weight"), wb), vec(q + "norm.weight"), vec(q + "inject.weight")} : Mix{mat(q + "down_inject.weight"), mat(q + "up.weight"), vec(q + "norm.weight"), {}}; };
        l.a = mixer(p + "hc_attn_"); l.f = mixer(p + "hc_ffn_"); l.out = mat(p + (l.attn ? "attn_output.weight" : "ssm_out.weight"));
        if (l.attn) {
            l.q = mat(p + "attn_q.weight"); l.k = mat(p + "attn_k.weight"); l.v = mat(p + "attn_v.weight"); l.nq = vec(p + "attn_q_norm.weight"); l.nk = vec(p + "attn_k_norm.weight"); l.ik = half(p + "indexer.k_proj.weight"); l.iq = half(p + "indexer.q_proj.weight"); l.ink = vec(p + "indexer.k_norm.weight"); l.inq = vec(p + "indexer.q_norm.weight");
            l.cap = i < nl_ ? ctx : std::min(ctx, DCAP); for (Buffer* b : {&l.kc, &l.vc}) *b = d_.alloc(uint64_t(l.cap) * 2 * (kvq_ ? 136 : 512), kvram_ ? Mem::HostRead : Mem::Device); l.pk = dev(uint64_t(l.cap) / 4 * 256); l.ring = dev(RING * 512); stats.state_bytes += l.kc.size + l.vc.size + l.pk.size + l.ring.size;
        } else {
            if (fn_) { l.qkvz = mat(p + "attn_qkv.weight"); l.z = mat(p + "attn_gate.weight"); l.al = vec(p + "ssm_alpha.weight"); l.be = vec(p + "ssm_beta.weight"); } else { l.qkvz = mat(p + "attn_qkv_gate.weight"); l.ba = mat(p + "ssm_beta_alpha.weight"); }
            l.conv = vec(p + "ssm_conv1d.weight"); l.dt = vec(p + "ssm_dt.bias"); l.sa = vec(p + "ssm_a"); l.ng = vec(p + "ssm_norm.weight"); l.st_c = dev(W * 12); l.st_s = dev(NV * 65536); stats.state_bytes += l.st_c.size + l.st_s.size;
            for (int j = 0; j < 2; j++) { l.xq[j] = dev(uint64_t(TMAX) * XQ * 4); l.co[j] = dev(uint64_t(TMAX) * W * 4); l.ab[j] = dev(TMAX * AB * 4); }
        }
        l.sg = mat(p + "ffn_gate_shexp.weight"); l.su = mat(p + "ffn_up_shexp.weight"); l.sd = mat(p + "ffn_down_shexp.weight");
        const Tensor &r = T_(p + "ffn_gate_inp.weight"), &s = T_(p + "ffn_gate_inp_shexp.weight"); std::vector<float> v(size_t(EX + 1) * N); if (r.ne[0] != N || r.ne[1] != EX) throw std::runtime_error(p + "ffn_gate_inp: shape"); if (!d_.dry) { dequant_row(r.type, r.data, v.data(), uint64_t(EX) * N); dequant_row(s.type, s.data, v.data() + size_t(EX) * N, N); } l.router = dev(v.size() * 4); d_.upload(l.router, v.data(), v.size() * 4); wb += l.router.size;
    }
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
    head_mix_ = {mat("output_hc_down.weight"), fn_ ? load_up8(T_("output_hc_up.weight"), wb) : mat("output_hc_up.weight"), vec("output_hc_norm.weight"), {}}; head_ = mat("output.weight");
    { const std::string p = "blk." + std::to_string(ple_layer_) + ".ple_"; pkey_ = half(p + "key.weight"); pval_ = half(p + "value.weight"); pnk_ = vec(p + "norm_key.weight"); pnq_ = vec(p + "norm_query.weight"); pnc_ = vec(p + "norm_conv.weight"); pconv_ = vec(p + "conv1d.weight"); pring_ = dev(uint64_t(RING) * W * 4); }
    if (mtp_) {
        const std::string p = "blk." + std::to_string(nl_) + ".nextn."; eh_ = mat(p + "eh_proj.weight"); enorm_ = vec(p + "enorm.weight"); hnorm_ = vec(p + "hnorm.weight"); mtp_head_ = {mat(p + "hc_head_down.weight"), mat(p + "hc_head_up.weight"), vec(p + "hc_head_norm.weight"), {}};
        nsub_ = emb_->type == G_Q4_K || emb_->type == G_Q5_K || emb_->type == G_BF16 || emb_->type == G_Q8_0 ? 65536 : 0; etab_ = dev(std::max<uint64_t>(256, nsub_ * row_bytes(emb_->type, N))); if (nsub_) d_.upload(etab_, emb_->data, nsub_ * row_bytes(emb_->type, N)); wb += etab_.size;
        hh_ = dev(uint64_t(PMAX + 1) * W * 4); h2_ = dev(uint64_t(TMAX) * W * 4); me_ = dev(uint64_t(PMAX) * N * 4); ecpu_ = d_.alloc(uint64_t(PTOK + PMAX) * N * 4, Mem::DeviceMapped);
    }
    const uint64_t T = PMAX; const struct { Buffer* b; uint64_t n; } B[] = {{&res_, T * W * 4}, {&y_, T * N * 4}, {&inj_, T * 320 * 4}, {&inr_, T * 16}, {&z_, fn_ ? T * NV * 128 * 4 : 256}, {&xn_, T * W * 4}, {&g_, T * W * 4}, {&cf_, T * N * 4}, {&xw_, T * W * 2}, {&xws_, T * W / 4}, {&xl_, T * 512}, {&xls_, T * 64}, {&xm_, T * N * 2}, {&xms_, T * N / 4}, {&xo_, T * QH * 512}, {&xos_, T * QH * 64},
        {&y1_, T * 12288 * 4}, {&y2_, T * 4096 * 4}, {&y3_, T * 4096 * 4}, {&y4_, T * 4096 * 4}, {&y5_, T * 4096 * 4}, {&ye_, T * USED * FF * 8}, {&xe_, T * USED * FP * 2}, {&xes_, T * USED * FP / 4}, {&yd_, T * USED * N * 4}, {&rl_, T * (EX + 1) * 4}, {&id_, T * USED * 4}, {&wt_, T * (USED + 1) * 4}, {&qn_, T * QH * 1024}, {&qi_, T * 512 * 4},
        {&sc_, std::max<uint64_t>(64u << 20, 8ull * (ctx / 4 + 1) * 4)}, {&hist_, 512 * 8192}, {&st_, T * 8}, {&list_, T * 512 * 4}, {&key_, T * W * 4}, {&val_, T * N * 4}, {&lg_, uint64_t(TMAX) * vocab * 4}, {&am_, TMAX * 512}, {&pq_, T * XQ * 4}, {&pc_, T * W * 4}, {&qh_, T * 1024}, {&slist_, T * USED * 4}, {&unit_, (T * USED / 16 + EX) * 16}, {&args_, 256}, {&map_, 256ull * (ctx / 128 + 2) * 4}};
    for (auto& b : B) *b.b = dev(b.n);
    em_ = d_.alloc(T * N * 4, Mem::DeviceMapped); pe_ = d_.alloc(T * N * 4, Mem::DeviceMapped); ctl_ = d_.alloc(16 * 256, Mem::DeviceMapped); std::memset(ctl_.map, 0, ctl_.size); for (uint32_t i = 0; i < 16; i++) write_rope(static_cast<char*>(ctl_.map) + i * 256, base_, 64); logits_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::HostRead); ids_ = d_.alloc((PTOK + PMAX) * 4, Mem::HostRead);
    idh_ = d_.alloc(uint64_t(nl_) * TMAX * USED * 4, Mem::HostRead); load_expert_scales(); if (o.seqs > 1) alloc_seqs(o.seqs); load_experts(o); reset(); stats.load_s = now() - t0;
}
// Experts in NVFP4 (converted Basalt files) carry one scale per expert and matrix: [4, experts] = gate, up, down, 0 for every layer.
void Qwen4::load_expert_scales() {
    if (!has("blk.0.ffn_exps_scale.weight")) return;
    if (fn_) throw std::runtime_error("expert scales are only supported for the 35B-A3B");
    std::vector<float> v(size_t(L_.size()) * EX * 4, 0.0f), t(size_t(EX) * 4);
    for (uint32_t i = 0; i < L_.size(); i++) {
        const Tensor& s = T_("blk." + std::to_string(i) + ".ffn_exps_scale.weight");
        if (s.ne.size() != 2 || s.ne[0] != 4 || s.ne[1] != EX || s.type != G_F32) throw std::runtime_error(s.name + ": shape or type");
        if (d_.dry) continue;
        std::memcpy(t.data(), s.data, t.size() * 4);
        for (uint32_t e = 0; e < EX; e++) { v[(size_t(i) * EX + e) * 4] = t[e * 4]; v[(size_t(i) * EX + e) * 4 + 1] = t[e * 4 + 1] * t[e * 4 + 2]; }
    }
    esc_ = d_.alloc(v.size() * 4, Mem::Device); d_.upload(esc_, v.data(), v.size() * 4); stats.weight_bytes += esc_.size;
}
// silu(gate) * up of every expert instance, ready for the down projection.
void Qwen4::moe_activate(uint32_t il, uint32_t T, uint32_t instances) {
    if (!esc_.h) { d_.dispatch(k(fk("moe_act"), 3, 0, 0, 0, T), {{&ye_}, {&xe_}, {&xes_}}, nullptr, instances); return; }
    const uint32_t first = il * EX; d_.dispatch(k("moe_act_sc", 5, 4, 0, 0, T), {{&ye_}, {&xe_}, {&xes_}, {&id_}, {&esc_}}, &first, instances);
}
void Qwen4::load_experts(const ModelOpts& o) {
    const uint32_t ne = uint32_t(L_.size()); Experts::Spec E; E.per = EX; E.used = USED; E.areas = 2; E.fixed = ne - nl_;   // the draft block runs several times per step: its experts stay in VRAM
    for (uint32_t i = 0; i < ne; i++) {
        const std::string p = "blk." + std::to_string(i) + ".ffn_"; const Tensor &g = T_(p + "gate_exps.weight"), &u = T_(p + "up_exps.weight"), &dn = T_(p + "down_exps.weight"); const TileFmt *a = tile_format(g.type), *b = tile_format(dn.type), *c = tile_format(u.type);
        if (!a || !b || !c || (g.type != u.type && !fn_)) throw std::runtime_error(p + "*_exps: quantisation types " + std::to_string(g.type) + "/" + std::to_string(u.type) + "/" + std::to_string(dn.type) + " are not supported yet");
        L_[i].gu_type = g.type; L_[i].up_type = u.type; L_[i].dn_type = dn.type; for (uint32_t t : {g.type, u.type, dn.type}) ops_.book(t, true); g_bytes_[i] = a->bytes * FF * (N / 256); gu_bytes_[i] = g_bytes_[i] + c->bytes * FF * (N / 256); E.size.push_back((gu_bytes_[i] + b->bytes * N * (FP / 256) + 255) / 256 * 256);
    }
    if (!o.usage.empty()) { std::ifstream f(o.usage); double x; while (f >> x) E.use.push_back(x); if (E.use.size() < size_t(nl_) * EX) throw std::runtime_error("expert usage file is too short"); E.use.resize(size_t(ne) * EX, std::accumulate(E.use.begin(), E.use.end(), 0.0) / double(E.use.size())); }
    if (o.session_vram && o.session_vram <= d_.expert_room(11.6, 0) && !d_.dry) {
        session_pool_ = d_.alloc(o.session_vram, Mem::Device);
        std::fprintf(stderr, "GPU session pool, %llu MiB\n",
                     (unsigned long long)(session_pool_.size >> 20));
    }
    E.room = d_.expert_room(11.6, o.vram_gb);
    E.pack = [&](uint32_t il, uint32_t e, uint32_t* dst) {                       // gate rows, up rows, down
        const std::string p = "blk." + std::to_string(il) + ".ffn_"; const Tensor &g = T_(p + "gate_exps.weight"), &u = T_(p + "up_exps.weight"), &dn = T_(p + "down_exps.weight"); const uint8_t* s[3] = {g.data + g.bytes / EX * e, u.data + u.bytes / EX * e, dn.data + dn.bytes / EX * e}; for (int k = 0; k < 3; k++) pack_piece(il, k, s[k], dst);
    };
    // Third level: RX_HOST_GB limits the experts in system RAM, the rest is read from the model file while it is needed.
    // Flash Next (33 GB of experts) takes what the machine has: about 4 GiB stay free at the start, and Windows pins no more than half of the RAM.
    const char* h = std::getenv("RX_HOST_GB");
    if (h || fn_) {
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; GlobalMemoryStatusEx(&ms); const double extra = 2.0e9;    // slots and staging areas for the disk, pinned as well; the areas hold all experts of the layer with most of them on the disk
        E.host_room = h ? atof(h) * 1e9 : std::max(1e9, std::min(15.6e9 - double(d_.host_allocated()), double(ms.ullAvailPhys) - 5.0e9) - extra);
        E.disk = [this](uint32_t il, uint32_t e, DiskPiece q[3]) { const std::string p = "blk." + std::to_string(il) + ".ffn_"; const char* n[3] = {"gate_exps.weight", "up_exps.weight", "down_exps.weight"}; for (int k = 0; k < 3; k++) { const Tensor& t = T_(p + n[k]); const uint64_t b = t.bytes / EX; const Gguf& f = f_->find(p + n[k]) ? *f_ : f2_ && f2_->find(p + n[k]) ? *f2_ : *f3_; q[k] = {&f.path(), t.off + b * e, b}; } };
        E.raw = [this](uint32_t il, int k, const uint8_t* src, uint32_t* dst) { pack_piece(il, k, src, dst); };
    }
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); ex_.load(E);
    cut_ = ex_.on_disk() || std::getenv("RX_PIECES");
    if (ex_.on_disk() && !d_.dry) {   // the reader needs the files with experts unmapped (diskread.hpp); only the embeddings are still read from them, so those are copied. The n-gram table stays mapped, it lies in a file of its own
        const uint64_t n = emb_->bytes; emb_copy_.assign(emb_->data, emb_->data + n); emb_own_ = *emb_; emb_own_.data = emb_copy_.data(); emb_ = &emb_own_;
        for (Gguf* f : {f_.get(), f2_.get(), f3_.get()}) if (f && !f->find("per_layer_token_embd.weight")) f->unmap();
    }
    stats.weight_bytes += ex_.vram_bytes; stats.host_bytes = ex_.host_bytes; SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
}
// One matrix of an expert (0 gate, 1 up, 2 down) from the file's layout into its place.
void Qwen4::pack_piece(uint32_t il, int k, const uint8_t* src, uint32_t* dst) const {
    const Layer& l = L_[il]; const uint64_t tg = g_bytes_[il] / 4 / (FF / 64), tu = (gu_bytes_[il] - g_bytes_[il]) / 4 / (FF / 64), td = tile_format(l.dn_type)->bytes * 64 * (FP / 256) / 4; uint32_t *up = dst + g_bytes_[il] / 4, *dn = dst + gu_bytes_[il] / 4;
    if (k == 0) for (uint64_t r = 0; r < FF / 64; r++) tile_pack(l.gu_type, src, r * 64, 64, N, dst + r * tg);
    if (k == 1) for (uint64_t r = 0; r < FF / 64; r++) tile_pack(l.up_type, src, r * 64, 64, N, up + r * tu);
    if (k == 2) for (uint64_t r = 0; r < N / 64; r++) tile_pack_wide(l.dn_type, src, r * 64, 64, FF, dn + r * td);
}
Mat Qwen4::load_up8(const Tensor& t, uint64_t& bytes) {
    if (t.type == G_BF16 && t.ne[0] == LR && t.ne[1] == W) {
        Mat m; m.rows = W; m.cols = LR; m.type = t.type;
        m.b = d_.alloc(t.bytes, Mem::Device); bytes += m.b.size;
        if (!d_.dry) {
            std::vector<uint8_t> v(t.bytes);
            for (size_t r = 0; r < W; ++r) for (size_t c = 0; c < LR; c += 8) {
                const size_t dst = (r / 64 * LR + c) * 64 + (r % 64) * 8;
                std::memcpy(v.data() + 2 * dst, t.data + 2 * (r * LR + c), 16);
            }
            d_.upload(m.b, v.data(), v.size());
        }
        return m;
    }
    if (t.type != G_Q8_0 || t.ne[0] != LR || t.ne[1] != W) throw std::runtime_error(t.name + ": expected Q8_0 or BF16 Flash Next up projection");
    Mat m; m.rows = W; m.cols = LR; m.type = t.type; m.b = d_.alloc(up8_bytes(W, LR), Mem::Device); bytes += m.b.size; if (d_.dry) return m; std::vector<uint8_t> v(up8_bytes(W, LR)); up8_pack(t.data, W, LR, v.data()); d_.upload(m.b, v.data(), v.size()); return m;
}
Qwen4::~Qwen4() {
    free_seqs();
    if (std::getenv("RX_STATS") && n_pass_) std::fprintf(stderr, "pieces: %llu passes of %.0f pieces, per pass %.3f ms on the GPU incl. submitting and waiting, %.3f ms for experts from the disk\n", (unsigned long long)n_pass_, double(n_piece_) / double(n_pass_), t_piece_ / double(n_pass_) * 1e3, t_need_ / double(n_pass_) * 1e3);
    for (auto& r : rec_) d_.free(r.second); for (auto& r : prec_) d_.free(r.second); d_.free(idh_); d_.free(esc_);
    const auto fm = [&](Mat& m) { d_.free(m.b); }; const auto fx = [&](Mix& m) { fm(m.di); fm(m.up); d_.free(m.gamma); d_.free(m.inj); };
    for (auto& l : L_) { fx(l.a); fx(l.f); for (Mat* m : {&l.qkvz, &l.z, &l.ba, &l.out, &l.q, &l.k, &l.v, &l.sg, &l.su, &l.sd}) fm(*m); for (Buffer* b : {&l.conv, &l.dt, &l.sa, &l.ng, &l.al, &l.be, &l.st_c, &l.st_s, &l.nq, &l.nk, &l.kc, &l.vc, &l.ik, &l.iq, &l.ink, &l.inq, &l.ring, &l.pk, &l.router}) d_.free(*b); for (int j = 0; j < 2; j++) for (Buffer* b : {&l.xq[j], &l.co[j], &l.ab[j]}) d_.free(*b); }
    d_.free(session_pool_); fx(head_mix_); fm(head_); for (auto& s : snap_) d_.free(s.b);
    for (Buffer* b : {&pkey_, &pval_, &pnk_, &pnq_, &pnc_, &pconv_, &pring_, &res_, &y_, &inj_, &inr_, &z_, &xn_, &g_, &cf_, &xw_, &xws_, &xl_, &xls_, &xm_, &xms_, &xo_, &xos_, &y1_, &y2_, &y3_, &y4_, &y5_, &ye_, &xe_, &xes_, &yd_, &rl_, &id_, &wt_, &qn_, &qi_, &sc_, &hist_, &st_, &list_, &em_, &pe_, &key_, &val_, &ctl_, &lg_, &logits_, &ids_, &am_, &pq_, &pc_, &qh_, &slist_, &unit_, &args_, &map_, &enorm_, &hnorm_, &etab_, &hh_, &h2_, &me_, &ecpu_}) d_.free(*b); fm(eh_); fx(mtp_head_);
}
void Qwen4::step(const char* n) { d_.barrier(); if (profile) { marks_.push_back({n, ops_.read, d_.stamp()}); ops_.read = 0; } }
void Qwen4::reset() {
    last_ = looked_ = false; fresh_ = 0; if (mtp_) { d_.begin(); d_.fill(hh_, 0); d_.submit(); }
    if (std::getenv("RX_DEBUG_DIRTY")) { static uint32_t v = 0x3c003c00; d_.begin(); for (auto& l : L_) if (l.attn) for (Buffer* b : {&l.kc, &l.vc, &l.pk, &l.ring}) d_.fill(*b, v); for (Buffer* b : {&pring_, &sc_, &list_, &st_}) d_.fill(*b, v); d_.submit(); v ^= 0x04000400; }   // finds reads of unwritten memory
    pos = keep_ = dbase_ = 0; skip_ = false; depoch_++; toks_.clear(); img_.clear(); d_.begin(); for (auto& l : L_) if (!l.attn) { d_.fill(l.st_c, 0); d_.fill(l.st_s, 0); } d_.fill(hist_, 0); d_.submit(); }

const Kernel& Qwen4::k(const std::string& n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, uint32_t T) { return ops_.get(n, {binds, push, T > TMAX ? std::vector<uint32_t>{c0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{c0}, sg}); }
// Hyper-connection mixer. what: bit 0 adds the previous block output y_ into the streams first, bit 1 mixes. Result: cf_ (f32) and xm_ (matrix input).
void Qwen4::mix(const Mix& m, uint32_t T, uint32_t what) {
    struct { float eps; uint32_t is, io; } p{eps_, fn_ ? 4u : T > TMAX ? 320u : 260u, fn_ ? 0u : 256u}; d_.dispatch(k(fk("hc_norm"), 7, 12, what, 64, T), {{&res_}, {&y_}, {fn_ ? &inr_ : &inj_}, {&m.gamma}, {&xn_}, {&xw_}, {&xws_}}, &p, 4, T); step("hc"); if (!(what & 2)) return;
    if (fn_) {
        if (m.inj.h) { struct { uint32_t K, s; } pi{W, 4}; d_.dispatch(ops_.get("mv_f32", {3, 8, {}, 64}), {{&m.inj}, {&xn_}, {&inr_}}, &pi, 4, T); }
        ops_.mul(m.di, xw_, xws_, inj_, T); step("hc"); d_.dispatch(k(m.up.type == G_BF16 ? "hc_up_bf_fn" : "hc_up_fn", 6, 4, 0, 64, T), {{&m.up.b}, {&inj_}, {&xn_}, {&cf_}, {&xm_}, {&xms_}}, &m.di.rows, N / 64, T); step("hc"); return;
    }
    ops_.mul(m.di, xw_, xws_, inj_, T); step("hc"); static const bool split = std::getenv("RX_HC_SPLIT") != nullptr;
    if (T <= TMAX && !split && (m.up.type == G_Q6_K || m.up.type == G_Q5_K || m.up.type == G_Q4_K) && m.up.cols == 256 && m.up.rows == W) {
        d_.dispatch(ops_.get(std::string("hc_up_") + tile_format(m.up.type)->tag, {6, 4, {}, 64}), {{&m.up.b}, {&inj_}, {&xn_}, {&cf_}, {&xm_}, {&xms_}}, &m.di.rows, 32, T); step("hc"); return;
    }
    const uint32_t s = T > TMAX ? (m.di.rows + 63) / 64 * 64 : m.di.rows; d_.dispatch(k("hc_lo", 3, 4, 0, 0, T), {{&inj_}, {&xl_}, {&xls_}}, &s, T); step("hc");
    ops_.mul(m.up, xl_, xls_, g_, T); step("hc"); d_.dispatch(k("hc_gate", 5, 0, 0, 64, T), {{&xn_}, {&g_}, {&cf_}, {&xm_}, {&xms_}}, nullptr, T); step("hc");
}
void Qwen4::gdn(Layer& l, uint32_t T, bool commit) {
    const uint32_t c = cur_, o = 1 - cur_; const bool P = T > TMAX; const Buffer &xq = P ? pq_ : l.xq[c], &co = P ? pc_ : l.co[c], &ab = P ? y4_ : l.ab[c];
    ops_.mul(l.qkvz, xm_, xms_, xq, T);
    if (fn_) { ops_.mul(l.z, xm_, xms_, z_, T); struct { uint32_t K, s; } pa{N, AB}; const Kernel& f = ops_.get("mv_f32", {3, 8, {}, 64}); d_.dispatch(f, {{&l.be}, {&cf_}, {&ab}}, &pa, NV, T); d_.dispatch(f, {{&l.al}, {&cf_}, {&ab, AB * 2}}, &pa, NV, T); }   // rows of 128: beta, then alpha
    else ops_.mul(l.ba, xm_, xms_, ab, T);
    step("gdn in"); const uint64_t ao = fn_ ? AB * 2 : 128; const uint32_t as = fn_ ? AB : 64;
    struct { uint32_t ch, nk, T; float eps; uint32_t commit, xs; } pc{W, 16, T, eps_, commit, XQ}; 
    if (P) { d_.dispatch(ops_.get("gdn_conv_p", {4, 24, {}, 64}), {{&xq}, {&l.st_c}, {&l.conv}, {&co}}, &pc, W / 128, T); d_.barrier(); for (uint32_t i = 0; i < 3; i++) d_.copy(xq, l.st_c, W * 4, uint64_t(T - 3 + i) * XQ * 4, uint64_t(i) * W * 4); }
    else d_.dispatch(ops_.get("gdn_conv", {6, 24, {}, 64}), {{&xq}, {&l.st_c}, {&l.conv}, {&co}, {&l.xq[o]}, ctl()}, &pc, W / 128); step("gdn state");
    struct { uint32_t ch, nk, nv, T, commit, as; } pg{W, 16, NV, T, commit, as}; d_.dispatch(ops_.get("gdn_step", {11, 24, {}, 64}), {{&co}, {&l.st_s}, {&ab, ao}, {&ab}, {&l.dt}, {&l.sa}, {&y1_}, {&l.co[o]}, {&l.ab[o], ao}, {&l.ab[o]}, ctl()}, &pg, 32, NV); step("gdn state");
    struct { uint32_t nv; float eps; uint32_t zs, zo; } po{NV, eps_, fn_ ? NV * 128 : XQ, fn_ ? 0 : W}; d_.dispatch(k("gdn_out_q", 5, 16, 1, 0, T), {{&y1_}, {fn_ ? &z_ : &xq}, {&l.ng}, {&xo_}, {&xos_}}, &po, NV, T); step("gdn state");
    ops_.mul(l.out, xo_, xos_, y_, T); step("gdn out");
}
uint32_t Qwen4::blocks(uint32_t T, uint32_t cap) const { static const bool dense = std::getenv("RX_DEBUG_DENSE") != nullptr; const uint32_t n = (at_ + T) / 4; return dense || n <= BUDGET ? 0 : T > TMAX ? n : std::min((n + 4095) / 4096 * 4096, cap / 4); }
void Qwen4::qsa(Layer& l, uint32_t T, bool keys_only) {
    if (!keys_only) ops_.mul(l.q, xm_, xms_, y1_, T);
    ops_.mul(l.k, xm_, xms_, y2_, T); ops_.mul(l.v, xm_, xms_, y3_, T);
    struct { uint32_t K, s; } p1{N, 128}, p2{N, 512}; d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.ik}, {&cf_}, {&y4_}}, &p1, 128, T); if (!keys_only) d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.iq}, {&cf_}, {&y5_}}, &p2, 512, T); step("attn in");
    struct { uint32_t heads, rot, ctx; float eps, base; int32_t off; } pq{QH, 64, l.cap, eps_, base_, 0}, pk{2, 64, l.cap, eps_, base_, 0};
    if (!keys_only) d_.dispatch(ops_.get("attn_kv", {7, 24, {0, kvq_}, 64}), {{&y1_}, {&l.nq}, {&y3_}, {&qn_}, {&l.kc}, {&l.vc}, ctl()}, &pq, QH, T); d_.dispatch(ops_.get("attn_kv", {7, 24, {1, kvq_}, 64}), {{&y2_}, {&l.nk}, {&y3_}, {&qn_}, {&l.kc}, {&l.vc}, ctl()}, &pk, 2, T);
    const uint32_t ring = RING; d_.dispatch(ops_.get("qsa_raw", {3, 4, {}, 0}), {{&y4_}, {&l.ring}, ctl()}, &ring, T);
    struct { uint32_t rot; float eps, base; } pi{64, eps_, base_}; if (!keys_only) d_.dispatch(ops_.get("qsa_q", {5, 12, {}, 64}), {{&y5_}, {&l.inq}, {&qi_}, ctl(), {&qh_}}, &pi, 4, T); step("attn index");
    struct { uint32_t ring, T, rot; float eps, base; } pp{RING, T, 64, eps_, base_}; d_.dispatch(ops_.get("qsa_pool", {4, 20, {}, 64}), {{&l.ring}, {&l.ink}, {&l.pk}, ctl()}, &pp, T / 4 + 1); step("attn index"); if (keys_only) return;
    const uint32_t nb = blocks(T, l.cap), cap = l.cap / 4 + 1, bud = BUDGET;
    if (nb) for (uint32_t t0 = 0, C = std::min<uint32_t>(128, uint32_t(sc_.size / 4 / cap) / 4 * 4); t0 < T; t0 += C) {   // chunks of tokens, so that the score table stays small
        const uint32_t n = std::min(C, T - t0); struct { uint32_t blocks, t0; } ps{cap, t0};
        static const bool slow = std::getenv("RX_DEBUG_SCORE") != nullptr;
        if (T > TMAX && !slow) d_.dispatch(ops_.get("qsa_mm", {4, 8, {}, 32}), {{&qh_}, {&l.pk}, {&sc_}, ctl()}, &ps, (nb + 127) / 128, (n + 3) / 4); else d_.dispatch(ops_.get("qsa_score", {4, 8, {}, 64}), {{&qi_}, {&l.pk}, {&sc_}, ctl()}, &ps, (nb + 63) / 64, n);
        d_.fill(map_, 0); step("attn index");
        for (uint32_t q = 0; q < 3; q++) { d_.dispatch(ops_.get("qsa_hist", {4, 8, {q}, 0}), {{&sc_}, {&hist_}, {&st_}, ctl()}, &ps, (nb + 16383) / 16384, n); step("attn index"); d_.dispatch(ops_.get("qsa_find", {2, 4, {q}, 64}), {{&hist_}, {&st_}}, &bud, 1, n); step("attn index"); }
        const uint32_t words = cap / 32 + 1; struct { uint32_t blocks, t0, words; } pp2{cap, t0, words}; d_.dispatch(ops_.get("qsa_pick", {4, 12, {}, 0}), {{&sc_}, {&st_}, {&map_}, ctl()}, &pp2, (nb + 255) / 256, n); step("attn index");
        struct { uint32_t words, t0, used; } pl{words, t0, (nb + 31) / 32}; d_.dispatch(ops_.get("qsa_list", {3, 12, {}, 0}), {{&map_}, {&list_}, {&st_}}, &pl, 1, n); step("attn index");
    }
    struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } pa{QH, QH / 2, l.cap, 0, std::getenv("RX_DEBUG_DENSE") ? 1u << 28 : BUDGET}; d_.dispatch(k(fn_ ? kvq_ ? "attn_q12q" : "attn_q12" : kvq_ ? "attn_q8q" : "attn_q8", 8, 20, 0, 64, T), {{&qn_}, {&l.kc}, {&l.vc}, {&y1_}, {&xo_}, {&xos_}, ctl(), {&list_}}, &pa, 2, T); step("attn");
    ops_.mul(l.out, xo_, xos_, y_, T); step("attn");
}
void Qwen4::moe(Layer& l, uint32_t il, uint32_t T) {
    struct { uint32_t K, s; } pr{N, EX + 1}; d_.dispatch(ops_.get("mv_f32", {3, 8, {}, 64}), {{&l.router}, {&cf_}, {&rl_}}, &pr, EX + 1, T); ops_.mul(l.sg, xm_, xms_, y1_, T); ops_.mul(l.su, xm_, xms_, y2_, T); step("moe route");
    d_.dispatch(ops_.get(fk("moe_top"), {4, 4, {}, 64}), {{&rl_}, {&id_}, {&wt_}, {&ex_.use}}, &il, T); const uint32_t b = T * FP / 32; d_.dispatch(k(fk("swiglu_q"), 4, 4, 0, 64, T), {{&y1_}, {&y2_}, {&xo_}, {&xos_}}, &b, (b + 63) / 64); step("moe route");
    if (cut_ && T <= TMAX && il < nl_) { d_.copy(id_, idh_, uint64_t(T) * USED * 4, 0, uint64_t(il) * TMAX * USED * 4); d_.piece_cut(); step("between pieces"); }   // the CPU reads the choice and brings what is missing
    const bool two = l.gu_type != l.up_type;             // gate and up in different formats: two dispatches that write halves of the same rows
    const auto ex = [&](uint32_t type, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, const Buffer& xb, const Buffer& xs, const Buffer& y, uint32_t yst = 0, uint64_t yo = 0) {
        struct { uint32_t rows, sb, xst, yst, first, off, per; } p{rows, K / 256, K / 32, yst ? yst : rows, il * EX, off, per}; const uint32_t split = split_of(type, K / 256, 1); const Buffer* g = ops_.book(type, true); std::vector<Bind> v{{&ex_.table}, {&xb}, {&xs}, {&y, yo}, {&id_}}; if (g) v.push_back({g});
        d_.dispatch(ops_.get("me_" + expert_tag(type), {g ? 6u : 5u, 28, type == G_Q6_K ? std::vector<uint32_t>{split, 64 * split} : std::vector<uint32_t>{split, 0u, 64 * split}, 64}), v, &p, rows / 64, T * USED);
    };
    if (T > TMAX) {   // prefill: instances sorted by expert, matrix cores
        const uint32_t n = T * USED; d_.dispatch(ops_.get(fk("moe_sort"), {4, 4, {}, 0}), {{&id_}, {&slist_}, {&unit_}, {&args_}}, &n, 1); if (!async_) for (auto& c : ex_.cold(il)) d_.copy(*c.src, *c.dst, c.n, c.so, c.dof); step("experts copy");
        const auto big = [&](uint32_t type, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, const Buffer& xb, const Buffer& y, uint64_t arg, uint64_t yo = 0) {
            struct { uint32_t rows, sb, first, off, per; } p{rows, K / 256, il * EX, off, per}; const uint32_t split = split_big(K / 256); const Buffer* g = ops_.book(type, true); std::vector<Bind> v{{&ex_.table2}, {&xb}, {&slist_}, {&unit_}, {&y, yo}}; if (g) v.push_back({g});
            d_.dispatch_indirect(ops_.get("mm_moe_" + expert_tag(type), {g ? 6u : 5u, 20, {split, 32 * split}, 32}), v, &p, args_, arg); };
        big(l.gu_type, 2 * FF, N, 0, USED, xm_, ye_, two ? 24 : 0); if (two) big(l.up_type, 2 * FF, N, uint32_t(g_bytes_[il]), USED, xm_, ye_, 24, FF * 4); ops_.mul(l.sd, xo_, xos_, y3_, T); step("experts gate+up");
        moe_activate(il, T, n); step("moe route"); big(l.dn_type, N, FP, uint32_t(gu_bytes_[il]), 1, xe_, yd_, 12); step("experts down");
        d_.dispatch(ops_.get(fk("moe_sum"), {4, 0, {}, 0}), {{&yd_}, {&wt_}, {&y3_}, {&y_}}, nullptr, T); step("moe route"); return;
    }
    ex(l.gu_type, two ? FF : 2 * FF, N, 0, USED, xm_, xms_, ye_, 2 * FF); if (two) ex(l.up_type, FF, N, uint32_t(g_bytes_[il]), USED, xm_, xms_, ye_, 2 * FF, FF * 4); ops_.mul(l.sd, xo_, xos_, y3_, T); ops_.read += T * USED * gu_bytes_[il]; step("experts gate+up");
    moe_activate(il, T, T * USED); step("moe route");
    ex(l.dn_type, N, FP, uint32_t(gu_bytes_[il]), 1, xe_, xes_, yd_); ops_.read += uint64_t(T) * USED * tile_format(l.dn_type)->bytes * N * (FP / 256); step("experts down");
    d_.dispatch(ops_.get(fk("moe_sum"), {4, 0, {}, 0}), {{&yd_}, {&wt_}, {&y3_}, {&y_}}, nullptr, T); step("moe route");
}
// Rows of the n-gram table: hashes of the token with its one and two predecessors; an end-of-text token cuts the window.
void Qwen4::ngram_rows(uint32_t T, uint32_t row) {
    std::vector<const uint8_t*> r(T * 16); const uint64_t rb = row_bytes(ple_->type, N / 16);
    for (uint32_t t = 0; t < T; t++) {
        const size_t at = pos + t; int64_t c[3] = {toks_[at], 0, 0}; bool cut = false; for (size_t s = 1; s < 3; s++) { const int32_t x = at >= s ? toks_[at - s] : -1; cut = cut || x < 0 || x == ple_eos_; c[s] = cut ? ple_eos_ : x; }
        uint64_t m = uint64_t(c[0]) * mult_[0]; for (uint32_t n = 2; n <= 3; n++) { m ^= uint64_t(c[n - 1]) * mult_[n - 1]; for (uint32_t g = 0; g < 8; g++) { const uint32_t h = (n - 2) * 8 + g; r[t * 16 + h] = ple_->data + (m % hsize_[h] + hoff_[h]) * rb; } }
    }
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e; for (auto p : r) e.push_back({const_cast<uint8_t*>(p), rb}); PrefetchVirtualMemory(GetCurrentProcess(), e.size(), e.data(), 0);   // all disk reads at once
    for (size_t i = 0; i < r.size(); i++) dequant_row(ple_->type, r[i], static_cast<float*>(pe_.map) + (size_t(row) * 16 + i) * (N / 16), N / 16);
    // Every row lies on another page. Windows would keep all of them in this process (up to 64 KB per token); hand them back to the file cache.
    if ((ple_rows_ += r.size()) > 100000) { VirtualUnlock(const_cast<uint8_t*>(ple_->data), SIZE_T(ple_->bytes)); ple_rows_ = 0; }
}
void Qwen4::ngram(uint32_t T) {
    struct { uint32_t K, s; } p1{N, W}, p2{N, N}; d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&pkey_}, {&pe_}, {&key_}}, &p1, W, T); d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&pval_}, {&pe_}, {&val_}}, &p2, N, T); step("ngram");
    struct { float eps; uint32_t ring; } pg{eps_, RING}; d_.dispatch(ops_.get(fk("ple_gate"), {8, 8, {}, 64}), {{&res_}, {&key_}, {&val_}, {&pnk_}, {&pnq_}, {&pnc_}, {&pring_}, ctl()}, &pg, 4, T); step("ngram");
    const uint32_t ring = RING; d_.dispatch(ops_.get(fk("ple_conv"), {4, 4, {}, 0}), {{&res_}, {&pring_}, {&pconv_}, ctl()}, &ring, 4, T); step("ngram");
}
void Qwen4::put_token(uint32_t slot, int32_t t) {
    static_cast<uint32_t*>(ids_.map)[slot] = uint32_t(t); if (uint32_t(t) < nsub_) return;
    float e[2560]; dequant_row(emb_->type, emb_->data + uint64_t(t) * row_bytes(emb_->type, N), e, N); std::memcpy(static_cast<float*>(ecpu_.map) + uint64_t(slot) * N, e, N * 4);
}
// Draft block: the token at position q with the residual streams of position q-1 predicts token q+1. Results: ids_[dst], new streams in h2_.
// The draft block remembers only the last few thousand tokens: its cache is a window of l.cap cells, cell 0 = position dbase_. Before it is full
// the newer part moves to the front, by a multiple of RING so that the ring of raw index keys stays valid.
void Qwen4::draft_room(uint32_t T) {
    Layer& l = L_[nl_]; const uint32_t n = pos - dbase_; if (n + T + 16 <= l.cap || l.cap == ctx) return;
    const uint32_t by = (n - RING) / RING * RING, rest = n - by; const uint64_t cell = kvq_ ? 136 : 512; if (rest > by) throw std::runtime_error("draft window too small for this pass size");
    d_.begin(); for (Buffer* b : {&l.kc, &l.vc}) for (uint64_t h = 0; h < 2; h++) d_.copy(*b, *b, rest * cell, (h * l.cap + by) * cell, h * l.cap * cell); d_.copy(l.pk, l.pk, std::max<uint64_t>(256, uint64_t(rest / 4) * 256), uint64_t(by / 4) * 256, 0); d_.submit(); dbase_ += by; depoch_++;
}
void Qwen4::draft_slot(uint32_t slot, uint32_t p) { auto* u = static_cast<uint32_t*>(ctl_.map) + slot * 64; u[0] = p - dbase_; u[1] = 0; u[2] = dbase_; rope_words(u, ~0u); }
void Qwen4::add_image(const ImageSpan& s) {
    const uint32_t n = s.gw * s.gh;
    if (!n || !s.data || s.data->size() != size_t(n) * N) throw std::runtime_error("the image projector does not belong to this model");
    if (s.at < pos || (!img_.empty() && s.at < img_.back().at + img_.back().n) || s.at + n > ctx) throw std::runtime_error("image out of place or context full");
    const uint32_t d0 = img_.empty() ? 0 : img_.back().delta1;
    img_.push_back({s.at, n, s.gw, s.at + d0, d0, d0 + std::max(s.gw, s.gh) - n, s.data});
}
void Qwen4::rope_words(uint32_t* u, uint32_t end) const {
    const Img* g = nullptr; for (const auto& i : img_) if (i.at < end) g = &i;
    const uint32_t w[8] = {g ? g->at : 0, g ? g->n : 0, g ? g->gw : 1, g ? g->p0 : 0, g ? g->delta0 : 0, g ? g->delta1 : 0, h_end_, w_end_};
    std::memcpy(u + 3, w, sizeof w);
}
void Qwen4::draft_block(uint32_t src, uint32_t T, const Buffer& hid, uint32_t row, uint32_t slot, uint32_t at, uint32_t dst) {
    slot_ = slot; at_ = at - dbase_; Layer& l = L_[nl_]; const bool P = T > TMAX; struct { uint32_t n, nsub, src; } pe{N, nsub_, src}; d_.dispatch(ops_.get(emb_->type == G_BF16 ? "embed_bf" : emb_->type == G_Q5_K ? "embed_q5" : emb_->type == G_Q8_0 ? "embed_q8" : "embed", {4, 12, {}, 64}), {{&etab_}, {&ids_}, {&ecpu_}, {&me_}}, &pe, 1, T); d_.barrier();
    d_.dispatch(k("hc_in", 6, 4, 0, 0, T), {{&me_}, {&hid, uint64_t(row) * W * 4}, {&enorm_}, {&hnorm_}, {&xw_}, {&xws_}}, &eps_, T); d_.barrier();
    if (P) ops_.mul(eh_, xw_, xws_, res_, T * 4); else for (uint32_t c = 0, n; c < T * 4; c += n) { n = T * 4 - c >= 8 ? 8 : 4; ops_.mul_at(eh_, {&xw_, uint64_t(c) * 8192}, {&xws_, uint64_t(c) * 1024}, {&res_, uint64_t(c) * N * 4}, n); }
    step("draft"); mix(l.a, T, 2); if (dst == ~0u) { qsa(l, T, true); return; }
    qsa(l, T); mix(l.f, T, 3); moe(l, nl_, T); mix(mtp_head_, T, 3); d_.copy(res_, h2_, W * 4, uint64_t(T - 1) * W * 4, 0);
    ops_.mul_at(head_, {&xm_, uint64_t(T - 1) * N * 2}, {&xms_, uint64_t(T - 1) * N / 4}, {&lg_}, 1, nsub_); step("draft");
    struct { uint32_t n, dst; } pm{nsub_, dst}; d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (nsub_ + 4095) / 4096, 1); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, 1); step("draft");
}
void Qwen4::pass(uint32_t T, bool want, bool commit, bool scores) {
    // Counts decay with the text during prefill too; the first small pass after it rearranges until the placement fits the end of the prompt.
    ex_.before(T, T <= TMAX);
    const double t0 = now(); const bool P = T > TMAX; const uint64_t rb = row_bytes(emb_->type, N); std::vector<std::thread> th; const uint32_t nt = P ? 4 : 1; slot_ = 0; at_ = pos; static_cast<uint32_t*>(ctl_.map)[0] = pos; static_cast<uint32_t*>(ctl_.map)[1] = keep_;
    // A pass holds either text or (part of) one picture, see prefill_impl.
    const Img* im = nullptr; for (const auto& g : img_) if (pos >= g.at && pos < g.at + g.n) im = &g;
    rope_words(static_cast<uint32_t*>(ctl_.map), pos + T);
    const auto rows = [&](uint32_t w) { std::vector<float> e(N); for (uint32_t i = w; i < T; i += nt) { if (im) { std::memcpy(static_cast<float*>(em_.map) + i * N, im->data->data() + size_t(pos + i - im->at) * N, N * 4); continue; } dequant_row(emb_->type, emb_->data + uint64_t(toks_[pos + i]) * rb, e.data(), N); std::memcpy(static_cast<float*>(em_.map) + i * N, e.data(), N * 4); } };
    if (P) for (uint32_t w = 0; w < nt; w++) th.emplace_back(rows, w); else rows(0);
    ngram_rows(T); for (auto& x : th) x.join();
    const bool keepable = !P && !profile && !std::getenv("RX_DUMP"); Device::Recording* old = nullptr; const uint64_t key = uint64_t(blocks(T, ctx)) << 24 | uint64_t(mtp_ ? last_ : 0) << 12 | uint64_t(scores) << 10 | uint64_t(commit && !skip_ && !im) << 9 | uint64_t(commit) << 8 | T << 4 | cur_ << 1 | uint32_t(want);
    if (keepable) { auto i = rec_.find(key); if (i != rec_.end()) old = &i->second; else if (rec_.size() > 64) { for (auto& r : rec_) d_.free(r.second); rec_.clear(); } }
    const bool feed = mtp_ && commit && !skip_ && !im; if (feed) { draft_room(T); draft_slot(15, pos); }
    if (feed) for (uint32_t i = 0; i < T; i++) put_token((P ? PTOK : TOK) + i, toks_[pos + i]);
    // With experts on the disk a small pass runs in pieces: after the router of a layer the CPU brings the chosen experts.
    const bool pieces = cut_ && !P; if (pieces && mtp_) throw std::runtime_error("experts on the disk: the draft block cannot be used");
    const auto run_pieces = [&](const Device::Pieces& q) { double w = 0; d_.pieces_start(q); n_pass_++; n_piece_ += q.cb.size(); for (size_t i = 0; i < q.cb.size(); i++) { w += d_.piece_run(q.cb[i]); const double a = now(); if (i < nl_) ex_.need(uint32_t(i), static_cast<const uint32_t*>(idh_.map) + i * TMAX * USED, size_t(T) * USED); t_need_ += now() - a; } d_.pieces_finish(); t_piece_ += w; return w; };
    if (pieces && keepable) if (auto i = prec_.find(key); i != prec_.end()) { run_pieces(i->second); gpu_s = d_.between(0, 1); cur_ = 1 - cur_; keep_ = fresh_ = 0; last_ = T; pos += T; cpu_s = now() - t0 - gpu_s; return; }
    if (old) { const double w = d_.replay(*old); gpu_s = d_.between(0, 1); cur_ = 1 - cur_; keep_ = fresh_ = 0; last_ = T; pos += T; cpu_s = now() - t0 - w; return; }
    // Prefill: the copy queue brings the cold experts of layer i while layer i-1 computes; layers with the same parity share a scratch area.
    async_ = P && !profile && !std::getenv("RX_NO_ASYNC"); const auto fetch = [&](uint32_t i) { d_.copy_part(ex_.cold(i), i < 2 ? 0 : i - 1); };
    if (P && ex_.on_disk()) async_ = true; if (async_) { d_.parts_begin(); fetch(0); } else if (pieces) d_.pieces_begin(); else if (keepable) d_.begin_static(); else d_.begin();
    const uint32_t a = d_.stamp(); if (mtp_ && last_) d_.copy(hh_, hh_, W * 4, uint64_t(last_) * W * 4, 0);   // hidden state of the last token to row 0
    for (uint32_t i = 0; i < T; i++) for (uint32_t s = 0; s < 4; s++) d_.copy(em_, res_, N * 4, uint64_t(i) * N * 4, (uint64_t(i) * 4 + s) * N * 4); step("embed");
    static const uint32_t stop = std::getenv("RX_DEBUG_LAYERS") ? uint32_t(atoi(std::getenv("RX_DEBUG_LAYERS"))) : ~0u;   // run only the first layers and hash the buffers
    // RX_DUMP=file: sublayer outputs of prefill passes as [layer, kind, tokens] + f32 values, for tests/compare_layers.py (needs RX_NO_ASYNC=1)
    static const char* dp = std::getenv("RX_DUMP"); const auto dump = [&](uint32_t il, uint32_t kind, const Buffer& b) { if (!dp) return; std::vector<float> v(size_t(T) * N); d_.submit(); d_.download(b, v.data(), v.size() * 4); d_.begin(); std::FILE* f = std::fopen(dp, "ab"); const uint32_t h[3] = {il, kind, T}; std::fwrite(h, 4, 3, f); std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); };
    for (uint32_t i = 0; i < std::min(nl_, stop); i++) {
        Layer& l = L_[i]; if (i == ple_layer_) { mix(l.a, T, i ? 1 : 0); ngram(T); mix(l.a, T, 2); } else mix(l.a, T, i ? 3 : 2);
        dump(i, 0, cf_); if (l.attn) qsa(l, T); else gdn(l, T, commit);
        dump(i, 1, y_); mix(l.f, T, 3); dump(i, 2, cf_); moe(l, i, T); dump(i, 3, y_); if (async_) { if (i + 1 < nl_) fetch(i + 1); d_.compute_part(i + 1, false); }
    }
    if (mtp_) { mix(head_mix_, T, 1); d_.copy(res_, hh_, uint64_t(T) * W * 4, 0, W * 4); step("hc"); }   // the draft block reads the residual streams
    uint32_t nl = T;
    if (scores && (!P || want)) {
        mix(head_mix_, T, mtp_ ? 2 : 3); if (P) { nl = 1; const uint32_t nb = N / 32; d_.dispatch(ops_.get("quant_x", {3, 4, {0}, 64}), {{&cf_, uint64_t(T - 1) * N * 4}, {&xm_}, {&xms_}}, &nb, (nb + 63) / 64); d_.barrier(); }   // logits of the last token only
        ops_.mul(head_, xm_, xms_, lg_, nl); step("lm head");
        struct { uint32_t n, dst; } pm{vocab, 0}; d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (vocab + 4095) / 4096, nl); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, nl); if (want) d_.copy(lg_, logits_, uint64_t(nl) * vocab * 4); step("argmax");
    }
    if (feed && stop == ~0u) draft_block(P ? PTOK : TOK, T, hh_, 0, 15, pos, ~0u);
    d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); double w; if (async_) { d_.compute_part(0, true); w = d_.parts_wait(); } else if (pieces) { auto& q = prec_[key]; q = d_.pieces_end(); w = run_pieces(q); if (!keepable) { d_.free(q); prec_.erase(key); } } else w = d_.submit(); async_ = false; if (keepable && !pieces) rec_[key] = d_.recording(); if (profile) { uint32_t q = a; for (auto& m : marks_) { auto& x = prof[m.n]; x.first += d_.between(q, m.s); x.second += m.bytes; q = m.s; } marks_.clear(); }
    if (stop != ~0u) {
        Layer* q = nullptr; for (uint32_t i = 0; i < stop; i++) if (L_[i].attn) q = &L_[i]; const auto hash = [&](const char* n, const Buffer& b, uint64_t bytes, uint64_t off = 0) { std::vector<uint32_t> v(bytes / 4); d_.download(b, v.data(), bytes, off); uint64_t h = 1469598103934665603ull; for (auto x : v) h = (h ^ x) * 1099511628211ull; std::fprintf(stderr, " %s %08x", n, uint32_t(h >> 32)); };
        std::fprintf(stderr, "hash pos %u T %u:", pos, T); hash("res", res_, uint64_t(T) * W * 4); if (q) { hash("raw", q->ring, uint64_t(T) * 512, uint64_t(pos % RING) * 512); hash("pk", q->pk, uint64_t(pos + T) / 4 * 256); hash("kc", q->kc, uint64_t(pos + T) * 512); hash("vc", q->vc, uint64_t(pos + T) * 512); hash("qi", qi_, uint64_t(T) * 2048); if (blocks(T, ctx)) { hash("list", list_, uint64_t(T) * 2048); hash("st", st_, 1024); hash("sc", sc_, uint64_t(blocks(T, ctx)) * 4); } } hash("xo", xo_, uint64_t(T) * 8192); hash("ids", id_, uint64_t(T) * 32); std::fputs("\n", stderr);
    }
    if (std::getenv("RX_DEBUG_SELECT") && blocks(T, ctx)) {   // how often fewer than 512 blocks have a positive score (last sparse layer, last chunk)
        std::vector<uint32_t> z(2 * 64); d_.download(st_, z.data(), z.size() * 4); const uint32_t n = std::min(64u, P ? (T - 1) % 128 + 1 : T); uint32_t c = 0; for (uint32_t i = 0; i < n; i++) { float f; std::memcpy(&f, &z[2 * i], 4); c += f < 1e-20f; } std::fprintf(stderr, "select: %u of %u tokens fill up with zero-score blocks\n", c, n);
    }
    gpu_s = d_.between(a, b); cur_ = 1 - cur_; keep_ = fresh_ = 0; last_ = T; pos += T; cpu_s = now() - t0 - w;
}
void Qwen4::eval(const int32_t* tok, uint32_t T, bool want) {
    if (!T || T != batch(T) || pos + T > ctx) throw std::runtime_error("eval: bad batch or context full");
    toks_.resize(pos); for (uint32_t i = 0; i < T; i++) { if (tok[i] < 0 || uint32_t(tok[i]) >= vocab) throw std::runtime_error("token out of range"); toks_.push_back(tok[i]); }
    pass(T, want);
}
void Qwen4::verify_lookup(const int32_t* tokens, uint32_t count, std::vector<int32_t>& out) {
    if (!lookup_min_batch() || (count != 4 && count != 8) || count > ctx - pos)
        throw std::runtime_error("invalid Qwen4 or Flash Next lookup pass");
    const uint32_t start = pos;
    // The draft block is brought up to date before the first pass of a run of lookups only: feeding it in every pass cost more
    // than it brought. In a longer run the older tokens are dropped and its window starts anew at the next speculate().
    uint32_t fed = 0;
    if (mtp_) { if (!looked_) { feed_draft(tokens[0]); fed = 1; } else if (fresh_) skip_ = true; }
    toks_.resize(pos);
    toks_.insert(toks_.end(), tokens, tokens + count);
    pass(count, false, false);
    uint32_t accepted = 0;
    while (accepted < count) {
        const int32_t x = int32_t(argmax()[accepted++]);
        out.push_back(x);
        if (accepted == count || x != tokens[accepted]) break;
    }
    pos = start + accepted;
    toks_.resize(pos);
    keep_ = last_ = accepted;
    // As after speculate(): these tokens wait for the draft block together with the next one.
    if (mtp_) for (uint32_t i = fed; i < accepted; i++) put_token(TOK + i - fed, tokens[i]);
    fresh_ = mtp_ ? accepted - fed : 0; looked_ = true;
}
// Gives the draft block the tokens it has not seen yet, `next` last, without drafting: only its keys and values are written.
void Qwen4::feed_draft(int32_t next) {
    const uint32_t m = fresh_; put_token(TOK + m, next);
    if (skip_) { skip_ = false; dbase_ = pos - m; depoch_++; fresh_ = 0; }
    draft_room(m + 1); at_ = pos - dbase_; const uint64_t key = 1ull << 62 | uint64_t(last_) << 12 | m << 4; uint32_t sl = 0;
    auto old = rec_.find(key); const bool rec = old == rec_.end() || profile; if (rec) { if (profile) d_.begin(); else d_.begin_static(); d_.stamp(); }
    for (uint32_t done = 0; done <= m;) { const uint32_t c = batch(m + 1 - done), s = ++sl; draft_slot(s, pos - m + done); if (rec) draft_block(TOK + done, c, hh_, last_ - m + done, s, pos - m + done, ~0u); done += c; }
    if (!rec) { d_.replay(old->second); return; }
    d_.stamp(); d_.submit(); if (!profile) { rec_[key] = d_.recording(); return; }
    uint32_t q = 0; for (auto& x : marks_) { auto& y = prof["draft"]; y.first += d_.between(q, x.s); y.second += x.bytes; q = x.s; } marks_.clear();
}
void Qwen4::prefill(const int32_t* t, uint32_t n) { prefill_impl(t, n, true); }
void Qwen4::prefix(const int32_t* t, uint32_t n) { prefill_impl(t, n, false); }
void Qwen4::prefill_impl(const int32_t* t, uint32_t n, bool scores) {
    if (!n || pos + n > ctx) throw std::runtime_error("prefill: empty prompt or context full");
    if (looked_) { if (fresh_ || skip_) { skip_ = false; dbase_ = pos; depoch_++; } looked_ = false; }   // tokens of a lookup run the draft block never got
    double g = 0; const double t0 = now(); for (uint32_t i = 0; i < n; i++) if (t[i] < 0 || uint32_t(t[i]) >= vocab) throw std::runtime_error("token out of range");
    // Text and pictures take their inputs and positions differently: cut at every border.
    for (const auto& im : img_) for (const uint32_t border : {im.at, im.at + im.n}) if (border > pos && border - pos < n) {
        const uint32_t c = border - pos; prefill_impl(t, c, false); g = gpu_s; prefill_impl(t + c, n - c, scores); gpu_s += g; cpu_s = now() - t0 - gpu_s; return;
    }
    if (keep_ && n > TMAX) { eval(t, 1); g += gpu_s; t++; n--; }
    // Far from the end of a long prompt the draft block is not fed; its window then starts anew.
    static const uint32_t big = std::getenv("RX_BIG_FROM") ? uint32_t(atoi(std::getenv("RX_BIG_FROM"))) : 48, small = std::getenv("RX_SMALL_MAX") ? uint32_t(atoi(std::getenv("RX_SMALL_MAX"))) : TMAX;   // for tests: other pass sizes
    while (n > big) { const uint32_t c = std::min(n, PMAX); toks_.resize(pos); toks_.insert(toks_.end(), t, t + c); if (mtp_ && n - c > DCAP / 2) skip_ = true; else if (skip_) { skip_ = false; dbase_ = pos; depoch_++; } pass(c, scores && c == n, true, scores && c == n); g += gpu_s; t += c; n -= c; if (n > 48) rest(true); } rest(false);
    while (n) { const uint32_t c = batch(std::min(n, small)); toks_.resize(pos);
        toks_.insert(toks_.end(), t, t + c);
        pass(c, scores && c == n, true, scores && c == n);
        g += gpu_s; t += c; n -= c; if (scores && !n && c > 1) { static_cast<uint32_t*>(ids_.map)[0] = argmax()[c - 1]; auto* l = static_cast<float*>(logits_.map); std::memcpy(l, l + uint64_t(c - 1) * vocab, uint64_t(vocab) * 4); } }
    for (const auto& im : img_) if (pos == im.at + im.n) { skip_ = false; dbase_ = pos; depoch_++; }   // the draft block saw nothing of the picture: its window starts anew
    gpu_s = g; cpu_s = now() - t0 - g;
}
uint32_t Qwen4::speculate(int32_t next, uint32_t nd, std::vector<int32_t>& out, const Pick& pick) {
    if (!mtp_ || !nsub_) throw std::runtime_error("model has no draft block"); if (!nd || nd + 1 != batch(nd + 1) || pos + nd + 1 > ctx) throw std::runtime_error("speculate: bad draft length or context full");
    const double t0 = now(); const uint32_t m = fresh_, D = TOK + 8; auto* id = static_cast<uint32_t*>(ids_.map); put_token(TOK + m, next); put_token(D, next);
    // drafts: first the certain tokens with their real hidden states, then a chain on the block's own output; one recorded submit
    looked_ = false; if (skip_) { skip_ = false; dbase_ = pos - m; depoch_++; fresh_ = 0; } draft_room(nd + 1); at_ = pos - dbase_; const uint64_t key = 1ull << 63 | uint64_t(blocks(1, L_[nl_].cap)) << 24 | uint64_t(last_) << 12 | m << 4 | nd; uint32_t sl = 0; const auto at = [&](uint32_t p) { if (++sl > 14) throw std::runtime_error("too many draft steps"); draft_slot(sl, p); return sl; };
    auto old = rec_.find(key); const bool rec = old == rec_.end() || profile; if (rec) { if (profile) d_.begin(); else d_.begin_static(); d_.stamp(); }
    for (uint32_t done = 0; done <= m;) { const uint32_t c = batch(m + 1 - done), s = at(pos - m + done); if (rec) draft_block(TOK + done, c, hh_, last_ - m + done, s, pos - m + done, done + c > m ? D + 1 : ~0u); done += c; }
    for (uint32_t i = 1; i < nd; i++) { const uint32_t s = at(pos + i); if (rec) draft_block(D + i, 1, h2_, 0, s, pos + i, D + 1 + i); }
    double g = 0; if (rec) { const uint32_t e = d_.stamp(); d_.submit(); if (!profile) rec_[key] = d_.recording(); else { uint32_t q = 0; for (auto& x : marks_) { auto& y = prof["draft"]; y.first += d_.between(q, x.s); y.second += x.bytes; q = x.s; } marks_.clear(); } g = d_.between(0, e); } else { d_.replay(old->second); g = d_.between(0, 1); }
    std::vector<uint32_t> dr(id + D + 1, id + D + 1 + nd); toks_.resize(pos); toks_.push_back(next); for (auto x : dr) toks_.push_back(int32_t(x));
    const uint32_t P0 = pos; pass(nd + 1, bool(pick), false); uint32_t acc = 0;
    for (;; acc++) { const int32_t x = pick ? pick(logits() + uint64_t(acc) * vocab) : int32_t(id[acc]); out.push_back(x); if (acc == nd || uint32_t(x) != dr[acc]) break; }
    for (uint32_t i = 0; i < acc; i++) put_token(TOK + i, int32_t(dr[i]));
    pos = P0 + acc + 1; toks_.resize(pos); keep_ = last_ = acc + 1; fresh_ = acc; gpu_s += g; cpu_s = now() - t0 - gpu_s; return acc;
}
void Qwen4::warmup(uint32_t nd) {
    // A long dummy prefill would stream the entire disk tier just to warm
    // kernels. Prime the decode path and defer large kernels to real prompts.
    if (ex_.on_disk() && !mtp_) {
        const int32_t token = 0;
        eval(&token, 1, true);
        reset();
        ex_.reset();
        return;
    }
    std::vector<int32_t> x(8, 0); for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) eval(x.data(), k, k == 1); x.assign(200, 0); reset(); prefill(x.data(), 200); if (mtp_ && nd) { std::vector<int32_t> o; for (int i = 0; i < 4; i++) speculate(0, nd, o); } reset(); ex_.reset(); }
static const uint32_t ROWS = 16;    // rows of the position rings that a snapshot keeps
void Qwen4::save(uint32_t s) {
    if (keep_) throw std::runtime_error("save: uncommitted tokens"); Snap& n = snap_[s]; uint64_t size = 0; for (auto& l : L_) size += l.attn ? ROWS * 512 : l.st_c.size + l.st_s.size; size += uint64_t(ROWS) * W * 4 + W * 4;
    if (!n.b.h) n.b = d_.alloc(size, Mem::Device); d_.begin(); uint64_t o = 0; const auto ring = [&](const Buffer& b, uint64_t rb, uint32_t at) { for (uint32_t i = 1; i <= ROWS; i++) { if (at >= i) d_.copy(b, n.b, rb, (at - i) % RING * rb, o); o += rb; } };
    for (auto& l : L_) if (l.attn) ring(l.ring, 512, &l == &L_[nl_ - 1] + 1 ? pos - dbase_ : pos); else { d_.copy(l.st_c, n.b, l.st_c.size, 0, o); o += l.st_c.size; d_.copy(l.st_s, n.b, l.st_s.size, 0, o); o += l.st_s.size; } ring(pring_, W * 4, pos); if (mtp_) d_.copy(hh_, n.b, W * 4, uint64_t(last_) * W * 4, o); d_.submit(); n.pos = pos; n.toks = toks_; n.img = img_; n.dbase = dbase_; n.epoch = depoch_; n.skip = skip_;
}
void Qwen4::restore(uint32_t s) {
    Snap& n = snap_[s]; if (!n.b.h) throw std::runtime_error("restore: empty slot"); pos = n.pos; toks_ = n.toks; img_ = n.img; keep_ = 0; skip_ = n.skip; const bool fresh = n.epoch != depoch_; dbase_ = n.dbase; d_.begin(); uint64_t o = 0; const auto ring = [&](const Buffer& b, uint64_t rb, uint32_t at) { for (uint32_t i = 1; i <= ROWS; i++) { if (at >= i) d_.copy(n.b, b, rb, o, (at - i) % RING * rb); o += rb; } };
    for (auto& l : L_) if (l.attn) ring(l.ring, 512, &l == &L_[nl_ - 1] + 1 ? pos - dbase_ : pos); else { d_.copy(n.b, l.st_c, l.st_c.size, o, 0); o += l.st_c.size; d_.copy(n.b, l.st_s, l.st_s.size, o, 0); o += l.st_s.size; } ring(pring_, W * 4, pos); if (mtp_) d_.copy(n.b, hh_, W * 4, o, 0); d_.submit(); last_ = fresh_ = 0; if (fresh) { dbase_ = pos; depoch_++; }   // the window has moved since: the draft block starts with an empty one
}
// State file: header, tokens, then the parts in the order of state_io, then a checksum. Only the used part of each cache is written.
void Qwen4::state_io(const std::function<void(const Buffer&, uint64_t, uint64_t)>& f) {
    const uint64_t cell = kvq_ ? 136 : 512; const auto ring = [&](const Buffer& b, uint64_t rb, uint32_t at) { for (uint32_t i = 1; i <= std::min(at, ROWS); i++) f(b, (at - i) % RING * rb, rb); };
    for (auto& l : L_) if (l.attn) { const uint32_t n = &l == &L_[nl_ - 1] + 1 ? pos - dbase_ : pos; for (Buffer* b : {&l.kc, &l.vc}) for (uint64_t h = 0; h < 2; h++) f(*b, h * l.cap * cell, n * cell); f(l.pk, 0, uint64_t(n / 4) * 256); ring(l.ring, 512, n); } else { f(l.st_c, 0, l.st_c.size); f(l.st_s, 0, l.st_s.size); }
    ring(pring_, W * 4, pos); if (mtp_) f(hh_, 0, W * 4);
}
struct StateHead { char magic[8]; uint32_t version, vocab, layers, pos, kvq, mtp, dbase, context; uint64_t id_bytes; };
static uint64_t mix64(uint64_t h, const void* p, size_t n) { const auto* w = static_cast<const uint64_t*>(p); for (size_t i = 0; i < n / 8; i++) h = (h ^ w[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29; return h; }
size_t Qwen4::state_size() {
    size_t bytes = sizeof(StateHead) + state_id_.size() + pos * 4ull + 8;
    state_io([&](const Buffer&, uint64_t, uint64_t n) { bytes += n; });
    return bytes;
}
// Keep the same live regions as a serialized checkpoint. Token IDs stay on
// the CPU, attention buffers and recurrent state move in one GPU submission.
void Qwen4::transfer_session(uint64_t offset, bool save) {
    d_.begin();
    state_io([&](const Buffer& b, uint64_t off, uint64_t n) {
        if (!n) return;
        if (save) d_.copy(b, session_pool_, n, off, offset);
        else d_.copy(session_pool_, b, n, offset, off);
        offset += n;
    });
    d_.submit();
}
bool Qwen4::park_gpu(const std::string& name) {
    if (!session_pool_.h || keep_ || !img_.empty() || name.empty() || pos != toks_.size()) return false;
    if (last_) return false;
    if (skip_) { skip_ = false; dbase_ = pos; depoch_++; }
    // First fit. Released spans coalesce implicitly, without moving live data.
    const uint64_t bytes = (state_size() + 0xfffffull) & ~0xfffffull;   // whole MiB: a state that grew a little fits the hole it left
    uint64_t offset = 0;
    auto it = parked_.begin();
    for (; it != parked_.end(); ++it) {
        if (it->offset - offset >= bytes) break;
        offset = it->offset + it->bytes;
    }
    if (bytes > session_pool_.size - offset) {   // no hole is big enough: if the free bytes together are, move the parked states together
        uint64_t used = 0; for (const auto& p : parked_) used += p.bytes;
        if (bytes > session_pool_.size - used) return false;
        uint64_t end = 0, moved = 0; d_.begin();
        for (auto& p : parked_) {   // in order of offset; a copy inside one buffer must not overlap itself, so no piece is longer than the distance
            if (const uint64_t gap = p.offset - end) { for (uint64_t at = 0; at < p.bytes; at += gap) { d_.copy(session_pool_, session_pool_, std::min(gap, p.bytes - at), p.offset + at, end + at); d_.barrier(); } moved += p.bytes; p.offset = end; }
            end += p.bytes;
        }
        d_.submit(); std::fprintf(stderr, "GPU session pool: %llu MiB moved together\n", (unsigned long long)(moved >> 20));
        offset = end; it = parked_.end();
    }
    transfer_session(offset, true);
    parked_.insert(it, Parked{name, toks_, dbase_, offset, bytes});
    return true;
}
bool Qwen4::parked_gpu(const std::string& name, const std::vector<int32_t>& prompt, size_t cut) const {
    return std::any_of(parked_.begin(), parked_.end(), [&](const Parked& p) { return p.name == name && p.tokens.size() == cut && std::equal(p.tokens.begin(), p.tokens.end(), prompt.begin()); });
}
bool Qwen4::resume_gpu(const std::string& name) {
    for (auto it = parked_.begin(); it != parked_.end(); ++it) {
        if (it->name != name) continue;
        toks_ = std::move(it->tokens);
        pos = uint32_t(toks_.size());
        dbase_ = it->base;
        const auto offset = it->offset;
        parked_.erase(it);
        transfer_session(offset, false);
        return true;
    }
    return false;
}
void Qwen4::write_state(const WriteState& write) {
    if (!img_.empty()) throw std::runtime_error("conversations with images cannot be saved yet");
    if (keep_) throw std::runtime_error("store: uncommitted tokens"); if (skip_) { skip_ = false; dbase_ = pos; depoch_++; } if (mtp_ && last_) { d_.begin(); d_.copy(hh_, hh_, W * 4, uint64_t(last_) * W * 4, 0); d_.submit(); last_ = fresh_ = 0; }
    StateHead h{{'R','X','S','T','A','T','E','3'}, 3, vocab, nl_, pos, kvq_, mtp_, dbase_, ctx, state_id_.size()};
    write(reinterpret_cast<const char*>(&h), sizeof h);
    write(state_id_.data(), state_id_.size());
    write(reinterpret_cast<const char*>(toks_.data()), pos * 4ull);
    uint64_t sum = mix64(1, &h, sizeof h);
    for (auto token : toks_) sum = sum * 31 + uint32_t(token);
    std::vector<char> v;
    state_io([&](const Buffer& b, uint64_t off, uint64_t n) {
        for (uint64_t o = 0; o < n; o += 16u << 20) {
            v.resize(std::min<uint64_t>(16u << 20, n - o));
            d_.download(b, v.data(), v.size(), off + o);
            sum = mix64(sum, v.data(), v.size());
            write(v.data(), v.size());
        }
    });
    write(reinterpret_cast<const char*>(&sum), sizeof sum);
}
void Qwen4::read_state(const ReadState& read) {
    StateHead h{};
    read(reinterpret_cast<char*>(&h), sizeof h);
    if (std::memcmp(h.magic, "RXSTATE3", 8) || h.version != 3) throw std::runtime_error("old or invalid state format");
    if (h.context != ctx) throw std::runtime_error("context length differs");
    if (h.kvq != uint32_t(kvq_)) throw std::runtime_error("cache bits differ");
    std::string id(state_id_.size(), 0);
    if (h.id_bytes != id.size()) throw std::runtime_error("model file differs");
    read(id.data(), id.size());
    if (id != state_id_ || h.vocab != vocab || h.layers != nl_ || h.mtp != uint32_t(mtp_))
        throw std::runtime_error("model file or MTP configuration differs");
    if (h.pos > ctx || h.dbase > h.pos || (mtp_ && h.pos - h.dbase > DCAP))
        throw std::runtime_error("invalid cache positions");
    reset();
    pos = h.pos; dbase_ = h.dbase; last_ = fresh_ = 0;
    toks_.resize(pos);
    read(reinterpret_cast<char*>(toks_.data()), pos * 4ull);
    uint64_t sum = mix64(1, &h, sizeof h), want = 0;
    for (auto token : toks_) {
        if (uint32_t(token) >= vocab) throw std::runtime_error("invalid state token");
        sum = sum * 31 + uint32_t(token);
    }
    std::vector<char> v;
    state_io([&](const Buffer& b, uint64_t off, uint64_t n) {
        for (uint64_t o = 0; o < n; o += 16u << 20) {
            v.resize(std::min<uint64_t>(16u << 20, n - o));
            read(v.data(), v.size());
            sum = mix64(sum, v.data(), v.size());
            d_.upload(b, v.data(), v.size(), off + o);
        }
    });
    read(reinterpret_cast<char*>(&want), sizeof want);
    if (sum != want) throw std::runtime_error("state checksum mismatch");
}
void Qwen4::store(const std::string& path) {
    const auto tmp = path + ".part";
    std::ofstream f(tmp, std::ios::binary);
    write_state([&](const char* p, size_t n) {
        if (!f.write(p, std::streamsize(n))) throw std::runtime_error("cannot write " + tmp);
    });
    f.close();
    if (!f || !MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::runtime_error("cannot publish " + path);
}
void Qwen4::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    read_state([&](char* p, size_t n) {
        if (!f.read(p, std::streamsize(n))) throw std::runtime_error("missing or truncated state file");
    });
}
std::string Qwen4::usage() const { return ex_.usage(); }
}
