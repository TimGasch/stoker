#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "model.hpp"
#include "ops.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <thread>
#include <chrono>
#include <fstream>
#include <stdexcept>
namespace rx {
// Sylvester-ordered Walsh-Hadamard transform of 1024 values, unscaled (the same butterflies as shaders/prism.comp).
static void walsh(float* v) { for (uint32_t h = 1; h < 1024; h *= 2) for (uint32_t i = 0; i < 1024; i += 2 * h) for (uint32_t j = i; j < i + h; j++) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; } }
static uint32_t sh_pad(uint32_t share, uint32_t T) { const uint32_t u = share % 4 ? 64 : 32; return (T + u - 1) / u * u; }   // attn_mm.comp works on 128 rows = tokens * heads that share a key
Model::Mat Model::mat(const std::string& n) {
    const Tensor& t = src_->get(n); Mat m; m.cols = uint32_t(t.ne[0]); m.rows = uint32_t(t.ne[1]); m.type = t.type;
    if (t.type == G_IQ4_NL || t.type == G_NVFP4) lookup_ok_ = false;
    if (t.type == G_F32) { m.b = vec(n); return m; }                               // small matrices, multiplied by mv_f.comp
    if (m.cols % 256) throw std::runtime_error(n + ": row length is not a multiple of 256");
    const uint64_t tiles = (m.rows + 63) / 64;
    const TileFmt* tf = tile_format(t.type); if (!tf) throw std::runtime_error(n + ": quantisation type " + std::to_string(t.type) + " is not supported yet"); book(t.type);   // uploads must not happen while commands are being recorded
    const uint64_t tb = tf->bytes * 64 * (m.cols / 256);
    m.b = d_.alloc(tb * tiles, Mem::Device); stats.weight_bytes += m.b.size;
    upload_tiles(d_, t, m.b, tb);
    return m;
}
Buffer Model::vec(const std::string& n) {
    const Tensor& t = src_->get(n); uint64_t k = 1; for (auto e : t.ne) k *= e;
    std::vector<float> v(k); dequant_row(t.type, t.data, v.data(), k); Buffer b = d_.alloc(k * 4, Mem::Device); d_.upload(b, v.data(), k * 4); stats.weight_bytes += b.size; return b;
}
void Model::load_attn(Layer& l, const std::string& p) {
    l.attn = true; l.q = mat(p + "attn_q.weight"); l.k = mat(p + "attn_k.weight"); l.v = mat(p + "attn_v.weight"); l.out = mat(p + "attn_output.weight"); l.nq = vec(p + "attn_q_norm.weight"); l.nk = vec(p + "attn_k_norm.weight");
    const uint64_t c = uint64_t(kvh_) * ctx * (kvq_ ? 136 : 512); l.kc = d_.alloc(c, Mem::Device); l.vc = d_.alloc(c, Mem::Device); stats.state_bytes += 2 * c;
}
void Model::load_ffn(Layer& l, const std::string& p) {
    l.n1 = vec(p + "attn_norm.weight"); l.n2 = vec(p + "post_attention_norm.weight");
    if (moe_) {
        l.sg = mat(p + "ffn_gate_shexp.weight"); l.su = mat(p + "ffn_up_shexp.weight"); l.sd = mat(p + "ffn_down_shexp.weight"); const Tensor &g = f_.get(p + "ffn_gate_exps.weight"), &u = f_.get(p + "ffn_up_exps.weight"), &dn = f_.get(p + "ffn_down_exps.weight");
        if (g.type != u.type || !tile_format(g.type) || !tile_format(dn.type)) throw std::runtime_error(p + "*_exps: format not supported"); l.gu_type = g.type; l.dn_type = dn.type; book(g.type); book(dn.type); l.gu_bytes = tile_format(g.type)->bytes * 64 * (n_ / 256) * 16;
        std::vector<float> v(size_t(n_) * 257); const Tensor &a = f_.get(p + "ffn_gate_inp.weight"), &b = f_.get(p + "ffn_gate_inp_shexp.weight"); dequant_row(a.type, a.data, v.data(), uint64_t(n_) * 256); dequant_row(b.type, b.data, v.data() + size_t(n_) * 256, n_);
        l.router = d_.alloc(v.size() * 4, Mem::Device); d_.upload(l.router, v.data(), v.size() * 4); stats.weight_bytes += l.router.size; return;
    }
    l.up = mat(p + "ffn_up.weight"); l.gate = mat(p + "ffn_gate.weight"); l.down = mat(p + "ffn_down.weight");
}
Model::Model(Device& d, const std::string& path, uint32_t c, const std::string& mtp_path, uint32_t draft_vocab, uint32_t kv_bits, const ModelOpts* more) : ex_(d), d_(d), f_(path), src_(&f_), kvq_(kv_bits == 4) {
    ctx = (c + 1023) / 1024 * 1024;   // whole slices of attn_mm.comp
   
    const double t0 = now(); const std::string a = f_.str("general.architecture");
    moe_ = a == "qwen35moe"; if (a != "qwen35" && !moe_) throw std::runtime_error("architecture '" + a + "' is not supported by this class");
    auto u = [&](const char* k, double def = 0) { return uint32_t(f_.num(a + "." + k, def)); };
    const uint32_t nmtp = u("nextn_predict_layers"); nl_ = u("block_count") - nmtp; mtp_ = nmtp == 1;
    if (!mtp_ && !mtp_path.empty()) { fm_ = std::make_unique<Gguf>(mtp_path); mtp_ = fm_->find("blk." + std::to_string(nl_) + ".nextn.eh_proj.weight") != nullptr; if (!mtp_) throw std::runtime_error("the MTP file has no matching draft block"); }
    n_ = u("embedding_length"); nff_ = u("feed_forward_length"); heads_ = u("attention.head_count"); kvh_ = u("attention.head_count_kv");
    rot_ = u("rope.dimension_count"); nv_ = u("ssm.time_step_rank"); nk_ = u("ssm.group_count"); const uint32_t every = u("full_attention_interval", 4);
    eps_ = float(f_.num(a + ".attention.layer_norm_rms_epsilon", 1e-6)); base_ = float(f_.num(a + ".rope.freq_base", 1e7));
    if (auto i = f_.kv.find(a + ".rope.dimension_sections"); i != f_.kv.end() && i->second.nums.size() >= 3) { h_end_ = 3 * uint32_t(i->second.nums[1]); w_end_ = 3 * uint32_t(i->second.nums[2]); }
    if (u("attention.key_length") != 256 || u("ssm.state_size") != 128 || u("ssm.conv_kernel") != 4 || n_ > 8192 || rot_ > 64 || (heads_ != 4 * kvh_ && heads_ != 6 * kvh_ && heads_ != 8 * kvh_) || (nv_ != nk_ && nv_ % nk_)) throw std::runtime_error("unsupported head geometry");
    if (moe_ && (n_ != 2048 || u("expert_count") != 256 || u("expert_used_count") != 8 || u("expert_feed_forward_length") != 512 || u("expert_shared_feed_forward_length", 512) != 512)) throw std::runtime_error("unsupported expert geometry"); if (moe_) nff_ = 512;
    emb_ = &f_.get("token_embd.weight"); vocab = uint32_t(emb_->ne[1]);
    nsub_ = (emb_->type == G_Q4_K || emb_->type == G_Q2_K || (emb_->type == G_Q2_0 && f_.kv.count("prism.hadamard.version") && !std::getenv("RX_NO_MTP"))) && mtp_ ? std::min(draft_vocab / 64 * 64, vocab / 64 * 64) : 0; if (!nsub_) mtp_ = false;
    // refuse early instead of letting the driver page: weights, state and scratch must leave the reserve of 1.5 GB
    uint64_t want = uint64_t(nsub_) * row_bytes(emb_->type, n_); for (auto& t : f_.tensors) if (&t != emb_ && t.name.find("_exps.") == std::string::npos) want += t.bytes; if (fm_) for (auto& t : fm_->tensors) if (t.name.rfind("blk.", 0) == 0) want += t.bytes;
    want += uint64_t(kvh_) * ctx * (kvq_ ? 272 : 1024) * (nl_ / every + 1) + uint64_t(nl_) * nv_ * 65536 + (600u << 20);
    if (want + (1500ull << 20) > d_.vram_budget()) throw std::runtime_error("model and context do not fit into VRAM with the safety reserve");
    // A dense model reads nearly every tensor. On cold disks, avoid six
    // packing workers competing for random faults in each mapped matrix.
    if (!moe_ && !d_.dry && !f_.tensors.empty()) {
        const auto& first = f_.tensors.front();
        uint64_t bytes = 0;
        for (const auto& t : f_.tensors) bytes = std::max(bytes, t.off + t.bytes);
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof mem;
        if (GlobalMemoryStatusEx(&mem) && bytes < mem.ullAvailPhys / 2) {
            WIN32_MEMORY_RANGE_ENTRY range{const_cast<uint8_t*>(first.data - first.off), size_t(bytes)};
            PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
        }
    }
    uint32_t groups = 0;
    if (f_.kv.count("prism.hadamard.version")) {
        const auto fail = [] { throw std::runtime_error("unsupported Prism Hadamard metadata"); };
        const std::string key = "prism.hadamard.";
        if (moe_ || f_.num(key+"version", 0) != 1 || f_.num(key+"block_size", 0) != 1024 ||
            f_.str(key+"transform") != "normalized-sylvester-walsh-hadamard" ||
            f_.str(key+"axis") != "input-last-dimension" || f_.str(key+"sign_mode") != "explicit" ||
            f_.kv.at(key+"inverse_weight_names").strs != std::vector<std::string>{"token_embd.weight"}) fail();
        const auto& values = f_.kv.at(key+"sign_values").nums;
        uint64_t count = 0;
        for (double width : f_.kv.at(key+"sign_widths").nums) {
            if (!(width > 0 && width <= 65536) || uint32_t(width) % 1024 || width != uint32_t(width)) fail();
            sign_offsets_[uint32_t(width)] = uint32_t(count);
            count += uint32_t(width);
        }
        if (count != values.size() || !sign_offsets_.count(n_) || !sign_offsets_.count(nff_) ||
            !sign_offsets_.count(nv_*128) || !sign_offsets_.count(heads_*256)) fail();
        const auto& names = f_.kv.at(key+"weight_names").strs;
        size_t matched = 0;
        for (const auto& t : f_.tensors) if (t.type == G_Q2_0 && &t != emb_) {
            if (std::find(names.begin(), names.end(), t.name) == names.end()) fail();
            ++matched;
        }
        if (matched != names.size() || matched != 1 + nl_ * 6 + nl_ / every || emb_->type != G_Q2_0) fail();
        std::vector<float> signs;
        signs.reserve(values.size());
        for (double v : values) signs.push_back(float(v));
        for (float v : signs) if (v != 1 && v != -1) fail();
        esign_.assign(signs.begin() + ptrdiff_t(sign_offsets_.at(n_)), signs.begin() + ptrdiff_t(sign_offsets_.at(n_) + n_));
        signs_ = d_.alloc(signs.size()*4, Mem::Device);
        d_.upload(signs_, signs.data(), signs.size()*4);
        if (f_.num(key+"gdn_v_grouped", 0)) groups = nk_;
    }
    L_.resize(nl_);
    for (uint32_t i = 0; i < nl_; i++) {
        Layer& l = L_[i]; const std::string p = "blk." + std::to_string(i) + "."; load_ffn(l, p);
        if ((i + 1) % every == 0) { load_attn(l, p); continue; }
        l.qkv = mat(p + "attn_qkv.weight"); l.z = mat(p + "attn_gate.weight"); l.al = mat(p + "ssm_alpha.weight"); l.be = mat(p + "ssm_beta.weight"); l.out = mat(p + "ssm_out.weight");
        l.conv = vec(p + "ssm_conv1d.weight"); l.dt = vec(p + "ssm_dt.bias"); l.sa = vec(p + "ssm_a"); l.ng = vec(p + "ssm_norm.weight");
        l.st_c = d_.alloc(uint64_t(l.qkv.rows) * 12, Mem::Device); l.st_s = d_.alloc(uint64_t(nv_) * 65536, Mem::Device); stats.state_bytes += l.st_c.size + l.st_s.size;
        for (int j = 0; j < 2; j++) { l.xq[j] = d_.alloc(TMAX * l.qkv.rows * 4, Mem::Device); l.co[j] = d_.alloc(TMAX * l.qkv.rows * 4, Mem::Device); l.a2[j] = d_.alloc(TMAX * nv_ * 4, Mem::Device); l.b2[j] = d_.alloc(TMAX * nv_ * 4, Mem::Device); }
    }
    norm_ = vec("output_norm.weight"); head_ = mat(f_.find("output.weight") ? "output.weight" : "token_embd.weight");   // small models share one matrix
    if (mtp_) {
        const std::string p = "blk." + std::to_string(nl_) + "."; if (fm_) src_ = fm_.get();
        load_ffn(M_, p); load_attn(M_, p); eh_ = mat(p + "nextn.eh_proj.weight"); men_ = vec(p + "nextn.enorm.weight"); mhn_ = vec(p + "nextn.hnorm.weight");
        msn_ = vec(src_->find(p + "nextn.shared_head_norm.weight") ? p + "nextn.shared_head_norm.weight" : "output_norm.weight"); src_ = &f_;
        etab_ = d_.alloc(uint64_t(nsub_) * row_bytes(emb_->type, n_), Mem::Device); d_.upload(etab_, emb_->data, etab_.size); stats.weight_bytes += etab_.size;
    } else etab_ = d_.alloc(256, Mem::Device);
    const uint64_t wide = std::max({nff_, 2 * n_, 2 * heads_ * 256, L_[0].qkv.rows}), mid = std::max({n_, heads_ * 256, nv_ * 128});
    xb_ = d_.alloc(PMAX * wide * 2, Mem::Device); xs_ = d_.alloc(TMAX * wide / 4, Mem::Device); pq_ = d_.alloc(PMAX * wide * 4, Mem::Device); pc_ = d_.alloc(PMAX * wide * 4, Mem::Device);
    for (Buffer* b : {&y_, &y2_}) *b = d_.alloc(PMAX * wide * 4, Mem::Device);
    for (Buffer* b : {&y3_, &y4_, &qn_}) *b = d_.alloc(PMAX * mid * 4, Mem::Device);
    for (Buffer* b : {&h_, &h2_, &hb_, &hm_}) *b = d_.alloc((PMAX + 1) * n_ * 4, Mem::Device);
    ctl_ = d_.alloc(256, Mem::DeviceMapped); std::memset(ctl_.map, 0, 256); write_rope(ctl_.map, base_, rot_); ids_ = d_.alloc((PRE + PMAX) * 4, Mem::HostRead); ecpu_ = d_.alloc(uint64_t(PRE + PMAX) * n_ * 4, Mem::DeviceMapped); am_ = d_.alloc(TMAX * 64 * 8, Mem::Device);
    lg_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::Device); logits_ = d_.alloc(uint64_t(TMAX) * vocab * 4, Mem::HostRead);
    const char* nq = n_ > 4096 ? "norm_q8" : "norm_q"; const std::string sn = std::to_string(heads_ / kvh_), at = "attn_" + std::string(sn == "8" ? "x" : "q") + sn, ap = "attn_p" + sn, kq = kvq_ ? "q" : "";
    kn0_ = d_.kernel(nq, {6, 16, {0, 0}, 64}); kna_ = d_.kernel(nq, {6, 16, {1, 0}, 64}); knk_ = d_.kernel(nq, {6, 16, {1, 1}, 64}); kswi_ = d_.kernel("swiglu_q", {4, 4, {}, 64});
    kconv_ = d_.kernel("gdn_conv", {6, 24, {}, 64}); kgdn_ = d_.kernel("gdn_step", {11, 24, {}, 64}); kgo_ = d_.kernel("gdn_out_q", {5, 16, {0, groups}, 0});
    kaq_ = d_.kernel("attn_kv", {7, 24, {0, kvq_}, 64}); kak_ = d_.kernel("attn_kv", {7, 24, {1, kvq_}, 64}); katt_ = d_.kernel(at + kq, {8, 20, {}, 64});
    kam0_ = d_.kernel("argmax", {3, 8, {0}, 64}); kam1_ = d_.kernel("argmax", {3, 8, {1}, 64});
    kemb_ = d_.kernel(emb_->type == G_Q2_K ? "embed_q2" : emb_->type == G_Q2_0 ? "embed_q20" : "embed", {4, 12, {}, 64});
    const auto F = [](uint32_t a, uint32_t b) { return std::vector<uint32_t>{a, b, 0, 0, 0, 0, 0, 0, 0, 1}; };   // constant 9: half-float output
    kap_ = d_.kernel(ap + kq, {9, 20, {}, 64}); kam_ = d_.kernel(kvq_ ? "attn_mergeq" : "attn_merge", {4, 12, {}, 64}); pb_ = d_.alloc(uint64_t(TMAX) * heads_ * 128 * 65 * 16, Mem::Device);
    { const uint64_t R = uint64_t(PMAX) * heads_; aq_ = d_.alloc(R * 512, Mem::Device); as_ = d_.alloc(R * 4096, Mem::Device); ap_ = d_.alloc(R * 2048, Mem::Device); ao_ = d_.alloc(R * 1024, Mem::Device); ast_ = d_.alloc(R * 16, Mem::Device);
      kmm_[0] = d_.kernel("am_prep", {2, 32, {}, 0}); kmm_[1] = d_.kernel("am_score", {3, 32, {}, 32}); kmm_[2] = d_.kernel("am_soft", {4, 32, {}, 64}); kmm_[3] = d_.kernel("am_value", {4, 32, {}, 32}); kmm_[4] = d_.kernel(kvq_ ? "am_outq" : "am_out", {5, 32, F(0, 0), 64}); kmm_[5] = d_.kernel("am_expand", {4, 32, {}, 64}); for (Buffer* b : {&akx_, &avx_}) *b = d_.alloc(kvq_ ? uint64_t(kvh_) * 1024 * 512 : 256, Mem::Device);
      for (auto& l : L_) if (l.attn) { d_.begin(); d_.fill(l.kc, 0); d_.fill(l.vc, 0); d_.submit(); } }
    kqx_ = d_.kernel("quant_x", {3, 4, {0}, 64}); kcp_ = d_.kernel("gdn_conv_p", {4, 24, {}, 64}); fn0_ = d_.kernel(nq, {6, 16, F(0, 0), 64}); fna_ = d_.kernel(nq, {6, 16, F(1, 0), 64}); fnk_ = d_.kernel(nq, {6, 16, F(1, 1), 64});
    fswi_ = d_.kernel("swiglu_q", {4, 4, F(0, 0), 64}); fgo_ = d_.kernel("gdn_out_q", {5, 16, F(0, groups), 0}); fatt_ = d_.kernel(at + kq, {8, 20, F(0, 0), 64});
    if (!moe_ && std::any_of(L_.begin(), L_.end(), [](const Layer& l) {
            return !l.attn && (l.al.type == G_F32 || l.be.type == G_F32);
        })) f0_ = d_.alloc(uint64_t(PMAX) * n_ * 4, Mem::Device);
    if (moe_) {
        const uint64_t T = PMAX, I = T * 8; const struct { Buffer* b; uint64_t n; } B[] = {{&f0_, T * n_ * 4}, {&rl_, T * 257 * 4}, {&id_, I * 4}, {&wt_, T * 36}, {&ye_, I * 4096}, {&xe_, I * 1024}, {&xes_, TMAX * 8 * 128}, {&yd_, I * n_ * 4}, {&slist_, I * 4}, {&unit_, (I / 16 + 257) * 16}, {&args_, 256}}; for (auto& b : B) *b.b = d_.alloc(b.n, Mem::Device);
        Experts::Spec E; E.per = 256; E.used = 8; for (auto& l : L_) E.size.push_back((l.gu_bytes + tile_format(l.dn_type)->bytes * 64 * 2 * (n_ / 64) + 255) / 256 * 256); if (more && !more->usage.empty()) { std::ifstream q(more->usage); double x; while (q >> x) E.use.push_back(x); }
        E.room = d_.expert_room(11.8, more ? more->vram_gb : 0);
        E.pack = [&](uint32_t il, uint32_t e, uint32_t* dst) {                       // gate rows, up rows, down
            const Layer& l = L_[il]; const std::string p = "blk." + std::to_string(il) + ".ffn_"; const Tensor* t[3] = {&f_.get(p + "gate_exps.weight"), &f_.get(p + "up_exps.weight"), &f_.get(p + "down_exps.weight")};
            for (int k = 0; k < 3; k++) { const uint64_t K = k < 2 ? n_ : 512, R = k < 2 ? 512 : n_, tb = tile_format(t[k]->type)->bytes * 64 * (K / 256) / 4; for (uint64_t i = 0; i < R / 64; i++) tile_pack(t[k]->type, t[k]->data + uint64_t(e) * R * row_bytes(t[k]->type, K), i * 64, 64, K, dst + (k < 2 ? l.gu_bytes / 8 * uint64_t(k) : l.gu_bytes / 4) + i * tb); }
        };
        SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); ex_.load(E); stats.weight_bytes += ex_.vram_bytes; stats.host_bytes = ex_.host_bytes; SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
    }
    reset(); stats.load_s = now() - t0;
}
const Kernel& Model::named(const std::string& n, const KernelOpts& o) { std::string key = n; for (auto x : o.spec) key += "," + std::to_string(x); auto i = named_.find(key); if (i == named_.end()) i = named_.emplace(key, d_.kernel(n, o)).first; return i->second; }
// Mixture of experts: router, 8 experts per token by address table (small passes) or sorted by expert on the matrix cores (prefill), shared expert. As in Qwen 4.
void Model::moe(Layer& l, uint32_t il, uint32_t T) {
    const bool P = T > TMAX; const uint32_t n = T * 8, down = uint32_t(l.gu_bytes); const auto F = [&](uint32_t c) { return P ? std::vector<uint32_t>{c, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{c}; };
    struct { uint32_t K, s; } pr{n_, 257}; d_.dispatch(named("mv_f32", {3, 8, {}, 64}), {{&l.router}, {&f0_}, {&rl_}}, &pr, 257, T); mul(l.sg, y_, T); mul(l.su, y2_, T); step("moe route");
    // the normalised input stays in xb_ for the experts, so the shared expert's product goes to pq_ (matrix input) and pc_ (scales)
    d_.dispatch(named("moe_top", {4, 4, {}, 64}), {{&rl_}, {&id_}, {&wt_}, {&ex_.use}}, &il, T); const uint32_t b = T * 16; d_.dispatch(named("swiglu_q", {4, 4, F(0), 64}), {{&y_}, {&y2_}, {&pq_}, {&pc_}}, &b, (b + 63) / 64); step("moe route");
    const auto ex = [&](uint32_t type, uint32_t rows, uint32_t K, uint32_t off, uint32_t per, const Buffer& xb, const Buffer& xs, const Buffer& y, uint64_t arg) {
        const std::string tag = tile_format(type)->tag; std::vector<Bind> v; const Buffer* g = book(type); const uint32_t nb = g ? 6u : 5u;
        if (P) { struct { uint32_t rows, sb, first, off, per; } p{rows, K / 256, il * 256, off, per}; const uint32_t s = split_big(K / 256); v = {{&ex_.table2}, {&xb}, {&slist_}, {&unit_}, {&y}}; if (g) v.push_back({g}); d_.dispatch_indirect(named("mm_moe_" + tag, {nb, 20, {s, 32 * s}, 32}), v, &p, args_, arg); return; }
        struct { uint32_t rows, sb, xst, yst, first, off, per; } p{rows, K / 256, K / 32, rows, il * 256, off, per}; const uint32_t s = split_of(type, K / 256, 1); v = {{&ex_.table}, {&xb}, {&xs}, {&y}, {&id_}}; if (g) v.push_back({g});
        d_.dispatch(named("me_" + tag, {nb, 28, type == G_Q6_K ? std::vector<uint32_t>{s, 64 * s} : std::vector<uint32_t>{s, 0u, 64 * s}, 64}), v, &p, rows / 64, n); bytes_ += n * uint64_t(tile_format(type)->bytes) * rows * (K / 256);
    };
    if (P) { d_.dispatch(named("moe_sort", {4, 4, {}, 0}), {{&id_}, {&slist_}, {&unit_}, {&args_}}, &n, 1); if (async_) d_.compute_part(il, false); else for (auto& c : ex_.cold(il)) d_.copy(*c.src, *c.dst, c.n, c.so, c.dof); step("experts copy"); }
    ex(l.gu_type, 1024, n_, 0, 8, xb_, xs_, ye_, 0); mul(l.sd, y3_, T, 0, &pq_, &pc_); step("experts gate+up");
    d_.dispatch(named("moe_act", {3, 0, F(0), 0}), {{&ye_}, {&xe_}, {&xes_}}, nullptr, n); step("moe route");
    ex(l.dn_type, n_, 512, down, 1, xe_, xes_, yd_, 12); step("experts down");
    if (P && async_) { d_.compute_part(il + 1, false); if (il + 1 < nl_) d_.copy_part(ex_.cold(il + 1), 2 * (il + 1)); }
    d_.dispatch(named("moe_sum", {4, 0, {}, 0}), {{&yd_}, {&wt_}, {&y3_}, {&y_}}, nullptr, T); step("moe route");
}
Model::~Model() {
    clear_draft_recordings();
    d_.free(signs_);
    for (auto& range : lookup_) for (auto& bank : range) for (auto& rec : bank) d_.free(rec);
    for (auto& range : decode_) for (auto& bank : range) for (auto& recording : bank) d_.free(recording);
    for (auto& k : named_) d_.free(k.second); for (Buffer* b : {&f0_, &rl_, &id_, &wt_, &ye_, &xe_, &xes_, &yd_, &slist_, &unit_, &args_}) d_.free(*b); for (auto& l : L_) { d_.free(l.sg.b); d_.free(l.su.b); d_.free(l.sd.b); d_.free(l.router); }
    for (auto& n : snap_) d_.free(n.b);
    L_.push_back(M_);
    for (auto& l : L_) { for (Mat* m : {&l.qkv, &l.z, &l.al, &l.be, &l.out, &l.q, &l.k, &l.v, &l.up, &l.gate, &l.down}) d_.free(m->b); for (Buffer* b : {&l.n1, &l.n2, &l.nq, &l.nk, &l.ng, &l.conv, &l.dt, &l.sa, &l.st_c, &l.st_s, &l.kc, &l.vc}) d_.free(*b); for (int j = 0; j < 2; j++) for (Buffer* b : {&l.xq[j], &l.co[j], &l.a2[j], &l.b2[j]}) d_.free(*b); }
    for (auto& b : book_) d_.free(b.second); d_.free(head_.b); d_.free(eh_.b); for (Buffer* b : {&norm_, &mhn_, &men_, &msn_, &h_, &h2_, &hb_, &hm_, &xb_, &xs_, &y_, &y2_, &y3_, &y4_, &qn_, &ctl_, &logits_, &lg_, &ids_, &am_, &etab_, &ecpu_, &pq_, &pc_, &pb_, &aq_, &as_, &ap_, &ao_, &ast_, &akx_, &avx_}) d_.free(*b);
    for (auto& k : mv_) d_.free(k.second); for (Kernel* k : {&kn0_, &kna_, &knk_, &kswi_, &kconv_, &kgdn_, &kgo_, &kaq_, &kak_, &katt_, &kam0_, &kam1_, &kemb_, &kqx_, &kcp_, &fn0_, &fna_, &fnk_, &fswi_, &fgo_, &fatt_, &kap_, &kam_, &kmm_[0], &kmm_[1], &kmm_[2], &kmm_[3], &kmm_[4], &kmm_[5]}) d_.free(*k);
}
void Model::warmup(uint32_t nd) {
    std::vector<int32_t> x(200, 0), o; for (uint32_t k : {1u, 2u, 3u, 4u, 6u, 8u}) eval(x.data(), k, k == 1);
    if (mtp_ && nd) speculate(0, nd, o); reset(); prefill(x.data(), 200); reset(); if (moe_) ex_.reset();
}
void Model::save(uint32_t s) {
    if (keep_) throw std::runtime_error("save: uncommitted tokens"); Snap& n = snap_[s]; uint64_t size = uint64_t(n_) * 4; for (auto& l : L_) if (!l.attn) size += l.st_c.size + l.st_s.size;
    if (!n.b.h) n.b = d_.alloc(size, Mem::Device);
    d_.begin(); uint64_t o = 0; for (auto& l : L_) if (!l.attn) { d_.copy(l.st_c, n.b, l.st_c.size, 0, o); o += l.st_c.size; d_.copy(l.st_s, n.b, l.st_s.size, 0, o); o += l.st_s.size; }
    d_.copy(hb_, n.b, uint64_t(n_) * 4, uint64_t(last_) * n_ * 4, o); d_.submit(); n.pos = pos; n.img = img_;
}
void Model::restore(uint32_t s) {
    Snap& n = snap_[s]; if (!n.b.h) throw std::runtime_error("restore: empty slot");
    d_.begin(); uint64_t o = 0; for (auto& l : L_) if (!l.attn) { d_.copy(n.b, l.st_c, l.st_c.size, o, 0); o += l.st_c.size; d_.copy(n.b, l.st_s, l.st_s.size, o, 0); o += l.st_s.size; }
    d_.copy(n.b, hb_, uint64_t(n_) * 4, o, 0); d_.submit(); pos = n.pos; img_ = n.img; keep_ = last_ = fresh_ = 0;
}
void Model::reset() { pos = keep_ = last_ = fresh_ = 0; img_.clear(); d_.begin(); for (auto& l : L_) if (!l.attn) { d_.fill(l.st_c, 0); d_.fill(l.st_s, 0); } d_.fill(hb_, 0); d_.submit(); }
const Buffer* Model::book(uint32_t type) {
    uint32_t n = 0; const uint16_t* g = code_book(type, n); if (tile_format(type)->tag[0] != 'c') return nullptr;
    auto i = book_.find(type); if (i == book_.end()) { i = book_.emplace(type, d_.alloc(g ? n * 2 : 256, Mem::Device)).first; if (g) d_.upload(i->second, g, n * 2); } return &i->second;
}
const Kernel& Model::mvk(uint32_t type, uint32_t T, uint32_t split) {
    const uint64_t key = uint64_t(type) << 16 | T << 8 | split; auto i = mv_.find(key); if (i != mv_.end()) return i->second;
    KernelOpts o{tile_format(type)->tag[0] == 'c' ? 5u : 4u, 16, type == G_Q6_K || type == G_Q8_0 ? std::vector<uint32_t>{split, 64 * split} : std::vector<uint32_t>{split, tile_format(type)->tag[0] == 'c' && low_bits() ? 1u : 0u, 64 * split}, 64};
    return mv_.emplace(key, d_.kernel(std::string("mv_") + tile_format(type)->tag + "_c" + std::to_string(T), o)).first->second;
}
const Kernel& Model::mmk(uint32_t type) { const uint64_t key = uint64_t(type) << 16 | 0xffff; auto i = mv_.find(key); if (i == mv_.end()) i = mv_.emplace(key, d_.kernel(std::string("mm_wg_") + tile_format(type)->tag + "_n1", {tile_format(type)->tag[0] == 'c' ? 4u : 3u, 12, {}, 32})).first; return i->second; }
void Model::mul(const Mat& m, const Buffer& y, uint32_t T, uint32_t rows, const Buffer* xb, const Buffer* xs) {
    if (!rows) rows = m.rows; if (!xb) { xb = &xb_; xs = &xs_; }
    if (m.type == G_F32) { struct { uint32_t K, s; } p{m.cols, T > TMAX ? (m.rows + 63) / 64 * 64 : m.rows}; d_.dispatch(named("mv_f32", {3, 8, {}, 64}), {{&m.b}, {&f0_}, {&y}}, &p, m.rows, T); return; }
    if (T > TMAX) {   // matrix cores: whole tiles, groups of 128 columns
        struct { uint32_t rows, sb, cols; } pm{(rows + 63) / 64 * 64, m.cols / 256, T}; bytes_ += m.b.size;
        std::vector<Bind> b{{&m.b}, {xb}, {&y}}; if (const Buffer* g = book(m.type)) b.push_back({g});
        d_.dispatch(mmk(m.type), b, &pm, (rows + 63) / 64, (T + 127) / 128); return;
    }
    if (T > 4 && (m.type == G_IQ4_NL || m.type == G_NVFP4)) throw std::runtime_error("IQ4_NL and NVFP4: more than 4 columns are not supported in this model class");
    struct { uint32_t rows, sb, xs, ys; } pc{rows, m.cols / 256, m.cols / 32, rows};
    const uint32_t split = split_of(m.type, m.cols / 256, rows); bytes_ += m.b.size * rows / m.rows;
    std::vector<Bind> b{{&m.b}, {xb}, {xs}, {&y}}; if (const Buffer* g = book(m.type)) b.push_back({g});
    d_.dispatch(mvk(m.type, T, split), b, &pc, (rows + 63) / 64);
}
void Model::step(const char* n) { d_.barrier(); if (profile) { marks_.push_back({n, bytes_, d_.stamp()}); bytes_ = 0; } }
void Model::norm(const Kernel& k, const Buffer& h, uint64_t hoff, const Buffer& w, uint32_t T, uint32_t stride, uint32_t off, uint64_t foff, const Buffer* f) {
    struct { uint32_t n; float eps; uint32_t stride, off; } p{n_, eps_, stride ? stride : n_ / 32, off};
    d_.dispatch(k, {{&h, hoff}, {&y_}, {&w}, {&xb_}, {&xs_}, {f ? f : &h == &h2_ ? &hm_ : &hb_, foff}}, &p, T);
}
void Model::prism(uint32_t cols, uint32_t tokens, const Buffer* embedding) {
    const uint32_t offset = sign_offsets_.at(cols);
    const auto& k = named("prism", {4, 4, {uint32_t(embedding != nullptr),0,0,0,0,0,0,0,0,uint32_t(tokens > TMAX)}, 64});
    d_.dispatch(k, {{&xb_}, {&xs_}, {&signs_}, {embedding ? embedding : &h_}}, &offset, cols / 1024, tokens);
    d_.barrier();
}
void Model::embed(uint32_t src, uint32_t T, const Buffer& h) { struct { uint32_t n, nsub, src; } p{n_, nsub_, src}; d_.dispatch(kemb_, {{&etab_}, {&ids_}, {&ecpu_}, {&h}}, &p, (n_ / 32 + 63) / 64, T);
    if (signs_.h) { d_.barrier(); prism(n_, T, &h); }
}
void Model::best(const Buffer& l, uint32_t n, uint32_t rows, uint32_t dst) {
    struct { uint32_t n, dst; } p{n, dst}; d_.dispatch(kam0_, {{&l}, {&am_}, {&ids_}}, &p, (n + 4095) / 4096, rows); d_.barrier(); d_.dispatch(kam1_, {{&l}, {&am_}, {&ids_}}, &p, 1, rows);
}
void Model::layer(Layer& l, const Buffer& h, bool first, uint32_t T, int32_t off, bool commit) {
    const bool P = T > TMAX;                                                      // prefill: half-float activations, matrix cores
    const bool rotate = signs_.h && &l != &M_;
    const char* nq = n_ > 4096 ? "norm_q8" : "norm_q";
    if (moe_ || (!l.attn && (l.al.type == G_F32 || l.be.type == G_F32))) norm(first ? (P ? named(nq, {6, 16, {0, 1, 0, 0, 0, 0, 0, 0, 0, 1}, 64}) : named(nq, {6, 16, {0, 1}, 64})) : P ? fnk_ : knk_, h, 0, l.n1, T, 0, 0, 0, &f0_); else   // the routers and small F32 matrices read plain values
    norm(first ? (P ? fn0_ : kn0_) : (P ? fna_ : kna_), h, 0, l.n1, T); step("norm");
    if (rotate) prism(n_, T);
    if (l.attn) {
        struct { uint32_t heads, rot, ctx; float eps, base; int32_t off; } pq{heads_, rot_, ctx, eps_, base_, off}, pk{kvh_, rot_, ctx, eps_, base_, off}; struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } pa{heads_, heads_ / kvh_, ctx, off, 0};
        mul(l.q, y_, T); mul(l.k, y2_, T); mul(l.v, y3_, T); step("in proj");
        d_.dispatch(kaq_, {{&y_}, {&l.nq}, {&y3_}, {&qn_}, {&l.kc}, {&l.vc}, {&ctl_}}, &pq, heads_, T); d_.dispatch(kak_, {{&y2_}, {&l.nk}, {&y3_}, {&qn_}, {&l.kc}, {&l.vc}, {&ctl_}}, &pk, kvh_, T); step("attn rope");
        const uint32_t len = pos + uint32_t(off + int32_t(T)), slices = P || len < 1024 ? 1 : len < 4096 ? 4 : 16;
        static const bool old = std::getenv("RX_ATTN_OLD") != nullptr;
        if (P && !old) {    // matrix products over slices of 1024 positions, see attn_mm.comp
            const uint32_t sh = heads_ / kvh_, Tp = sh_pad(heads_ / kvh_, T), R = Tp * sh; struct { uint32_t heads, share, ctx, T, R, s0; int32_t off; uint32_t first; } pm{heads_, sh, ctx, T, R, 0, off, 0}; d_.dispatch(kmm_[0], {{&qn_}, {&aq_}}, &pm, heads_, Tp); step("attn softmax");
            for (uint32_t s = 0; s < len; s += 1024) {
                const uint32_t n = (std::min(1024u, len - s) + 63) / 64; pm.s0 = s; auto px = pm; if (kvq_) { d_.dispatch(kmm_[5], {{&l.kc}, {&l.vc}, {&akx_}, {&avx_}}, &pm, (n + 3) / 4 * 256, kvh_); step("attn 0 expand"); }
                const Buffer &kb = kvq_ ? akx_ : l.kc, &vb = kvq_ ? avx_ : l.vc; const uint64_t so = kvq_ ? 0 : uint64_t(s) * 512; px.s0 = 0; if (kvq_) px.ctx = 1024;
                d_.dispatch(kmm_[1], {{&aq_}, {&kb, so}, {&as_}}, &px, (n + 3) / 4, R / 128, kvh_); step("attn 1 score");
                d_.dispatch(kmm_[2], {{&as_}, {&ap_}, {&ast_}, {&ctl_}}, &pm, R, kvh_); step("attn 2 softmax"); px.first = s == 0; d_.dispatch(kmm_[3], {{&ap_}, {&vb, so}, {&ast_}, {&ao_}}, &px, 1, R / 64, kvh_); step("attn 3 value");
            }
            d_.dispatch(kmm_[4], {{&ao_}, {&ast_}, {&y_}, {&xb_}, {&xs_}}, &pm, heads_, T); step("attn softmax");
        } else if (slices > 1) {   // few tokens, long cache: many workgroups per head, then a merge
            pa.budget = slices; d_.dispatch(kap_, {{&qn_}, {&l.kc}, {&l.vc}, {&y_}, {&xb_}, {&xs_}, {&ctl_}, {&ids_}, {&pb_}}, &pa, kvh_, T, slices); step("attn softmax");
            struct { uint32_t heads, share, parts; } pm{heads_, heads_ / kvh_, slices * 8}; d_.dispatch(kam_, {{&pb_}, {&y_}, {&xb_}, {&xs_}}, &pm, heads_, T); step("attn softmax");
        } else { d_.dispatch(P ? fatt_ : katt_, {{&qn_}, {&l.kc}, {&l.vc}, {&y_}, {&xb_}, {&xs_}, {&ctl_}, {&ids_}}, &pa, kvh_, T); step("attn softmax"); }
    } else {
        const uint32_t c = cur_, o = 1 - cur_, ch = l.qkv.rows; struct { uint32_t ch, nk, T; float eps; uint32_t commit, xs; } pc{ch, nk_, T, eps_, commit, ch}; struct { uint32_t ch, nk, nv, T, commit, as; } pg{ch, nk_, nv_, T, commit, P ? 64 : nv_}; struct { uint32_t nv; float eps; uint32_t zs, zo; } po{nv_, eps_, l.z.rows, 0};
        const Buffer &xq = P ? pq_ : l.xq[c], &co = P ? pc_ : l.co[c], &al = P ? y3_ : l.a2[c], &be = P ? y4_ : l.b2[c];
        mul(l.qkv, xq, T); mul(l.z, y2_, T); mul(l.al, al, T); mul(l.be, be, T); step("in proj");
        if (P) { d_.dispatch(kcp_, {{&xq}, {&l.st_c}, {&l.conv}, {&co}}, &pc, ch / 128, T); d_.barrier(); d_.copy(xq, l.st_c, uint64_t(ch) * 12, uint64_t(T - 3) * ch * 4, 0); }
        else d_.dispatch(kconv_, {{&xq}, {&l.st_c}, {&l.conv}, {&co}, {&l.xq[o]}, {&ctl_}}, &pc, ch / 128); step("gdn conv");
        d_.dispatch(kgdn_, {{&co}, {&l.st_s}, {&al}, {&be}, {&l.dt}, {&l.sa}, {&y_}, {&l.co[o]}, {&l.a2[o]}, {&l.b2[o]}, {&ctl_}}, &pg, 32, nv_); step("gdn state");
        d_.dispatch(P ? fgo_ : kgo_, {{&y_}, {&y2_}, {&l.ng}, {&xb_}, {&xs_}}, &po, nv_, T); step("gdn out norm");
    }
    if (rotate) prism(l.out.cols, T);
    mul(l.out, y_, T); step("out proj");
    if (moe_) { norm(P ? fnk_ : knk_, h, 0, l.n2, T, 0, 0, 0, &f0_); step("norm"); moe(l, uint32_t(&l - L_.data()), T); return; }
    norm(P ? fna_ : kna_, h, 0, l.n2, T); step("norm");
    if (rotate) prism(n_, T);
    mul(l.gate, y_, T); mul(l.up, y2_, T); step("ffn gate+up");
    const uint32_t b = T * nff_ / 32; d_.dispatch(P ? fswi_ : kswi_, {{&y_}, {&y2_}, {&xb_}, {&xs_}}, &b, (b + 63) / 64); step("swiglu");
    if (rotate) prism(nff_, T);
    mul(l.down, y_, T); step("ffn down");
}
void Model::target(uint32_t src, uint32_t T, bool commit, bool want, bool scores) {
    embed(src, T, h_); step("embed");
    for (uint32_t i = 0; i < nl_; i++) layer(L_[i], h_, i == 0, T, 0, commit);
    norm(knk_, h_, 0, norm_, T, 0, 0, uint64_t(n_) * 4); step("norm");          // hidden states to rows 1..T of hb_
    if (!scores) return;
    if (signs_.h) prism(n_, T);
    mul(head_, lg_, T); step("lm head");
    best(lg_, vocab, T, TARGET); if (want) d_.copy(lg_, logits_, uint64_t(T) * vocab * 4); step("argmax");
}
// Draft head: token at position q together with the hidden state of position q-1 predicts token q+1.
void Model::mtp(uint32_t src, uint32_t T, const Buffer& hs, uint32_t hrow, int32_t off, uint32_t dst) {
    embed(src, T, h2_); d_.barrier(); const Kernel& k0 = T > TMAX ? fn0_ : kn0_;
    norm(k0, h2_, 0, men_, T, n_ / 16, 0); norm(k0, hs, uint64_t(hrow) * n_ * 4, mhn_, T, n_ / 16, n_ / 32); d_.barrier();
    mul(eh_, h2_, T); d_.barrier();
    layer(M_, h2_, true, T, off, true);
    if (dst == ~0u) return;
    norm(knk_, h2_, 0, msn_, T); d_.barrier();                                   // normalised states to hm_ rows 0..T-1
    if (signs_.h) prism(n_, T);
    struct { uint32_t rows, sb, xs, ys; } pc{nsub_, n_ / 256, n_ / 32, nsub_};   // only the last row needs logits, only over the draft vocabulary
    std::vector<Bind> b{{&head_.b}, {&xb_, uint64_t(T - 1) * n_ * 2}, {&xs_, uint64_t(T - 1) * n_ / 4}, {&lg_}}; if (const Buffer* g = book(head_.type)) b.push_back({g});
    d_.dispatch(mvk(head_.type, 1, 4), b, &pc, nsub_ / 64); d_.barrier();
    best(lg_, nsub_, 1, dst); step("draft");
}
void Model::put_token(uint32_t slot, int32_t t) {
    if (t < 0 || uint32_t(t) >= vocab) throw std::runtime_error("token out of range");
    static_cast<uint32_t*>(ids_.map)[slot] = uint32_t(t);
    if (uint32_t(t) >= nsub_) { std::vector<float> e(n_); dequant_row(emb_->type, emb_->data + uint64_t(t) * row_bytes(emb_->type, n_), e.data(), n_); std::memcpy(static_cast<float*>(ecpu_.map) + uint64_t(slot) * n_, e.data(), n_ * 4); }
}
// M-RoPE: a picture of gw x gh tokens takes gw * gh cells but advances the text position by max(gw, gh) only.
void Model::add_image(const ImageSpan& s) {
    const uint32_t n = s.gw * s.gh;
    if (!supports_images() || !n || !s.data || s.data->size() != size_t(n) * n_) throw std::runtime_error("the image projector does not belong to this model");
    if (s.at < pos || (!img_.empty() && s.at < img_.back().at + img_.back().n) || s.at + n > ctx) throw std::runtime_error("image out of place or context full");
    const uint32_t d0 = img_.empty() ? 0 : img_.back().delta1;
    img_.push_back({s.at, n, s.gw, s.at + d0, d0, d0 + std::max(s.gw, s.gh) - n, s.data});
}
// The shader knows the latest picture that starts before the end of the pass and the shifts in front of and behind it.
void Model::rope_words(uint32_t end) {
    const Img* g = nullptr; for (const auto& i : img_) if (i.at < end) g = &i;
    const uint32_t w[8] = {g ? g->at : 0, g ? g->n : 0, g ? g->gw : 1, g ? g->p0 : 0, g ? g->delta0 : 0, g ? g->delta1 : 0, h_end_, w_end_};
    std::memcpy(static_cast<uint32_t*>(ctl_.map) + 3, w, sizeof w);
}
// Inside a picture the row of the vision encoder takes the place of the embedding. It goes the way of the rows expanded on the CPU:
// an id behind the table on the GPU makes embed.comp read ecpu_. embed() undoes the Prism transform of every row, so it is applied first.
void Model::put_input(uint32_t slot, uint32_t at, int32_t t) {
    for (const auto& im : img_) if (at >= im.at && at < im.at + im.n) {
        static_cast<uint32_t*>(ids_.map)[slot] = vocab;
        const float* x = im.data->data() + size_t(at - im.at) * n_;
        std::vector<float> e(x, x + n_);
        if (!esign_.empty()) {
            for (uint32_t i = 0; i < n_; i++) e[i] *= esign_[i];
            for (uint32_t b = 0; b < n_; b += 1024) walsh(e.data() + b);
            for (float& v : e) v *= 1.f / 32.f;
        }
        std::memcpy(static_cast<float*>(ecpu_.map) + uint64_t(slot) * n_, e.data(), n_ * 4);
        return;
    }
    put_token(slot, t);
}
void Model::run(uint32_t a) {
    if (moe_) d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); double w; if (async_) { d_.compute_part(nl_, true); w = d_.parts_wait(); async_ = false; } else w = d_.submit(); cpu_s = w;
    if (profile) { uint32_t l = a; for (auto& k : marks_) { auto& e = prof[k.name]; e.first += d_.between(l, k.stamp); e.second += k.bytes; l = k.stamp; } marks_.clear(); }
    gpu_s = d_.between(a, b); cur_ = 1 - cur_;
}
void Model::big(const int32_t* tok, uint32_t T, bool want) {
    for (uint32_t i = 0; i < T; i++) put_input(PRE + i, pos + i, tok[i]);
    static_cast<uint32_t*>(ctl_.map)[0] = pos; static_cast<uint32_t*>(ctl_.map)[1] = 0; rope_words(pos + T);
    async_ = moe_ && !profile && !std::getenv("RX_NO_ASYNC"); if (moe_) ex_.before(T, false); if (async_) { d_.parts_begin(); d_.copy_part(ex_.cold(0), 0); } else d_.begin();
    const uint32_t a = d_.stamp();
    if (mtp_) { d_.copy(hb_, h2_, n_ * 4, uint64_t(last_) * n_ * 4, 0); d_.barrier(); d_.copy(h2_, hb_, n_ * 4); d_.barrier(); }
    embed(PRE, T, h_); step("embed");
    for (uint32_t i = 0; i < nl_; i++) layer(L_[i], h_, i == 0, T, 0, true);
    norm(fnk_, h_, 0, norm_, T, 0, 0, uint64_t(n_) * 4); step("norm");
    if (want) {                                                                  // logits of the last token only
        const uint32_t nb = n_ / 32; d_.dispatch(kqx_, {{&hb_, uint64_t(T) * n_ * 4}, {&xb_}, {&xs_}}, &nb, (nb + 63) / 64); d_.barrier();
        if (signs_.h) prism(n_, 1);
        mul(head_, lg_, 1); d_.barrier(); best(lg_, vocab, 1, TARGET); d_.copy(lg_, logits_, uint64_t(vocab) * 4); step("lm head");
    }
    if (mtp_) { mtp(PRE, T, hb_, 0, 0, ~0u); step("draft cache"); }
    run(a); last_ = T; keep_ = fresh_ = 0; pos += T;
}
void Model::prefill(const int32_t* tok, uint32_t n) { prefill_impl(tok, n, true); }
void Model::prefill_impl(const int32_t* tok, uint32_t n, bool scores) {
    const double t0 = now(); double g = 0; if (!n || pos + n > ctx) throw std::runtime_error("prefill: empty prompt or context full");
    // Text and pictures take their positions differently: cut at every border.
    for (const auto& im : img_) for (const uint32_t border : {im.at, im.at + im.n}) if (border > pos && border - pos < n) {
        const uint32_t c = border - pos; prefill_impl(tok, c, false); g = gpu_s; prefill_impl(tok + c, n - c, scores); gpu_s += g; cpu_s = now() - t0 - gpu_s; return;
    }
    if (keep_ && n > TMAX) { eval(tok, 1); g += gpu_s; tok++; n--; }              // commits pending tokens
    while (n > 16) { const uint32_t c = std::min(n, PMAX); big(tok, c, scores && c == n); g += gpu_s; tok += c; n -= c; if (n > 16) rest(true); } rest(false);
    while (n) { const uint32_t c = batch(n); eval_impl(tok, c, scores && c == n, scores && c == n); g += gpu_s; tok += c; n -= c;
        if (scores && !n && c > 1) { static_cast<uint32_t*>(ids_.map)[TARGET] = argmax()[c - 1]; auto* l = static_cast<float*>(logits_.map); std::memcpy(l, l + uint64_t(c - 1) * vocab, uint64_t(vocab) * 4); } }
    gpu_s = g; cpu_s = now() - t0 - g;
}
void Model::eval(const int32_t* tok, uint32_t T, bool want) { eval_impl(tok, T, want, true); }
void Model::eval_impl(const int32_t* tok, uint32_t T, bool want, bool scores) {
    const double t0 = now(); if (T == 0 || T != batch(T) || pos + T > ctx) throw std::runtime_error("eval: bad batch or context full");
    for (uint32_t i = 0; i < T; i++) put_input(i, pos + i, tok[i]);
    static_cast<uint32_t*>(ctl_.map)[0] = pos; static_cast<uint32_t*>(ctl_.map)[1] = keep_; rope_words(pos + T);
    if (moe_) ex_.before(T, true);
    // Token IDs, position and expert addresses are read from mapped buffers on each submit.
    // The draft head also encodes a source offset, so cache only its steady-state row.
    const bool cache = T == 1 && scores && !profile && !d_.dry && (!mtp_ || last_ == 1);
    const uint32_t len = pos + T;
    auto& recording = decode_[len < 1024 ? 0 : len < 4096 ? 1 : 2][cur_][want];
    if (cache && recording.first) {
        const double wait = d_.replay(recording);
        gpu_s = d_.between(0, 1);
        cur_ = 1 - cur_;
        last_ = T; keep_ = fresh_ = 0; pos += T;
        cpu_s = now() - t0 - wait;
        return;
    }
    if (cache) d_.begin_static(); else d_.begin();
    const uint32_t a = d_.stamp();
    if (mtp_) d_.copy(hb_, h2_, n_ * 4, uint64_t(last_) * n_ * 4, 0), d_.barrier(), d_.copy(h2_, hb_, n_ * 4), d_.barrier();   // hidden state of the last token to row 0
    target(0, T, true, want, scores);
    if (mtp_) mtp(0, T, hb_, 0, 0, ~0u);
    run(a);
    if (cache) recording = d_.recording();
    last_ = T; keep_ = fresh_ = 0; pos += T; cpu_s = now() - t0 - cpu_s;
}
void Model::verify_lookup(const int32_t* tokens, uint32_t count, std::vector<int32_t>& out) {
    if (!lookup_min_batch() || (count != 2 && count != 4 && count != 8) || count > ctx - pos)
        throw std::runtime_error("invalid prompt lookup pass");
    const double t0 = now();
    for (uint32_t i = 0; i < count; ++i) put_token(i, tokens[i]);
    auto* ctl = static_cast<uint32_t*>(ctl_.map);
    ctl[0] = pos; ctl[1] = keep_; rope_words(pos + count);
    const uint32_t end = pos + count;
    auto& rec = lookup_[end < 1024 ? 0 : end < 4096 ? 1 : 2][cur_][count == 2 ? 0 : count == 4 ? 1 : 2];
    const bool cache = !profile && !d_.dry;
    if (cache && rec.first) {
        cpu_s = d_.replay(rec);
        gpu_s = d_.between(0, 1);
        cur_ = 1 - cur_;
    } else {
        if (cache) d_.begin_static(); else d_.begin();
        const uint32_t start = d_.stamp();
        target(0, count, false, false);
        run(start);
        if (cache) rec = d_.recording();
    }
    // Only the prefix whose predictions agree enters the recurrent state.
    // The last output is the target's correction (or the bonus token).
    uint32_t accepted = 0;
    do {
        const int32_t x = int32_t(argmax()[accepted++]);
        out.push_back(x);
        if (accepted == count || x != tokens[accepted]) break;
    } while (true);
    last_ = keep_ = accepted;
    fresh_ = 0;
    pos += accepted;
    cpu_s = now() - t0 - cpu_s;
}
void Model::clear_draft_recordings() {
    for (auto& bank : draft_rec_) for (auto& rec : bank) d_.free(rec);
}
uint32_t Model::speculate(int32_t next, uint32_t nd, std::vector<int32_t>& out, const Pick& pick) {
    const double t0 = now(); if (!mtp_) throw std::runtime_error("model has no draft head");
    if (nd == 0 || nd + 1 != batch(nd + 1) || pos + nd + 1 > ctx) throw std::runtime_error("speculate: bad draft length or context full");
    // ids_: slots 0..drafted_ hold the tokens whose hidden states are new to the draft head, ending with next; drafts follow from slot 8
    const uint32_t m = fresh_; put_token(m, next); auto* id = static_cast<uint32_t*>(ids_.map);
    static_cast<uint32_t*>(ctl_.map)[0] = pos; static_cast<uint32_t*>(ctl_.map)[1] = keep_; rope_words(pos + nd + 1);
    put_token(8, next);
    // The positions themselves are dynamic. Record only passes for which the
    // catch-up, draft and target attention all use the same slice count.
    const auto range = [](uint32_t n) { return n < 1024 ? 0u : n < 4096 ? 1u : 2u; };
    const bool cache = !moe_ && !profile && !d_.dry && last_ == m + 1 &&
                       pos >= m && range(pos - m) == range(pos + nd + 1);
    const uint32_t key = nd | (uint32_t(bool(pick)) << 4) | (range(pos) << 5);
    if (cache && key != draft_key_) {
        clear_draft_recordings();
        draft_key_ = key;
    }
    auto& rec = draft_rec_[cur_][m];
    if (cache && rec.first) {
        cpu_s = d_.replay(rec);
        gpu_s = d_.between(0, 1);
        cur_ = 1 - cur_;
    } else {
        if (cache) d_.begin_static(); else d_.begin();
        const uint32_t a = d_.stamp();
        uint32_t done = 0, T = m + 1;                                                // rows (token pos-m+i, hidden pos-m+i-1), i = 0..m
        while (T) { const uint32_t c = batch(T); mtp(done, c, hb_, last_ - m + done, int32_t(done) - int32_t(m), T == c ? 9 : ~0u); d_.barrier(); if (T == c) lastrow_ = c - 1; done += c; T -= c; }
        for (uint32_t i = 1; i < nd; i++) { mtp(8 + i, 1, hm_, i == 1 ? lastrow_ : 0, int32_t(i), 9 + i); d_.barrier(); }
        target(8, nd + 1, false, bool(pick));
        run(a);
        if (cache) rec = d_.recording();
    }
    const uint32_t* r = id + TARGET; uint32_t acc = 0;
    for (;; acc++) { const int32_t x = pick ? pick(logits() + uint64_t(acc) * vocab) : int32_t(r[acc]); out.push_back(x); if (acc == nd || uint32_t(x) != id[9 + acc]) break; }
    // next and acc drafts are now certain: they are replayed into the recurrent state by the next call
    std::vector<int32_t> t; for (uint32_t i = 0; i < acc; i++) t.push_back(int32_t(id[9 + i]));
    for (uint32_t i = 0; i < acc; i++) put_token(i, t[i]);
    keep_ = acc + 1; last_ = acc + 1; fresh_ = acc; pos += acc + 1; cpu_s = now() - t0 - cpu_s;
    return acc;
}
}
