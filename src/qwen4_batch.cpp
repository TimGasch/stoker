// Joint decoding of several conversations with Qwen 4 (35B-A3B): one token of each in one submission.
// Matrix products, routers, experts and the output head see the tokens as one small pass. Everything that reads or writes the state of a
// conversation (attention caches and index, delta net states, n-gram ring, positions) is dispatched once per conversation, on its own
// buffers and with its own control block; these dispatches touch disjoint memory and overlap on the GPU. No drafts, text tokens only.
#define NOMINMAX
#include "qwen4.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace rx {
std::vector<Buffer*> Qwen4::seq_buffers() {
    std::vector<Buffer*> v{&pring_, &sc_, &hist_, &st_, &map_, &list_, &qi_, &qh_};
    if (mtp_) v.push_back(&hh_);
    for (auto& l : L_) {
        if (l.attn) for (Buffer* b : {&l.kc, &l.vc, &l.pk, &l.ring}) v.push_back(b);
        else for (Buffer* b : {&l.st_c, &l.st_s, &l.xq[0], &l.xq[1], &l.co[0], &l.co[1], &l.ab[0], &l.ab[1]}) v.push_back(b);
    }
    return v;
}
void Qwen4::swap_state(Seq& s) {
    const auto v = seq_buffers();
    for (size_t i = 0; i < v.size(); i++) std::swap(*v[i], s.own[i]);
    std::swap(pos, s.pos); std::swap(cur_, s.cur); std::swap(keep_, s.keep); std::swap(last_, s.last); std::swap(fresh_, s.fresh); std::swap(dbase_, s.dbase); std::swap(depoch_, s.depoch);
    std::swap(skip_, s.skip); std::swap(looked_, s.looked); toks_.swap(s.toks); img_.swap(s.img); rec_.swap(s.rec);
    for (uint32_t i = 0; i < SLOTS; i++) std::swap(snap_[i], s.snap[i]);
}
void Qwen4::use(uint32_t s) {
    if (s == seq_) return;
    if (s >= seqs_.size()) throw std::runtime_error("no such conversation");
    swap_state(seqs_[seq_]); swap_state(seqs_[s]); seq_ = s;
}
void Qwen4::alloc_seqs(uint32_t n) {
    if (fn_ || n > 4) throw std::runtime_error("joint decoding: Qwen 4 35B with at most 4 conversations");
    const auto v = seq_buffers();
    seqs_.resize(n);
    ex_.settle_rounds = 4;   // every turn reads a short new part: settling the experts after each cost 80 ms of its waiting time
    seqs_[0].own.assign(v.size(), Buffer{});
    for (uint32_t s = 1; s < n; s++) {
        for (Buffer* b : v) {
            uint64_t size = b->size; bool host = false;
            if (b == &sc_) size = std::max<uint64_t>(8u << 20, 128ull * (ctx / 4 + 1) * 4);   // chunks of up to 128 tokens
            for (auto& l : L_) if (l.attn && (b == &l.kc || b == &l.vc)) host = kvram_;
            seqs_[s].own.push_back(d_.alloc(size, host ? Mem::HostRead : Mem::Device));
        }
        d_.begin(); for (auto& b : seqs_[s].own) d_.fill(b, 0); d_.submit();
    }
    bxq_ = d_.alloc(uint64_t(TMAX) * XQ * 4, Mem::Device); bco_ = d_.alloc(uint64_t(TMAX) * W * 4, Mem::Device); bab_ = d_.alloc(uint64_t(TMAX) * AB * 4, Mem::Device);
}
void Qwen4::free_seqs() {
    for (auto& r : brec_) d_.free(r.second); brec_.clear();
    for (auto& s : seqs_) { for (auto& b : s.own) d_.free(b); for (auto& r : s.rec) d_.free(r.second); for (auto& n : s.snap) d_.free(n.b); }
    seqs_.clear(); d_.free(bxq_); d_.free(bco_); d_.free(bab_);
}
void Qwen4::batch_ngram(const uint32_t* seq, uint32_t n) {
    struct { uint32_t K, s; } p1{N, W}, p2{N, N};
    d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&pkey_}, {&pe_}, {&key_}}, &p1, W, n); d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&pval_}, {&pe_}, {&val_}}, &p2, N, n); step("ngram");
    struct { float eps; uint32_t ring; } pg{eps_, RING};
    for (uint32_t c = 0; c < n; c++) { use(seq[c]); slot_ = 8 + c; const uint64_t o = uint64_t(c) * W * 4; d_.dispatch(ops_.get("ple_gate", {8, 8, {}, 64}), {{&res_, o}, {&key_, o}, {&val_, uint64_t(c) * N * 4}, {&pnk_}, {&pnq_}, {&pnc_}, {&pring_}, ctl()}, &pg, 4, 1); }
    step("ngram");
    const uint32_t ring = RING;
    for (uint32_t c = 0; c < n; c++) { use(seq[c]); slot_ = 8 + c; d_.dispatch(ops_.get("ple_conv", {4, 4, {}, 0}), {{&res_, uint64_t(c) * W * 4}, {&pring_}, {&pconv_}, ctl()}, &ring, 4, 1); }
    step("ngram");
}
void Qwen4::batch_gdn(Layer& l, const uint32_t* seq, uint32_t n) {
    ops_.mul(l.qkvz, xm_, xms_, bxq_, n); ops_.mul(l.ba, xm_, xms_, bab_, n); step("gdn in");
    struct { uint32_t ch, nk, T; float eps; uint32_t commit, xs; } pc{W, 16, 1, eps_, 1, XQ};
    for (uint32_t c = 0; c < n; c++) {
        use(seq[c]); slot_ = 8 + c; const Bind xq{&bxq_, uint64_t(c) * XQ * 4}, co{&bco_, uint64_t(c) * W * 4};
        d_.dispatch(ops_.get("gdn_conv", {6, 24, {}, 64}), {xq, {&l.st_c}, {&l.conv}, co, xq, ctl()}, &pc, W / 128);   // binding 4 is only read for tokens to replay: none
    }
    step("gdn state");
    struct { uint32_t ch, nk, nv, T, commit, as; } pg{W, 16, NV, 1, 1, 64};
    for (uint32_t c = 0; c < n; c++) {
        use(seq[c]); slot_ = 8 + c; const Bind co{&bco_, uint64_t(c) * W * 4}, al{&bab_, uint64_t(c) * 256 + 128}, be{&bab_, uint64_t(c) * 256};
        d_.dispatch(ops_.get("gdn_step", {11, 24, {}, 64}), {co, {&l.st_s}, al, be, {&l.dt}, {&l.sa}, {&y1_, uint64_t(c) * NV * 512}, co, al, be, ctl()}, &pg, 32, NV);
    }
    step("gdn state");
    struct { uint32_t nv; float eps; uint32_t zs, zo; } po{NV, eps_, XQ, W};
    d_.dispatch(k("gdn_out_q", 5, 16, 1, 0, n), {{&y1_}, {&bxq_}, {&l.ng}, {&xo_}, {&xos_}}, &po, NV, n); step("gdn state");
    ops_.mul(l.out, xo_, xos_, y_, n); step("gdn out");
}
void Qwen4::batch_qsa(Layer& l, const uint32_t* seq, uint32_t n, const uint32_t* nb) {
    ops_.mul(l.q, xm_, xms_, y1_, n); ops_.mul(l.k, xm_, xms_, y2_, n); ops_.mul(l.v, xm_, xms_, y3_, n);
    struct { uint32_t K, s; } p1{N, 128}, p2{N, 512};
    d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.ik}, {&cf_}, {&y4_}}, &p1, 128, n); d_.dispatch(ops_.get("mv_f16", {3, 8, {}, 64}), {{&l.iq}, {&cf_}, {&y5_}}, &p2, 512, n); step("attn in");
    const uint64_t sq = uint64_t(l.q.rows) * 4, sk = uint64_t(l.k.rows) * 4, sv = uint64_t(l.v.rows) * 4, sn = uint64_t(QH) * 1024;
    const uint32_t ring = RING, cap = l.cap / 4 + 1, bud = BUDGET;
    struct { uint32_t heads, rot, ctx; float eps, base; int32_t off; } pq{QH, 64, l.cap, eps_, base_, 0}, pk{2, 64, l.cap, eps_, base_, 0};
    struct { uint32_t rot; float eps, base; } pi{64, eps_, base_};
    for (uint32_t c = 0; c < n; c++) {
        use(seq[c]); slot_ = 8 + c;
        d_.dispatch(ops_.get("attn_kv", {7, 24, {0, kvq_}, 64}), {{&y1_, c * sq}, {&l.nq}, {&y3_, c * sv}, {&qn_, c * sn}, {&l.kc}, {&l.vc}, ctl()}, &pq, QH, 1);
        d_.dispatch(ops_.get("attn_kv", {7, 24, {1, kvq_}, 64}), {{&y2_, c * sk}, {&l.nk}, {&y3_, c * sv}, {&qn_, c * sn}, {&l.kc}, {&l.vc}, ctl()}, &pk, 2, 1);
        d_.dispatch(ops_.get("qsa_raw", {3, 4, {}, 0}), {{&y4_, uint64_t(c) * 512}, {&l.ring}, ctl()}, &ring, 1);
        d_.dispatch(ops_.get("qsa_q", {5, 12, {}, 64}), {{&y5_, uint64_t(c) * 2048}, {&l.inq}, {&qi_}, ctl(), {&qh_}}, &pi, 4, 1);
    }
    step("attn index");
    struct { uint32_t ring, T, rot; float eps, base; } pp{RING, 1, 64, eps_, base_};
    for (uint32_t c = 0; c < n; c++) { use(seq[c]); slot_ = 8 + c; d_.dispatch(ops_.get("qsa_pool", {4, 20, {}, 64}), {{&l.ring}, {&l.ink}, {&l.pk}, ctl()}, &pp, 1); }
    step("attn index");
    struct { uint32_t blocks, t0; } ps{cap, 0};
    bool any = false;
    for (uint32_t c = 0; c < n; c++) if (nb[c]) {
        any = true; use(seq[c]); slot_ = 8 + c;
        d_.dispatch(ops_.get("qsa_score", {4, 8, {}, 64}), {{&qi_}, {&l.pk}, {&sc_}, ctl()}, &ps, (nb[c] + 63) / 64, 1); d_.fill(map_, 0);
    }
    if (any) {
        step("attn index");
        for (uint32_t q = 0; q < 3; q++) {
            for (uint32_t c = 0; c < n; c++) if (nb[c]) { use(seq[c]); slot_ = 8 + c; d_.dispatch(ops_.get("qsa_hist", {4, 8, {q}, 0}), {{&sc_}, {&hist_}, {&st_}, ctl()}, &ps, (nb[c] + 16383) / 16384, 1); }
            step("attn index");
            for (uint32_t c = 0; c < n; c++) if (nb[c]) { use(seq[c]); d_.dispatch(ops_.get("qsa_find", {2, 4, {q}, 64}), {{&hist_}, {&st_}}, &bud, 1, 1); }
            step("attn index");
        }
        const uint32_t words = cap / 32 + 1; struct { uint32_t blocks, t0, words; } p3{cap, 0, words};
        for (uint32_t c = 0; c < n; c++) if (nb[c]) { use(seq[c]); slot_ = 8 + c; d_.dispatch(ops_.get("qsa_pick", {4, 12, {}, 0}), {{&sc_}, {&st_}, {&map_}, ctl()}, &p3, (nb[c] + 255) / 256, 1); }
        step("attn index");
        for (uint32_t c = 0; c < n; c++) if (nb[c]) { use(seq[c]); struct { uint32_t words, t0, used; } pl{words, 0, (nb[c] + 31) / 32}; d_.dispatch(ops_.get("qsa_list", {3, 12, {}, 0}), {{&map_}, {&list_}, {&st_}}, &pl, 1, 1); }
        step("attn index");
    }
    struct { uint32_t heads, share, ctx; int32_t off; uint32_t budget; } pa{QH, QH / 2, l.cap, 0, BUDGET};
    for (uint32_t c = 0; c < n; c++) {
        use(seq[c]); slot_ = 8 + c;
        d_.dispatch(k(kvq_ ? "attn_q8q" : "attn_q8", 8, 20, 0, 64, 1), {{&qn_, c * sn}, {&l.kc}, {&l.vc}, {&y1_, c * sq}, {&xo_, uint64_t(c) * QH * 512}, {&xos_, uint64_t(c) * QH * 64}, ctl(), {&list_}}, &pa, 2, 1);
    }
    step("attn");
    ops_.mul(l.out, xo_, xos_, y_, n); step("attn");
}
void Qwen4::eval_batch(const uint32_t* seq, const int32_t* tok, uint32_t n, bool want) {
    if (seqs_.empty() || !n || n > seqs_.size() || cut_) throw std::runtime_error("joint decoding is not available (conversations, or experts on the disk)");
    for (uint32_t c = 0; c < n; c++) for (uint32_t i = 0; i < c; i++) if (seq[i] == seq[c]) throw std::runtime_error("joint decoding: a conversation twice");
    const uint32_t back = seq_;
    for (uint32_t c = 0; c < n; c++) {   // check all before any of them changes
        use(seq[c]);
        if (keep_ || pos + 1 > ctx || tok[c] < 0 || uint32_t(tok[c]) >= vocab) { use(back); throw std::runtime_error("joint decoding: context full, token out of range or drafts waiting"); }
    }
    ex_.before(n, true);
    const double t0 = now(); const uint64_t rb = row_bytes(emb_->type, N); std::vector<float> e(N);
    std::vector<uint32_t> key{n, uint32_t(want)}; uint32_t nb[4] = {};
    for (uint32_t c = 0; c < n; c++) {
        use(seq[c]); at_ = pos; toks_.resize(pos); toks_.push_back(tok[c]);
        auto* u = static_cast<uint32_t*>(ctl_.map) + (8 + c) * 64; u[0] = pos; u[1] = 0; u[2] = 0; rope_words(u, pos + 1);
        dequant_row(emb_->type, emb_->data + uint64_t(tok[c]) * rb, e.data(), N); std::memcpy(static_cast<float*>(em_.map) + size_t(c) * N, e.data(), N * 4);
        ngram_rows(1, c);
        nb[c] = blocks(1, ctx); key.push_back(seq[c]); key.push_back(nb[c]);
    }
    const auto found = profile ? brec_.end() : brec_.find(key);
    if (found != brec_.end()) { const double w = d_.replay(found->second); gpu_s = d_.between(0, 1); cpu_s = now() - t0 - w; }
    else {
        if (brec_.size() > 64) { for (auto& r : brec_) d_.free(r.second); brec_.clear(); }
        struct Alone { bool& f; Alone(bool& x) : f(x) { f = true; } ~Alone() { f = false; } } alone(ops_.alone);
        if (profile) d_.begin(); else d_.begin_static();
        const uint32_t a = d_.stamp();
        for (uint32_t i = 0; i < n; i++) for (uint32_t s = 0; s < 4; s++) d_.copy(em_, res_, N * 4, uint64_t(i) * N * 4, (uint64_t(i) * 4 + s) * N * 4);
        step("embed");
        for (uint32_t i = 0; i < nl_; i++) {
            Layer& l = L_[i];
            if (i == ple_layer_) { mix(l.a, n, i ? 1 : 0); batch_ngram(seq, n); mix(l.a, n, 2); } else mix(l.a, n, i ? 3 : 2);
            if (l.attn) batch_qsa(l, seq, n, nb); else batch_gdn(l, seq, n);
            mix(l.f, n, 3); moe(l, i, n);
        }
        mix(head_mix_, n, 3); ops_.mul(head_, xm_, xms_, lg_, n); step("lm head");
        struct { uint32_t n, dst; } pm{vocab, 0};
        d_.dispatch(ops_.get("argmax", {3, 8, {0}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, (vocab + 4095) / 4096, n); d_.barrier(); d_.dispatch(ops_.get("argmax", {3, 8, {1}, 64}), {{&lg_}, {&am_}, {&ids_}}, &pm, 1, n);
        if (want) d_.copy(lg_, logits_, uint64_t(n) * vocab * 4);
        step("argmax");
        d_.copy(ex_.use, ex_.usec, ex_.use.size); const uint32_t b = d_.stamp(); const double w = d_.submit();
        if (!profile) brec_[key] = d_.recording();
        else { uint32_t q = a; for (auto& m : marks_) { auto& x = prof[m.n]; x.first += d_.between(q, m.s); x.second += m.bytes; q = m.s; } marks_.clear(); }
        gpu_s = d_.between(a, b); cpu_s = now() - t0 - w;
    }
    for (uint32_t c = 0; c < n; c++) {   // the token is in; the draft block has not seen it, so its window starts anew
        use(seq[c]); pos++; last_ = 1; fresh_ = 0; looked_ = false; if (mtp_) skip_ = true;
    }
    use(back);
}
}
