// Qwen 4 family ("qwen4exp"): hyper-connections, gated delta net, sparse attention every 4th layer, mixture of experts, n-gram table.
// Experts live in VRAM (hot) or in system RAM that the GPU reads over PCIe (cold); the CPU computes nothing per layer.
#pragma once
#include "experts.hpp"
#include "lm.hpp"
#include "ops.hpp"
namespace rx {
class Qwen4 final : public LM {
public:
    Qwen4(Device& d, const ModelOpts& o);
    ~Qwen4() override;
    void eval(const int32_t* tokens, uint32_t n, bool want_logits = false) override;
    void prefill(const int32_t* tokens, uint32_t n) override;
    uint32_t speculate(int32_t next, uint32_t nd, std::vector<int32_t>& out, const Pick& pick = {}) override;
    void save(uint32_t slot) override;
    void restore(uint32_t slot) override;
    void reset() override;
    void warmup(uint32_t nd) override;
    const float* logits() const override { return static_cast<const float*>(logits_.map); }
    const uint32_t* argmax() const override { return static_cast<const uint32_t*>(ids_.map); }
    uint32_t lookup_min_batch() const override { return 4; }
    void verify_lookup(const int32_t* tokens, uint32_t count, std::vector<int32_t>& out) override;
    void prefix(const int32_t* tokens, uint32_t n) override;
    bool has_mtp() const override { return mtp_; }
    const Gguf& file() const override { return *f_; }
    ExpertCounts expert_counts() const override {
        ExpertCounts c; ex_.counts(c.uses, c.hits); return c;
    }
    std::string usage() const override;
    bool supports_state() const override { return true; }
    bool state_storable() const override { return img_.empty(); }
    bool supports_images() const override { return true; }
    void add_image(const ImageSpan& s) override;
    // Joint decoding (qwen4_batch.cpp). use() chooses the conversation that all other calls work on; eval_batch() advances several
    // conversations by one token each in one submission. argmax()[i] and row i of logits() belong to seq[i].
    uint32_t sequences() const { return std::max<uint32_t>(1, uint32_t(seqs_.size())); }
    void use(uint32_t s);
    void eval_batch(const uint32_t* seq, const int32_t* tokens, uint32_t n, bool want_logits = false);
    bool park_gpu(const std::string&) override;
    bool resume_gpu(const std::string&) override;
    bool parked_gpu(const std::string&, const std::vector<int32_t>&, size_t) const override;
    size_t state_size() override;
    void write_state(const WriteState&) override;
    void read_state(const ReadState&) override;
    void store(const std::string& path) override;
    void load(const std::string& path) override;
    const std::vector<int32_t>& tokens() const override { return toks_; }
private:
    struct Mix { Mat di, up; Buffer gamma, inj; };     // hyper-connection: [low rank | inject] rows, up projection, norm weights
    struct Layer { uint32_t cap = 0;   /* cells of the caches */
        bool attn = false; Mix a, f; Mat qkvz, z, ba, out, q, k, v, sg, su, sd; Buffer conv, dt, sa, ng, al, be, st_c, st_s, xq[2], co[2], ab[2];
        Buffer nq, nk, kc, vc, ik, iq, ink, inq, ring, pk, router; uint32_t gu_type = 0, up_type = 0, dn_type = 0;
    };
    static constexpr uint32_t TOK = 16, PTOK = 32;   // ids_: results of the main model, tokens of small passes and drafts, prefill tokens
    static constexpr uint32_t RING = 2048, BUDGET = 512, DCAP = 8192, AB = 128;     // RING: positions kept for convolution and index pooling; AB: room for beta and alpha of a token
    // Dimensions of the 35B-A3B; the constructor sets those of Qwen3.8 Flash Next (fn_), whose kernels have the suffix _fn (shaders/dims.glsl).
    bool fn_ = false; uint32_t N = 2048, W = 8192, EX = 256, USED = 8, QH = 16, NV = 32, FF = 512, FP = 512, XQ = 12288, LR = 256;   // embedding, its 4 streams (= channels of the convolution), experts, used, query heads, value heads of the delta net, expert width, the same padded, values per row of xq, low rank
    std::string fk(const char* n) const { return fn_ ? std::string(n) + "_fn" : n; }
    Mat load_up8(const Tensor& t, uint64_t& bytes);            // matrix for hc_up8.comp
    void mix(const Mix& m, uint32_t T, uint32_t what);
    void gdn(Layer& l, uint32_t T, bool commit);
    void qsa(Layer& l, uint32_t T, bool keys_only = false);
    void moe(Layer& l, uint32_t il, uint32_t T);
    void ngram(uint32_t T);
    void draft_block(uint32_t src, uint32_t T, const Buffer& hid, uint32_t row, uint32_t slot, uint32_t at, uint32_t dst);   // dst = ~0u: only fill its caches
    void put_token(uint32_t slot, int32_t t);
    // Pictures in the conversation. p0: position at which the picture starts; delta0/1: position minus cell before and behind it (mod 2^32).
    struct Img { uint32_t at, n, gw, p0, delta0, delta1; std::shared_ptr<const std::vector<float>> data; };
    std::vector<Img> img_; uint32_t h_end_ = 0, w_end_ = 0;
    void rope_words(uint32_t* ctl, uint32_t end) const;        // dwords 3..10 for cells below `end`, see shaders/rope.glsl
    Bind ctl() const { return {&ctl_, uint64_t(slot_) * 256}; }
    void load_experts(const ModelOpts& o);
    void pack_piece(uint32_t il, int k, const uint8_t* src, uint32_t* dst) const; Tensor emb_own_; std::vector<uint8_t> emb_copy_;
    void ngram_rows(uint32_t T, uint32_t row = 0);
    void draft_room(uint32_t T);
    void draft_slot(uint32_t slot, uint32_t p);
    uint32_t dbase_ = 0, depoch_ = 0; bool skip_ = false;     // window of the draft block: position of cell 0, count of moves, not fed at the moment
    void state_io(const std::function<void(const Buffer&, uint64_t, uint64_t)>& f);   // calls f(buffer, offset, bytes) for every part of the state at pos
    void step(const char* n);
    void prefill_impl(const int32_t*, uint32_t, bool scores);
    void pass(uint32_t T, bool want, bool commit = true, bool scores = true);   // runs the tokens at toks_[pos..pos+T); without commit they stay replayable
    const Kernel& k(const std::string& n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, uint32_t T);   // kernel whose matrix output is fixed point (T <= 8) or half floats
    const Tensor& T_(const std::string& n) const; bool has(const std::string& n) const;
    std::string state_id_;
    // Two slots allow parking the active agent before restoring its peer.
    struct Parked { std::string name; std::vector<int32_t> tokens; uint32_t base = 0; uint64_t offset, bytes; };
    std::vector<Parked> parked_;  // sorted by buffer offset
    Buffer session_pool_{};
    void transfer_session(uint64_t offset, bool save);
    Device& d_; Ops ops_; std::unique_ptr<Gguf> f_, f2_, f3_;
    std::vector<Layer> L_; Mix head_mix_; Mat head_; const Tensor *emb_ = nullptr, *ple_ = nullptr; Buffer pkey_, pval_, pnk_, pnq_, pnc_, pconv_, pring_;
    uint64_t ple_rows_ = 0; bool cut_ = false;                  // small passes run in pieces: experts on the disk, or RX_PIECES=1 to measure what the pieces alone cost
    double t_piece_ = 0, t_need_ = 0; uint64_t n_piece_ = 0, n_pass_ = 0;
    Experts ex_; uint64_t gu_bytes_[64] = {}, g_bytes_[64] = {};      // experts of all layers; bytes of gate + up and of gate alone per layer
    Buffer res_, y_, inj_, inr_, z_, xn_, g_, cf_, xw_, xws_, xl_, xls_, xm_, xms_, xo_, xos_, y1_, y2_, y3_, y4_, y5_, ye_, xe_, xes_, yd_, rl_, id_, wt_, qn_, qi_, sc_, hist_, st_, list_, em_, pe_, key_, val_, ctl_, lg_, logits_, ids_, am_, pq_, pc_, qh_, slist_, unit_, args_, map_;
    uint64_t mult_[3] = {}, hoff_[16] = {}, hsize_[16] = {}; int32_t ple_eos_ = 0; std::vector<int32_t> toks_;
    uint32_t nl_ = 0, cur_ = 0, keep_ = 0, ple_layer_ = 1; float eps_ = 0, base_ = 0; uint32_t PMAX = 512;   // tokens per prefill pass
    bool mtp_ = false, async_ = false, kvq_ = false, kvram_ = false; 
    uint32_t slot_ = 0, at_ = 0;                  // control block (position, tokens to replay) and position of the pass being recorded
    uint32_t last_ = 0, fresh_ = 0;               // as in Model: row of hh_ with the last certain hidden state, tokens the draft block has not seen with it
    Mat eh_; Mix mtp_head_; Buffer enorm_, hnorm_, etab_, hh_, h2_, me_, ecpu_; uint32_t nsub_ = 0;
    struct Snap { Buffer b; uint32_t pos = 0, dbase = 0, epoch = 0; bool skip = false; std::vector<int32_t> toks; std::vector<Img> img; } snap_[SLOTS];
    std::map<uint64_t, Device::Pieces> prec_; Buffer idh_;       // passes in pieces and the experts chosen per layer, for experts on the disk
    bool looked_ = false;                                              // the last step was a lookup pass
    Buffer esc_;                                                       // [layer][expert] vec4: scales of gate and of up times down; empty without blk.N.ffn_exps_scale
    void load_expert_scales(); void feed_draft(int32_t next); void moe_activate(uint32_t il, uint32_t T, uint32_t instances);
    std::map<uint64_t, Device::Recording> rec_;  // recorded passes by token count, buffer parity, logits wanted, context bucket
    // What belongs to one conversation. The active one lives in the members, the others are parked here (see use()).
    struct Seq { uint32_t pos = 0, cur = 0, keep = 0, last = 0, fresh = 0, dbase = 0, depoch = 0; bool skip = false, looked = false; std::vector<int32_t> toks; std::vector<Img> img; std::vector<Buffer> own; std::map<uint64_t, Device::Recording> rec; Snap snap[SLOTS]; };
    std::vector<Seq> seqs_; uint32_t seq_ = 0; Buffer bxq_{}, bco_{}, bab_{};   // inputs, conv outputs and beta/alpha of the delta net layers in a joint pass
    std::map<std::vector<uint32_t>, Device::Recording> brec_;
    std::vector<Buffer*> seq_buffers();
    void swap_state(Seq& s);
    void alloc_seqs(uint32_t n);
    void free_seqs();
    void batch_ngram(const uint32_t* seq, uint32_t n);
    void batch_gdn(Layer& l, const uint32_t* seq, uint32_t n);
    void batch_qsa(Layer& l, const uint32_t* seq, uint32_t n, const uint32_t* nb);
    uint32_t blocks(uint32_t T, uint32_t cap) const;            // index blocks to scan, rounded up so that recordings stay valid for a while
    struct Mark { const char* n; uint64_t bytes; uint32_t s; }; std::vector<Mark> marks_;
};
}
