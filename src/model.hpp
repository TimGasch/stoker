// Qwen 3.5 family ("qwen35", and "qwen35moe" with 256 experts per layer in VRAM or system RAM, UNTESTED: gated delta net layers with full attention every 4th layer), single sequence.
#pragma once
#include "experts.hpp"
#include "lm.hpp"
#include "vk.hpp"
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
namespace rx {
class Model final : public LM {
public:
    Model(Device& d, const std::string& path, uint32_t ctx, const std::string& mtp_path = "", uint32_t draft_vocab = 65536, uint32_t kv_bits = 16, const ModelOpts* more = nullptr);   // mtp_path: file with the draft block if the model has none
    ~Model() override;
    static constexpr uint32_t PMAX = 512;                      // tokens per prefill pass
    // Runs certain tokens at the current position. Fills argmax()[i], and logits() if want_logits.
    void eval(const int32_t* tokens, uint32_t n, bool want_logits = false) override;
    // Runs a prompt of any length; afterwards argmax()[0] and logits() belong to its last token.
    void prefill(const int32_t* tokens, uint32_t n) override;
    void prefix(const int32_t* tokens, uint32_t n) override { prefill_impl(tokens, n, false); }
    // One speculative step, greedy. next = the token after the current position (known, not yet evaluated), nd = drafts (nd + 1 in batch()).
    // Appends the verified tokens to out: accepted drafts plus the model's own next token. Output equals plain greedy decoding.
    // With pick, every token is drawn by pick(logits) and a draft counts only if it equals the draw: the exact target distribution.
    uint32_t speculate(int32_t next, uint32_t nd, std::vector<int32_t>& out, const Pick& pick = {}) override;
    // Copies of the recurrent state at the current position. Attention caches are positional and stay valid below it.
    void save(uint32_t slot) override;
    void restore(uint32_t slot) override;
    void reset() override;
    void warmup(uint32_t nd) override;          // compiles all pipelines by using them once, then resets
    const float* logits() const override { return static_cast<const float*>(logits_.map); }
    const uint32_t* argmax() const override { return static_cast<const uint32_t*>(ids_.map) + TARGET; }
    uint32_t lookup_min_batch() const override { return !moe_ && !mtp_ && lookup_ok_ ? 2 : 0; }
    void verify_lookup(const int32_t* tokens, uint32_t count, std::vector<int32_t>& out) override;
    bool has_mtp() const override { return mtp_; }
    const Gguf& file() const override { return f_; }
    std::string usage() const override { return moe_ ? ex_.usage() : ""; }
    // Pictures: dense models whose file says how positions split into time, row and column (M-RoPE).
    bool supports_images() const override { return !moe_ && h_end_; }
    void add_image(const ImageSpan& span) override;
private:
    struct Mat { Buffer b; uint32_t rows = 0, cols = 0, type = 0; };
    struct Layer { bool attn = false; Mat sg, su, sd; Buffer router; uint32_t gu_type = 0, dn_type = 0; uint64_t gu_bytes = 0;   /* experts: shared expert, router (last row: gate of the shared one) */ Mat qkv, z, al, be, out, q, k, v, up, gate, down; Buffer n1, n2, nq, nk, ng, conv, dt, sa, st_c, st_s, kc, vc, xq[2], co[2], a2[2], b2[2]; };
    static constexpr uint32_t TARGET = 16, PRE = 64;          // areas in ids_: input tokens and drafts, results of the target model, prompt tokens
    Buffer signs_;
    struct Img { uint32_t at, n, gw, p0, delta0, delta1; std::shared_ptr<const std::vector<float>> data; };
    std::vector<Img> img_; uint32_t h_end_ = 0, w_end_ = 0; std::vector<float> esign_;   // esign_: Prism signs of an embedding row
    void rope_words(uint32_t end);                                 // control words of shaders/rope.glsl for a pass that ends before cell `end`
    void put_input(uint32_t slot, uint32_t at, int32_t token);     // the token of cell `at`, or that cell's row of a picture
    std::map<uint32_t, uint32_t> sign_offsets_;
    void prism(uint32_t cols, uint32_t tokens, const Buffer* embedding = nullptr);
    Mat mat(const std::string& n);
    Buffer vec(const std::string& n);
    void load_attn(Layer& l, const std::string& p);
    void load_ffn(Layer& l, const std::string& p);
    void mul(const Mat& m, const Buffer& y, uint32_t T, uint32_t rows = 0, const Buffer* xb = nullptr, const Buffer* xs = nullptr);
    const Kernel& mvk(uint32_t type, uint32_t T, uint32_t split);
    void norm(const Kernel& k, const Buffer& h, uint64_t hoff, const Buffer& w, uint32_t T, uint32_t stride = 0, uint32_t off = 0, uint64_t foff = 0, const Buffer* f = nullptr);   // f: where the normalised values go as f32
    void moe(Layer& l, uint32_t il, uint32_t T);
    Experts ex_; bool moe_ = false, async_ = false; Buffer f0_, rl_, id_, wt_, ye_, xe_, xes_, yd_, slist_, unit_, args_; std::map<std::string, Kernel> named_; const Kernel& named(const std::string& n, const KernelOpts& o);
    void embed(uint32_t src, uint32_t T, const Buffer& h);
    void layer(Layer& l, const Buffer& h, bool first, uint32_t T, int32_t off, bool commit);
    void target(uint32_t src, uint32_t T, bool commit, bool want_logits, bool scores = true);
    void mtp(uint32_t src, uint32_t T, const Buffer& hs, uint32_t hrow, int32_t off, uint32_t dst);   // dst = ~0u: only fill its cache
    void best(const Buffer& l, uint32_t n, uint32_t rows, uint32_t dst);
    void put_token(uint32_t slot, int32_t t);
    struct Snap { Buffer b; uint32_t pos = 0; std::vector<Img> img; }; Snap snap_[SLOTS];
    void run(uint32_t a);
    void prefill_impl(const int32_t*, uint32_t, bool scores);
    void eval_impl(const int32_t*, uint32_t, bool want, bool scores);
    void big(const int32_t* tok, uint32_t T, bool want);
    const Kernel& mmk(uint32_t type);
    void step(const char* name);       // barrier, plus a timestamp when profiling
    struct Mark { const char* name; uint64_t bytes; uint32_t stamp; }; std::vector<Mark> marks_; uint64_t bytes_ = 0;
    Device::Recording draft_rec_[2][TMAX]{};
    uint32_t draft_key_ = ~0u;
    void clear_draft_recordings();
    bool lookup_ok_ = true;
    Device::Recording lookup_[3][2][3]{}; // length range, recurrent bank, 2/4/8 rows
    Device::Recording decode_[3][2][2]{}; // attention length range, recurrent bank, logits
    Device& d_; Gguf f_; std::unique_ptr<Gguf> fm_; const Gguf* src_ = nullptr;   // src_: file that mat() and vec() read
    std::vector<Layer> L_; Layer M_; Mat head_, eh_; Buffer norm_, mhn_, men_, msn_; const Tensor* emb_ = nullptr;
    std::map<uint64_t, Kernel> mv_; std::map<uint32_t, Buffer> book_; const Buffer* book(uint32_t type);   // code books by format
    Kernel kn0_, kna_, knk_, kswi_, kconv_, kgdn_, kgo_, kaq_, kak_, katt_, kam0_, kam1_, kemb_, kqx_, kcp_, fn0_, fna_, fnk_, fswi_, fgo_, fatt_, kap_, kam_, kmm_[6]; bool kvq_ = false;   // 4-bit key/value cache
    Buffer h_, h2_, hb_, hm_, xb_, xs_, y_, y2_, y3_, y4_, qn_, ctl_, logits_, lg_, ids_, am_, etab_, ecpu_, pq_, pc_, pb_, aq_, as_, ap_, ao_, ast_, akx_, avx_;   // the last five: attention by matrix products in prefill
    uint32_t n_ = 0, nff_ = 0, heads_ = 0, kvh_ = 0, rot_ = 0, nv_ = 0, nk_ = 0, nl_ = 0, nsub_ = 0, cur_ = 0, keep_ = 0,
        last_ = 0,      // row of hb_ that holds the hidden state of the last certain token
        fresh_ = 0,     // certain tokens after the first of the last speculative call: the draft head has not seen their real hidden states
        lastrow_ = 0; float eps_ = 0, base_ = 0; bool mtp_ = false;
};
}
