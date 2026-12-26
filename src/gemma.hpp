// Gemma 4 family ("gemma4": 12B, 31B and the mixture of experts 26B-A4B): attention over a sliding window of 1024 positions, every 6th layer over the whole text with 512-wide heads,
// norms before and after every sublayer. The window layers keep a ring of cells; snapshots copy the window to system RAM.
#pragma once
#include "experts.hpp"
#include "lm.hpp"
#include "longattn.hpp"
#include "ops.hpp"
namespace rx {
class Gemma final : public LM {
public:
    Gemma(Device& d, const ModelOpts& o);
    ~Gemma() override;
    void eval(const int32_t* tokens, uint32_t n, bool want_logits = false) override;
    void prefill(const int32_t* tokens, uint32_t n) override;
    uint32_t speculate(int32_t, uint32_t, std::vector<int32_t>&, const Pick&) override { throw std::runtime_error("no draft block for this model family"); }
    void save(uint32_t slot) override;
    void restore(uint32_t slot) override;
    void reset() override { pos = 0; toks_.clear(); }
    void warmup(uint32_t nd) override;
    const float* logits() const override { return static_cast<const float*>(logits_.map); }
    const uint32_t* argmax() const override { return static_cast<const uint32_t*>(ids_.map); }
    bool has_mtp() const override { return false; }
    const Gguf& file() const override { return f_; }
    std::string usage() const override { return moe_ ? ex_.usage() : ""; }
    const std::vector<int32_t>& tokens() const override { return toks_; }
private:
    struct Layer { bool swa = false; uint32_t hd = 256, kvh = 1, ring = 0; float scale = 1; Mat q, k, v, out, gate, up, down; Buffer an, pan, fn, pfn, qn, kn, kc, vc, pre2, post1, post2, rs, router, es; uint32_t gu = 0, dn = 0; uint64_t gub = 0; };   // experts: norms, router input scale, router, expert scales, formats, bytes of gate+up
    void pass(uint32_t T, bool want);
    void norm(uint32_t flags, const Buffer& wy, const Buffer& wx, float scale, uint32_t T, bool fixed = false, const Buffer* w2 = nullptr, const Buffer* wr = nullptr);
    void moe(Layer& l, uint32_t il, uint32_t T);
    void attn(Layer& l, uint32_t T);
    void step(const char* n);
    const Kernel& k(const char* n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, bool half);
    Device& d_; Ops ops_; Gguf f_; Experts ex_; bool moe_ = false, async_ = false; uint32_t nfp_ = 0;   /* FFN width padded to 256 */ std::vector<Layer> L_; Mat head_; const Tensor* emb_ = nullptr; std::vector<int32_t> toks_;
    Buffer onorm_, fr_[2], h_, y_, y2_, qa_, ka_, va_, qn_, xb_, xs_, em_, ctl_, lg_, logits_, ids_, am_, re_, rl_, id_, wt_, ye_, xe_, xes_, yd_, slist_, unit_, args_;
    uint32_t nl_ = 0, n_ = 0, nff_ = 0, heads_ = 0, win_ = 0, PMAX = 512; float eps_ = 0, cap_ = 0; std::map<uint64_t, Device::Recording> rec_;
    std::unique_ptr<LongAttn> long_; struct Snap { Buffer b; uint32_t pos = 0; std::vector<int32_t> toks; } snap_[SLOTS]; struct Mark { const char* n; uint64_t bytes; uint32_t s; }; std::vector<Mark> marks_;
    void ranges(uint32_t p, const std::function<void(const Buffer&, uint64_t, uint64_t)>& f) const;   // the cells of the window that ends at position p
};
}
