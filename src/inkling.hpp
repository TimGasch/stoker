// Inkling 2 with a looped core ("inkling2_loop"): layers 6-17 run three times with their own caches and take messages from the pass before; every sublayer
// reads a learned mixture of earlier block outputs; attention over a window of 1024 positions, every 6th layer over the whole text, with learned scores by
// distance instead of rotary positions; short convolutions behind keys, values and sublayer outputs; 128 experts per layer, 8 used.
#pragma once
#include "experts.hpp"
#include "lm.hpp"
#include "longattn.hpp"
#include "ops.hpp"
namespace rx {
class Inkling final : public LM {
public:
    Inkling(Device& d, const ModelOpts& o);
    ~Inkling() override;
    void eval(const int32_t* tokens, uint32_t n, bool want_logits = false) override;
    void prefill(const int32_t* tokens, uint32_t n) override;
    uint32_t speculate(int32_t, uint32_t, std::vector<int32_t>&, const Pick&) override { throw std::runtime_error("no draft block for this model family"); }
    void save(uint32_t slot) override;
    void restore(uint32_t slot) override;
    void reset() override;
    void warmup(uint32_t nd) override;
    const float* logits() const override { return static_cast<const float*>(logits_.map); }
    const uint32_t* argmax() const override { return static_cast<const uint32_t*>(ids_.map); }
    bool has_mtp() const override { return false; }
    const Gguf& file() const override { return f_; }
    std::string usage() const override { return ex_.usage(); }
    const std::vector<int32_t>& tokens() const override { return toks_; }
private:
    static constexpr uint32_t N = 2304, NH = 24, KH = 8, HD = 128, EX = 128, FF = 1152, CH = 6656;   // CH: convolution channels, keys | values | attention | FFN
    struct Layer { bool swa = false; Mat q, k, v, gate, out, rel; Buffer an[3], fn, qr, fr, qc, rc, rb, sink, kc, vc, pc, fc, kd, vd, router, bias, s1, s2, msg, down[4], gain[4], forget[4], hd[4], hg[4], hf[4]; uint32_t gu = 0, dn = 0; uint64_t gub = 0; };   // weights
    struct Run { uint32_t ip = 0, pass = 0, ring = 0; Buffer kc, vc, st[2]; };                        // one execution of a layer: its caches and convolution states
    void pass(uint32_t T, bool want);
    void layer(uint32_t e, uint32_t T, std::vector<uint32_t>& blocks);
    void mix(const std::vector<uint32_t>& slots, bool use_h, const Buffer& q, uint32_t nq, const Buffer& out, uint32_t T);
    void ctl(Layer& l, uint32_t first, uint32_t n, const std::vector<Bind>& cur, uint32_t T);              // messages first.. first+n-1 into the inputs cur -> m2_ slots 0..n-1
    void prep(Bind x, const Buffer& w, uint32_t slot, uint32_t T, bool fixed = false);
    void conv(Run& r, const Buffer& x, uint32_t first, uint32_t n, uint32_t mode, const Buffer& w, const Buffer* dyn, const Buffer* cache, bool add, uint32_t T);
    void moe(Layer& l, uint32_t e, uint32_t T);
    void step(const char* n);
    void hash(const char* n, uint32_t e, const Buffer& b, uint64_t floats);
    void ranges(uint32_t p, const std::function<void(const Buffer&, uint64_t, uint64_t)>& f) const;
    Bind at(const Buffer& b, uint32_t slot, uint32_t T, uint32_t bytes) const { return {&b, uint64_t(slot) * T * N * bytes / 4}; }   // bytes: per 4 values
    Device& d_; Ops ops_; Gguf f_; Experts ex_; std::vector<Layer> L_; std::vector<Run> R_; Mat head_; Buffer onorm_, oq_; std::vector<float> tnorm_; const Tensor* emb_ = nullptr; std::vector<int32_t> toks_;
    Buffer h_, pre_, nb_, m_, m2_, ms_, g_, z_, gh_, gy_, fy_, f0_, xb_, xs_, xo_, xos_, qa_, ka_, va_, ga_, ra_, sk_, kd_, vd_, qn_, rn_, y_, rl_, id_, wt_, ye_, xe_, xes_, yd_, slist_, unit_, args_, em_, ctl_, lg_, logits_, ids_, am_, pb_;
    uint32_t np_ = 0, start_ = 0, end_ = 0, passes_ = 0, win_ = 0, cur_ = 0, rows_ = 0, PMAX = 512; float scale_ = 1, cap_ = 0, tq_ = 0, tr_ = 0, lfloor_ = 0, lalpha_ = 0; bool async_ = false; std::vector<uint32_t> bank_; std::map<uint64_t, Device::Recording> rec_;
    std::unique_ptr<LongAttn> long_; struct Snap { Buffer b; uint32_t pos = 0; std::vector<int32_t> toks; } snap_[SLOTS]; struct Mark { const char* n; uint64_t bytes; uint32_t s; }; std::vector<Mark> marks_;
};
}
