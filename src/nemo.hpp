// NemoChonk family ("nemochonk", Mistral 5 Nano 95B-A7B): three residual streams mixed by 3x3 matrices, recurrent layers with three delta updates per
// token, attention without positions whose 16 query heads share one key/value head and see at most 2048 chosen tokens, 512 experts in a latent space.
#pragma once
#include "experts.hpp"
#include "lm.hpp"
#include "ops.hpp"
namespace rx {
class Nemo final : public LM {
public:
    Nemo(Device& d, const ModelOpts& o);
    ~Nemo() override;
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
    static constexpr uint32_t N = 3072, EX = 512, USED = 10, CH = 16896, BUDGET = 2048, LAT = 768, FF = 4096;   // CH: convolution channels, LAT: latent width of the experts
    struct Layer { bool attn = false, ffn = false, moe = false; uint32_t m = 0, cr = 0, cf = 0;   // m: row among the expert layers, cr, cf: coefficient sets of the two reads
        Mat q, k, v, gate, al, be, out, ik, iq, fu, fd, ld, lu; Buffer an, fn, en, rn, conv, dt, sa, sn, st_c[2], st_s, kc, vc, pk, ikw, ikb, iqw, iqb, proj, router, bias; uint32_t ut = 0, dt_ = 0; uint64_t ub = 0; };
    void pass(uint32_t T, bool want);
    void hc(uint32_t set, uint32_t flags, const Buffer& n1, const Buffer& n2, uint32_t T);
    void gdp(Layer& l, uint32_t T);
    void mqa(Layer& l, uint32_t T);
    void moe(Layer& l, uint32_t T);
    void act(const Buffer& y, const Buffer& xb, const Buffer& xs, uint32_t values, uint32_t T);
    void block(const Buffer& y, uint64_t off, const Buffer& xb, const Buffer& xs, uint32_t values, uint32_t T);
    void step(const char* n);
    void hash(const char* n, const Buffer& b, uint64_t floats);
    const Kernel& k(const char* n, uint32_t binds, uint32_t push, uint32_t c0, uint32_t sg, uint32_t T);
    Bind ctl() const { return {&ctl_}; }
    uint32_t cand(uint32_t T) const;                             // candidates of the token selection, rounded up for reusable recordings; 0 = all tokens are seen
    Device& d_; Ops ops_; Gguf f_; Experts ex_; std::vector<Layer> L_; Mat head_; const Tensor* emb_ = nullptr; std::vector<int32_t> toks_;
    Buffer hn_, coef_, st_, y_, y2_, f0_, xm_, xms_, xo_, xos_, y1_, qa_, ka_, va_, ga_, al_, be_, cv_, go_, rl_, id_, wt_, y3_, xl_, xls_, ye_, xe_, xes_, yd_, qn_, q5_, qh_, hw_, sc_, hist_, zz_, list_, map_, slist_, unit_, args_, em_, ctl_, lg_, logits_, ids_, am_, book_[4];
    uint32_t nl_ = 0, cur_ = 0, PMAX = 512; float eps_ = 0, epsl_ = 0, scale_ = 1; bool kvq_ = false, async_ = false; uint32_t nm_ = 0;   /* expert layers */ std::map<uint64_t, Device::Recording> rec_;
    struct Snap { Buffer b; uint32_t pos = 0; std::vector<int32_t> toks; } snap_[SLOTS]; struct Mark { const char* n; uint64_t bytes; uint32_t s; }; std::vector<Mark> marks_;
};
}
