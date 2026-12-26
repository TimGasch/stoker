// Prefill attention over the whole text on the matrix cores for key/value heads of 128 (Inkling) or 512 values (Gemma 4), see shaders/am2.comp.
#pragma once
#include "ops.hpp"
#include <functional>
namespace rx {
class LongAttn {
public:
    LongAttn(Device& d, Ops& o, const char* kind, uint32_t heads, uint32_t hd, uint32_t pmax, uint32_t ctx);   // kind: "ink" or "gem"; ctx a multiple of 1024
    ~LongAttn();
    // q: [T][heads][hd]; caches [kv head][ctx][hd] half floats, zeroed before their first use; soft: further bindings of the softmax stage; result -> xb, xs
    void run(uint32_t kvh, uint32_t T, uint32_t pos, const Buffer& q, const Buffer& kc, const Buffer& vc, const Buffer& ctl, const std::vector<Bind>& soft, const Buffer& gate, const Buffer& xb, const Buffer& xs);
private:
    Device& d_; Ops& o_; std::string kind_; uint32_t heads_, hd_, ctx_; Buffer q_, s_, p_, st_, o__;
};
}
