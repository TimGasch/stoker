#include "longattn.hpp"
#include <algorithm>
namespace rx {
LongAttn::LongAttn(Device& d, Ops& o, const char* kind, uint32_t heads, uint32_t hd, uint32_t pmax, uint32_t ctx) : d_(d), o_(o), kind_(kind), heads_(heads), hd_(hd), ctx_(ctx) {
    const uint64_t R = uint64_t((pmax + 127) / 128 * 128) * heads; q_ = d.alloc(R * hd * 2, Mem::Device); s_ = d.alloc(R * 4096, Mem::Device); p_ = d.alloc(R * 2048, Mem::Device); st_ = d.alloc(R * 16, Mem::Device); o__ = d.alloc(R * hd * 4, Mem::Device);
}
LongAttn::~LongAttn() { for (Buffer* b : {&q_, &s_, &p_, &st_, &o__}) d_.free(*b); }
void LongAttn::run(uint32_t kvh, uint32_t T, uint32_t pos, const Buffer& q, const Buffer& kc, const Buffer& vc, const Buffer& ctl, const std::vector<Bind>& soft, const Buffer& gate, const Buffer& xb, const Buffer& xs) {
    const uint32_t sh = heads_ / kvh; uint32_t u = 128; while (u > 32 && u / 2 * sh % 128 == 0) u /= 2; const uint32_t Tp = (T + u - 1) / u * u, R = Tp * sh, len = pos + T;   // whole groups of 128 rows
    struct { uint32_t heads, share, ctx, T, R, s0, first; } p{heads_, sh, ctx_, T, R, 0, 0}; const auto k = [&](const char* n, uint32_t binds, uint32_t sg, bool half = false) -> const Kernel& { return o_.get(std::string("am2_") + n + "_" + kind_, {binds, 28, half ? std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 1} : std::vector<uint32_t>{}, sg}); };
    d_.dispatch(k("prep", 2, 0), {{&q}, {&q_}}, &p, heads_, Tp); d_.barrier();
    for (uint32_t s = 0; s < len; s += 1024) {
        p.s0 = s; p.first = s == 0; d_.dispatch(k("score", 3, 32), {{&q_}, {&kc}, {&s_}}, &p, (std::min(1024u, len - s) + 255) / 256, R / 128, kvh); d_.barrier();
        std::vector<Bind> b{{&s_}, {&p_}, {&st_}, {&ctl}}; b.insert(b.end(), soft.begin(), soft.end()); d_.dispatch(k("soft", uint32_t(b.size()), 64), b, &p, R, kvh); d_.barrier();
        d_.dispatch(k("value", 4, 32), {{&p_}, {&vc}, {&st_}, {&o__}}, &p, (hd_ + 255) / 256, R / 64, kvh); d_.barrier();
    }
    d_.dispatch(k("out", 5, 0, true), {{&o__}, {&st_}, {&gate}, {&xb}, {&xs}}, &p, heads_, T);
}
}
