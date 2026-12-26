#define _CRT_SECURE_NO_WARNINGS
// rxcheck: loads a model without a graphics card and without reading its weights. Every tensor must be found, have the right shape and a supported
// format; prints where the memory would go. The files may end behind their tensor lists.   rxcheck MODEL [CTX] [KV_BITS] [PASS]
#include "lm.hpp"
#include "vk.hpp"
#include <cstdio>
using namespace rx;
int main(int argc, char** argv) {
    if (argc < 2) { std::puts("usage: rxcheck MODEL [CTX] [KV_BITS] [PASS]"); return 2; }
    try {
        Gguf::headers_only = true; Device d{Device::Dry{}}; ModelOpts o; o.path = argv[1]; o.ctx = argc > 2 ? uint32_t(atoi(argv[2])) : 32768; o.kv_bits = argc > 3 ? uint32_t(atoi(argv[3])) : 4; o.pass = argc > 4 ? uint32_t(atoi(argv[4])) : 0; if (const char* e = std::getenv("RX_EXPERT_VRAM")) o.vram_gb = atof(e);
        auto m = load_model(d, o); const auto& s = m->stats;
        std::printf("vocabulary %u, context %u\nVRAM %.2f GB: weights %.2f (with experts), caches and recurrent states %.2f, work areas %.2f\npinned system RAM %.2f GB, of it experts %.2f\n", m->vocab, m->ctx, d.allocated() / 1e9, s.weight_bytes / 1e9, s.state_bytes / 1e9, (double(d.allocated()) - double(s.weight_bytes) - double(s.state_bytes)) / 1e9, d.host_allocated() / 1e9, s.host_bytes / 1e9);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
