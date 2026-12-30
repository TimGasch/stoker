// Common interface of the model families.
#pragma once
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "gguf.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <thread>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace rx {
class Device;
// One picture of the conversation: the cells at .. at + gw * gh take these vectors instead of token embeddings.
struct ImageSpan { uint32_t at = 0, gw = 0, gh = 0; uint64_t hash = 0; std::shared_ptr<const std::vector<float>> data; };
struct ModelStats { uint64_t weight_bytes = 0, state_bytes = 0, host_bytes = 0; double load_s = 0; };
struct ModelOpts { std::string path, mtp; uint32_t ctx = 4096; double vram_gb = 0; /* experts in VRAM, 0 = as much as fits */ std::string usage; /* expert use counts */ uint32_t kv_bits = 16; bool kv_in_ram = false; /* Qwen 4: cache precision (16 or 4) and place */ uint32_t pass = 0; /* Qwen 4: tokens per prefill pass, 64 to 1536, 0 = 1024 from 32768 tokens of context, else 512; larger is faster for long prompts and costs 0.56 MB of VRAM per token */ std::string ngram; uint64_t session_vram = 0; /* Qwen 4: file with the n-gram table, if it is not part 2 beside the model; also RX_NGRAM */ uint32_t seqs = 1; /* Qwen 4 35B: conversations with their own caches, for joint decoding */ };
class LM {
public:
    virtual ~LM() = default;
    static constexpr uint32_t TMAX = 8, SLOTS = 3;             // tokens per small pass: 1, 2, 3, 4, 6 or 8
    static uint32_t batch(uint32_t n) { return n >= 8 ? 8 : n >= 6 ? 6 : n > 4 ? 4 : n; }
    using Pick = std::function<int32_t(const float*)>;
    virtual void eval(const int32_t* tokens, uint32_t n, bool want_logits = false) = 0;
    virtual void prefill(const int32_t* tokens, uint32_t n) = 0;
    // Prefix only: no caller will consume scores for these tokens.
    virtual void prefix(const int32_t* tokens, uint32_t n) { prefill(tokens, n); }
    virtual uint32_t speculate(int32_t next, uint32_t nd, std::vector<int32_t>& out, const Pick& pick = {}) = 0;
    virtual void save(uint32_t slot) = 0;
    virtual void restore(uint32_t slot) = 0;
    virtual void reset() = 0;
    virtual void warmup(uint32_t nd) = 0;
    virtual const float* logits() const = 0;
    virtual const uint32_t* argmax() const = 0;
    // Check an externally proposed greedy continuation, starting at out.back().
    virtual uint32_t lookup_min_batch() const { return 0; }
    virtual void verify_lookup(const int32_t*, uint32_t, std::vector<int32_t>&) {}
    virtual bool has_mtp() const = 0;
    virtual const Gguf& file() const = 0;
    // Complete state (tokens, caches, recurrent states) as a file, so that a long prompt can be continued after a restart.
    using WriteState = std::function<void(const char*, size_t)>;
    using ReadState = std::function<void(char*, size_t)>;
    virtual bool supports_state() const { return false; }
    virtual bool state_storable() const { return supports_state(); }   // false while the conversation holds something a state file cannot keep
    virtual bool supports_images() const { return false; }
    virtual void add_image(const ImageSpan&) { throw std::runtime_error("native image input needs a Qwen 4 model"); }   // before the prefill that reaches cell `at`
    virtual bool park_gpu(const std::string&) { return false; }
    virtual bool parked_gpu(const std::string&, const std::vector<int32_t>&, size_t) const { return false; }
    virtual bool resume_gpu(const std::string&) { return false; }
    virtual size_t state_size() { return 0; }
    virtual void write_state(const WriteState&) { throw std::runtime_error("sessions require qwen4exp"); }
    virtual void read_state(const ReadState&) { throw std::runtime_error("sessions require qwen4exp"); }
    virtual void store(const std::string&) { throw std::runtime_error("state files are not supported for this model family yet"); }
    virtual void load(const std::string&) { throw std::runtime_error("state files are not supported for this model family yet"); }
    virtual const std::vector<int32_t>& tokens() const { static const std::vector<int32_t> none; return none; }   // evaluated tokens, if kept
    struct ExpertCounts { uint64_t uses = 0, hits = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    virtual std::string usage() const { return ""; }            // expert use counts, one line per layer
    // RX_PAUSE="passes,seconds": lets the card cool down while a very long prompt is read, for measurements. The time is reported so that it can be subtracted.
    void rest(bool more) {
        static const char* e = std::getenv("RX_PAUSE"); static const uint32_t every = e ? uint32_t(std::atoi(e)) : 0; static const char* c = e ? std::strchr(e, ',') : nullptr; static const int secs = c ? std::atoi(c + 1) : 0;
        if (!more) { if (rested_ > 0) std::fprintf(stderr, "pauses while reading: %.0f s (part of the reported time)\n", rested_); rested_ = 0; passes_done_ = 0; return; }
        if (every && ++passes_done_ % every == 0) { std::this_thread::sleep_for(std::chrono::seconds(secs)); rested_ += secs; }
    }
    double rested_ = 0; uint32_t passes_done_ = 0;
    uint32_t vocab = 0, pos = 0, ctx = 0;
    double gpu_s = 0, cpu_s = 0;
    bool profile = false;
    std::map<std::string, std::pair<double, uint64_t>> prof;
    ModelStats stats;
};
// Rotation frequencies for the control buffer (256 bytes: position, uncommitted tokens, position of cell 0, ..., fr[32] at dword 16), see shaders/rope.glsl.
inline void write_rope(void* ctl, double base, uint32_t rot) { auto* u = static_cast<uint32_t*>(ctl); u[2] = 0; for (uint32_t i = 0; i < rot / 2 && i < 32; i++) u[16 + i] = uint32_t(uint64_t(std::llround(std::pow(base, -2.0 * i / rot) / 6.283185307179586476925 * 4294967296.0))); }
std::unique_ptr<LM> load_model(Device& d, const ModelOpts& o);    // chooses the family from general.architecture
}
