// One conversation at a time on top of Model: text in, text out, reuse of earlier prompts through state snapshots.
#pragma once
#include "lm.hpp"
#include "vk.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"
#include <functional>
namespace rx {
struct GenOpts { uint32_t max_tokens = 512, drafts = 3; SampleOpts sample; std::vector<std::string> stop; bool ignore_eos = false, reuse = true, lookup = false; std::vector<ImageSpan> images; };   // reuse: start from a snapshot of an earlier prompt if possible
struct GenStats { uint32_t prompt = 0, reused = 0, generated = 0, steps = 0; double prefill_s = 0, decode_s = 0; const char* finish = "length"; };
class Session {
public:
    Session(Device& d, const ModelOpts& o) : owned_(load_model(d, o)), model(*owned_), tok(model.file()) {}
    // stable = tokens at the start of the prompt that a follow-up request will repeat (0: all but the last); the snapshot is taken there.
    // emit receives complete UTF-8 pieces; returning false cancels.
    GenStats generate(const std::vector<int32_t>& prompt, const GenOpts& o, const std::function<bool(std::string_view)>& emit, size_t stable = 0);
    void clear();
    void named(bool value) { named_ = value; }
    bool checkpoint();
    void adopt();
    // Optional single-file cache for unnamed prompts.
    void keep_in(const std::string& path);
private:
    bool named_ = false;
    int latest_ = -1;
    std::string file_; size_t stored_ = 0;
    std::unique_ptr<LM> owned_;
public:
    LM& model; Tokenizer tok;
private:
    std::vector<int32_t> hist_;                                   // tokens whose attention entries are in the cache
    struct Saved { std::vector<int32_t> tokens; uint64_t used = 0; } saved_[LM::SLOTS]; uint64_t clock_ = 0;
};
}
