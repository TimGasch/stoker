// Byte-level BPE tokenizer from GGUF metadata (tokenizer.ggml.model = gpt2: Qwen, Tekken, o200k; gemma4: merges on plain UTF-8 with U+2581 for blanks).
#pragma once
#include <utility>
#include "gguf.hpp"
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace rx {
enum class Split { Qwen2, Marks, Tekken, O200k, Gemma };                       // pre-tokenizer rules
class Tokenizer {
public:
    explicit Tokenizer(const Gguf& f);
    std::vector<int32_t> encode(std::string_view text, bool special = true, const std::vector<std::pair<size_t, size_t>>& foreign = {}) const;   // foreign: ranges without control tokens
      // special: recognise control tokens in the text
    const std::string& bytes(int32_t t) const { return text_.at(size_t(t)); }         // UTF-8 fragments; may split characters
    bool control(int32_t t) const { return type_.at(size_t(t)) == 3; }
    int32_t find(const std::string& token) const;                                     // exact control or user-defined token, -1 if missing
    int32_t eos() const { return eos_; }
    int32_t bos() const { return bos_; }                          // -1: the model wants none
private:
    void piece(std::string_view p, std::vector<int32_t>& out) const;
    void line(std::string_view p, std::vector<int32_t>& out) const;                   // Gemma: merges over a whole line, characters without a token as bytes
    std::vector<std::string> text_; std::vector<uint8_t> type_;
    std::unordered_map<std::string, int32_t> special_; std::vector<std::pair<std::string, int32_t>> by_len_; bool lead_[256] = {};
    std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>> merge_;                // (left, right) -> (rank, merged)
    int32_t byte_[256] = {}; int32_t eos_ = -1, bos_ = -1; Split how_ = Split::Marks; bool whole_ = false;   // whole_: a word that is a token itself is not split and merged (qwen4)
    std::unordered_map<std::string, int32_t> words_;                                  // Gemma: every normal token by its text
};
std::vector<std::string_view> split_words(std::string_view s, Split how);           // the pre-tokenizer rule, exposed for tests
}
