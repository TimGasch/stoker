// Vision encoder of the Qwen3-VL family (projector "qwen3vl_merger" without deepstack, as shipped with Qwen 3.5 and Qwen 4), run on the GPU
// from the mmproj GGUF. One still or temporal frame pair per call.
#pragma once
#include "gguf.hpp"
#include "vk.hpp"
#include <memory>
#include <string>
#include <vector>
namespace rx {
struct ImageEmbedding {
    uint32_t gw = 0, gh = 0;          // tokens per row and column
    std::shared_ptr<const std::vector<float>> data;   // [gh][gw][dim]
    uint64_t hash = 0;                // of the file: tells pictures apart in the conversation
};
class Vision {
public:
    Vision(Device& d, const std::string& mmproj, uint32_t max_tokens = 1280);
    ~Vision();
    ImageEmbedding encode(const uint8_t* file, size_t bytes, const std::string& next = {});
    uint32_t dim() const { return out_; }
    uint64_t weight_bytes = 0;
    double seconds = 0;               // of the last call
private:
    struct Mat { Buffer w, b; uint32_t in = 0, out = 0; };
    struct Block { Mat qkv, proj, up, down; Buffer ln1w, ln1b, ln2w, ln2b; };
    Mat matrix(const std::string& name, const Tensor* second = nullptr, bool use_second = false);
    Buffer vector(const std::string& name);
    void mm(const Mat& m, const Buffer& x, const Buffer& y, uint32_t n, bool gelu = false, bool add = false);
    void norm(const Buffer& x, const Buffer& w, const Buffer& b, const Buffer& y, uint32_t n);
    Device& d_; std::unique_ptr<Gguf> f_;
    uint32_t e_ = 0, heads_ = 0, ff_ = 0, patch_ = 0, merge_ = 0, out_ = 0, side_ = 0, max_tokens_ = 0; float eps_ = 1e-6f, mean_[3], std_[3];
    Mat embed_, first_, second_, mm0_, mm1_; std::vector<Block> blocks_; Buffer post_w_, post_b_; std::vector<float> pos_, patch_bias_;
    Buffer in_, x_, t_, a_, qkv_, up_, pb_;
    Kernel kmm_, knorm_, krope_, kattn_;
    std::vector<ImageEmbedding> recent_;     // a chat sends its pictures again with every turn
};
}
