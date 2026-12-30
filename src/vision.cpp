#include "vision.hpp"
#include "image.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace rx {
namespace {
std::vector<float> floats(const Tensor& t) { uint64_t n = 1; for (auto e : t.ne) n *= e; std::vector<float> v(n); dequant_row(t.type, t.data, v.data(), n); return v; }
}
Buffer Vision::vector(const std::string& name) {
    const std::vector<float> v = floats(f_->get(name));
    Buffer b = d_.alloc(v.size() * 4, Mem::Device); d_.upload(b, v.data(), v.size() * 4); weight_bytes += b.size; return b;
}
// name.weight and name.bias; rows of the file are outputs. second: a matrix that is added (the two frames of the patch embedding).
Vision::Mat Vision::matrix(const std::string& name, const Tensor* second, bool use_second) {
    const Tensor& t = use_second ? *second : f_->get(name + ".weight");
    uint64_t total = 1; for (auto e : t.ne) total *= e;
    Mat m; m.out = uint32_t(t.ne.back()); m.in = uint32_t(total / m.out);
    if (m.in % 4) throw std::runtime_error(name + ": row length is not a multiple of 4");
    std::vector<float> v = floats(t);
    if (second && !use_second) { const std::vector<float> s = floats(*second); if (s.size() != v.size()) throw std::runtime_error(name + ": shapes differ"); for (size_t i = 0; i < v.size(); i++) v[i] += s[i]; }
    const uint32_t tiles = (m.out + 63) / 64, in4 = m.in / 4;
    std::vector<uint16_t> h(size_t(tiles) * in4 * 64 * 4, 0);
    for (uint32_t j = 0; j < m.out; j++) for (uint32_t i = 0; i < m.in; i++)
        h[((size_t(j / 64) * in4 + i / 4) * 64 + j % 64) * 4 + i % 4] = f32_to_f16(v[size_t(j) * m.in + i]);
    m.w = d_.alloc(h.size() * 2, Mem::Device); d_.upload(m.w, h.data(), h.size() * 2); weight_bytes += m.w.size;
    std::vector<float> b(size_t(tiles) * 64, 0.f); const std::vector<float> fb = floats(f_->get(name + ".bias"));
    if (fb.size() != m.out) throw std::runtime_error(name + ": bias does not fit");
    std::copy(fb.begin(), fb.end(), b.begin());
    m.b = d_.alloc(b.size() * 4, Mem::Device); d_.upload(m.b, b.data(), b.size() * 4); weight_bytes += m.b.size;
    return m;
}
Vision::Vision(Device& d, const std::string& path, uint32_t max_tokens) : d_(d), f_(std::make_unique<Gguf>(path)), max_tokens_(max_tokens) {
    const auto num = [&](const char* k, double def = 0) { return f_->num(std::string("clip.") + k, def); };
    if (f_->str("clip.projector_type") != "qwen3vl_merger") throw std::runtime_error("native image input supports the qwen3vl_merger projector only, this file has '" + f_->str("clip.projector_type") + "'");
    e_ = uint32_t(num("vision.embedding_length")); heads_ = uint32_t(num("vision.attention.head_count")); ff_ = uint32_t(num("vision.feed_forward_length"));
    patch_ = uint32_t(num("vision.patch_size")); merge_ = uint32_t(num("vision.spatial_merge_size", 2)); out_ = uint32_t(num("vision.projection_dim"));
    const uint32_t layers = uint32_t(num("vision.block_count")); eps_ = float(num("vision.attention.layer_norm_epsilon", 1e-6));
    if (!e_ || !heads_ || e_ / heads_ != 72 || e_ % 72 || merge_ != 2 || !layers) throw std::runtime_error("unsupported vision encoder dimensions");
    const auto three = [&](const char* k, float* v) { auto i = f_->kv.find(k); for (int c = 0; c < 3; c++) v[c] = i != f_->kv.end() && i->second.nums.size() == 3 ? float(i->second.nums[size_t(c)]) : 0.5f; };
    three("clip.vision.image_mean", mean_); three("clip.vision.image_std", std_);
    if (f_->find("v.deepstack.0.fc1.weight")) throw std::runtime_error("deepstack projectors are not supported yet");
    embed_ = matrix("v.patch_embd", &f_->get("v.patch_embd.weight.1"));
    first_ = matrix("v.patch_embd");
    second_ = matrix("v.patch_embd", &f_->get("v.patch_embd.weight.1"), true);
    if (second_.in != first_.in || second_.out != first_.out) throw std::runtime_error("invalid temporal patch shape");
    pos_ = floats(f_->get("v.position_embd.weight")); side_ = uint32_t(std::lround(std::sqrt(double(pos_.size() / e_))));
    patch_bias_ = floats(f_->get("v.patch_embd.bias"));
    // The embedding's own bias is added together with the position table, which is written into the output before the product.
    { const std::vector<float> zero((embed_.out + 63) / 64 * 64, 0.f); for (auto m : {&embed_, &first_, &second_}) d_.upload(m->b, zero.data(), zero.size() * 4); }
    for (uint32_t i = 0; i < layers; i++) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        blocks_.push_back({matrix(p + "attn_qkv"), matrix(p + "attn_out"), matrix(p + "ffn_up"), matrix(p + "ffn_down"),
                           vector(p + "ln1.weight"), vector(p + "ln1.bias"), vector(p + "ln2.weight"), vector(p + "ln2.bias")});
    }
    post_w_ = vector("v.post_ln.weight"); post_b_ = vector("v.post_ln.bias");
    mm0_ = matrix("mm.0"); mm1_ = matrix("mm.2");
    if (mm1_.out != out_ || mm0_.in != e_ * 4) throw std::runtime_error("unsupported merger shape");
    const uint64_t n = uint64_t(max_tokens_) * 4;
    const auto dev = [&](uint64_t values) { return d_.alloc(values * 4, Mem::Device); };
    in_ = dev(n * embed_.in); x_ = dev(n * e_); t_ = dev(n * e_); a_ = dev(n * e_); qkv_ = dev(n * 3 * e_); up_ = dev(n * ff_); pb_ = dev(n * 2);
    kmm_ = d_.kernel("vit_mm", {4, 20, {}, 64}); knorm_ = d_.kernel("vit_norm", {4, 8, {}, 64});
    krope_ = d_.kernel("vit_rope", {2, 8, {}, 64}); kattn_ = d_.kernel("vit_attn", {2, 8, {}, 64});
}
Vision::~Vision() {
    const auto mat = [&](Mat& m) { d_.free(m.w); d_.free(m.b); };
    mat(embed_); mat(first_); mat(second_); mat(mm0_); mat(mm1_);
    for (auto& b : blocks_) { mat(b.qkv); mat(b.proj); mat(b.up); mat(b.down); for (Buffer* v : {&b.ln1w, &b.ln1b, &b.ln2w, &b.ln2b}) d_.free(*v); }
    for (Buffer* b : {&post_w_, &post_b_, &in_, &x_, &t_, &a_, &qkv_, &up_, &pb_}) d_.free(*b);
    for (Kernel* k : {&kmm_, &knorm_, &krope_, &kattn_}) d_.free(*k);
}
void Vision::mm(const Mat& m, const Buffer& x, const Buffer& y, uint32_t n, bool gelu, bool add) {
    const struct { uint32_t n, in4, outs, gelu, add; } p{n, m.in / 4, m.out, gelu, add};
    d_.dispatch(kmm_, {{&x}, {&m.w}, {&m.b}, {&y}}, &p, (m.out + 63) / 64, (n + 15) / 16); d_.barrier();
}
void Vision::norm(const Buffer& x, const Buffer& w, const Buffer& b, const Buffer& y, uint32_t n) {
    const struct { uint32_t dim; float eps; } p{e_, eps_};
    d_.dispatch(knorm_, {{&x}, {&w}, {&b}, {&y}}, &p, n); d_.barrier();
}
ImageEmbedding Vision::encode(const uint8_t* file, size_t bytes, const std::string& next) {
    const double t0 = now();
    ImageEmbedding out; out.hash = 1469598103934665603ull; for (size_t i = 0; i < bytes; i++) out.hash = (out.hash ^ file[i]) * 1099511628211ull;
    if (!next.empty()) {
        out.hash = (out.hash ^ bytes ^ 0x564944454full) * 1099511628211ull;
        for (unsigned char c : next) out.hash = (out.hash ^ c) * 1099511628211ull;
    }
    for (const auto& r : recent_) if (r.hash == out.hash) { seconds = 0; return r; }
    const Image raw = decode_image(file, bytes);
    const uint32_t cell = patch_ * merge_; const uint64_t area = uint64_t(cell) * cell;
    const auto size = smart_size(raw.w, raw.h, cell, std::min<uint64_t>(8, max_tokens_) * area, uint64_t(max_tokens_) * area);
    const Image im = resize_bicubic(raw, size.first, size.second);
    Image later;
    if (!next.empty()) {
        const auto frame = decode_image(reinterpret_cast<const uint8_t*>(next.data()), next.size());
        if (frame.w != raw.w || frame.h != raw.h) throw std::runtime_error("video frame sizes differ");
        later = resize_bicubic(frame, size.first, size.second);
    }
    out.gw = im.w / cell; out.gh = im.h / cell;
    const uint32_t pw = out.gw * merge_, ph = out.gh * merge_, n = pw * ph, tokens = out.gw * out.gh;
    if (!n || tokens > max_tokens_) throw std::runtime_error("the image does not fit into " + std::to_string(max_tokens_) + " image tokens");
    // Patches in the order of the merger: groups of 2 x 2, row by row. A patch is [channel][row][column].
    std::vector<float> in(size_t(n) * embed_.in), x(size_t(n) * e_); std::vector<uint32_t> at(size_t(n) * 2);
    std::vector<float> in2(next.empty() ? 0 : in.size());
    size_t i = 0;
    for (uint32_t ty = 0; ty < out.gh; ty++) for (uint32_t tx = 0; tx < out.gw; tx++) for (uint32_t dy = 0; dy < 2; dy++) for (uint32_t dx = 0; dx < 2; dx++, i++) {
        const uint32_t py = ty * 2 + dy, px = tx * 2 + dx; at[i * 2] = py; at[i * 2 + 1] = px;
        const auto patch = [&](const Image& frame, float* o) {
            for (uint32_t c = 0; c < 3; c++) for (uint32_t y = 0; y < patch_; y++) for (uint32_t xx = 0; xx < patch_; xx++)
                *o++ = (float(frame.rgb[(size_t(py * patch_ + y) * frame.w + px * patch_ + xx) * 3 + c]) / 255.f - mean_[c]) / std_[c];
        };
        patch(im, in.data() + i * embed_.in);
        if (!next.empty()) patch(later, in2.data() + i * embed_.in);
        // Position table, resampled bilinearly with aligned corners, plus the bias of the patch embedding.
        const float sy = ph > 1 ? float(py) * float(side_ - 1) / float(ph - 1) : 0.f, sx = pw > 1 ? float(px) * float(side_ - 1) / float(pw - 1) : 0.f;
        const uint32_t y0 = uint32_t(sy), x0 = uint32_t(sx), y1 = std::min(y0 + 1, side_ - 1), x1 = std::min(x0 + 1, side_ - 1);
        const float fy = sy - float(y0), fx = sx - float(x0);
        for (uint32_t k = 0; k < e_; k++) {
            const auto v = [&](uint32_t yy, uint32_t xv) { return pos_[(size_t(yy) * side_ + xv) * e_ + k]; };
            x[i * e_ + k] = (v(y0, x0) * (1 - fx) + v(y0, x1) * fx) * (1 - fy) + (v(y1, x0) * (1 - fx) + v(y1, x1) * fx) * fy + patch_bias_[k];
        }
    }
    d_.upload(in_, in.data(), in.size() * 4); d_.upload(x_, x.data(), x.size() * 4); d_.upload(pb_, at.data(), at.size() * 4);
    d_.begin(); mm(next.empty() ? embed_ : first_, in_, x_, n, false, true); d_.submit();
    if (!next.empty()) {
        d_.upload(in_, in2.data(), in2.size() * 4);
        d_.begin(); mm(second_, in_, x_, n, false, true); d_.submit();
    }
    const struct { uint32_t e, head; } rp{e_, e_ / heads_}; const struct { uint32_t n, e4; } ap{n, e_ / 4};
    for (auto& b : blocks_) {                                      // one submission per block: a long image must not trip the driver's watchdog
        d_.begin();
        norm(x_, b.ln1w, b.ln1b, t_, n);
        mm(b.qkv, t_, qkv_, n);
        d_.dispatch(krope_, {{&qkv_}, {&pb_}}, &rp, n); d_.barrier();
        d_.dispatch(kattn_, {{&qkv_}, {&a_}}, &ap, heads_, (n + 15) / 16); d_.barrier();
        mm(b.proj, a_, x_, n, false, true);
        norm(x_, b.ln2w, b.ln2b, t_, n);
        mm(b.up, t_, up_, n, true);
        mm(b.down, up_, x_, n, false, true);
        d_.submit();
    }
    d_.begin(); norm(x_, post_w_, post_b_, t_, n); mm(mm0_, t_, up_, tokens, true); mm(mm1_, up_, a_, tokens); d_.submit();
    auto data = std::make_shared<std::vector<float>>(size_t(tokens) * out_); d_.download(a_, data->data(), data->size() * 4);
    out.data = std::move(data);
    if (recent_.size() >= 8) recent_.erase(recent_.begin());
    recent_.push_back(out);
    seconds = now() - t0;
    return out;
}
}
