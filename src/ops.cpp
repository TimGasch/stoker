#define _CRT_SECURE_NO_WARNINGS
#include "ops.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <array>
#include <execution>
#include <exception>
namespace rx {
bool low_bits() { static const bool b = std::getenv("RX_HI8") != nullptr; return b; }   // 8-bit activations for the formats with code books
const Buffer* Ops::book(uint32_t type, bool expert) {
    if (expert && expert_tag(type)[0] != 'c') return nullptr;
    if (!expert && tile_format(type)->tag[0] != 'c') return nullptr; uint32_t n = 0; const uint16_t* g = code_book(type, n);
    auto i = book_.find(type); if (i == book_.end()) { i = book_.emplace(type, d.alloc(g ? n * 2 : 256, Mem::Device)).first; if (g) d.upload(i->second, g, n * 2); } return &i->second;
}
Ops::~Ops() { for (auto& b : book_) d.free(b.second); for (auto& k : k_) d.free(k.second); }
const Kernel& Ops::get(const std::string& n, const KernelOpts& o) {
    std::string key = n + "/" + std::to_string(o.subgroup); for (auto s : o.spec) key += "," + std::to_string(s);
    auto i = k_.find(key); if (i == k_.end()) i = k_.emplace(key, d.kernel(n, o)).first; return i->second;
}
static bool plain(uint32_t t) { return t == G_BF16 || t == G_F16; }
// Pack straight into the reusable host buffer. Each lane owns complete tiles.
void upload_tiles(Device& d, const Tensor& t, const Buffer& dst, uint64_t tb) {
    if (d.dry) return;
    const auto& stage = d.staging();
    const uint64_t tiles = (t.ne[1] + 63) / 64;
    const uint64_t chunk = std::max<uint64_t>(1, stage.size / tb);
    std::vector<uint32_t> large;
    if (tb > stage.size) large.resize(tb / 4);
    auto* out = large.empty() ? static_cast<uint32_t*>(stage.map) : large.data();
    constexpr std::array<unsigned, 6> lanes{0, 1, 2, 3, 4, 5};
    for (uint64_t i = 0; i < tiles; i += chunk) {
        const auto count = std::min(chunk, tiles - i);
        const auto pack = [&](uint64_t j) {
            const auto row = (i + j) * 64;
            tile_pack_wide(t.type, t.data, row, std::min<uint64_t>(64, t.ne[1] - row),
                           t.ne[0], out + j * tb / 4);
        };
        if (count < 4) {
            for (uint64_t j = 0; j < count; ++j) pack(j);
        } else {
            std::array<std::exception_ptr, lanes.size()> errors{};
            std::for_each(std::execution::par, lanes.begin(), lanes.end(), [&](unsigned w) {
                try {
                    for (auto j = count * w / lanes.size(); j < count * (w + 1) / lanes.size(); ++j) pack(j);
                } catch (...) { errors[w] = std::current_exception(); }
            });
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
        }
        if (large.empty()) {
            d.begin();
            d.copy(stage, dst, count * tb, 0, i * tb);
            d.submit();
        } else {
            d.upload(dst, out, count * tb, i * tb);
        }
    }
}
Mat Ops::load(const Tensor& t, uint64_t& bytes) {
    if (plain(t.type)) {                                         // half floats, columns in the order of the prefill input
        Mat m; m.cols = uint32_t(t.ne[0]); m.rows = uint32_t(t.ne[1]); m.type = G_BF16; if (m.cols % 256 || m.rows % 64) throw std::runtime_error(t.name + ": shape not supported without quantisation");
        if (d.dry) { m.b = d.alloc(uint64_t(m.cols) * m.rows * 2, Mem::Device); bytes += m.b.size; return m; }
        std::vector<float> f(m.cols); std::vector<uint16_t> h(uint64_t(m.cols) * m.rows); const uint64_t rb = row_bytes(t.type, m.cols); static const uint32_t O[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        for (uint32_t r = 0; r < m.rows; r++) { dequant_row(t.type, t.data + r * rb, f.data(), m.cols); for (uint32_t c = 0; c < m.cols; c++) h[uint64_t(r) * m.cols + c] = f32_to_f16(f[(c & ~7u) + O[c & 7]]); }
        m.b = d.alloc(h.size() * 2, Mem::Device); d.upload(m.b, h.data(), h.size() * 2); bytes += m.b.size; return m;
    }
    Mat m; m.cols = uint32_t(pad_cols(t.ne[0])); m.rows = uint32_t(t.ne[1]); m.type = t.type == G_Q5_0 ? G_Q8_0 : t.type; const TileFmt* f = tile_format(m.type); if (f) book(m.type);                    // uploads must not happen while commands are being recorded
    if (!f) throw std::runtime_error(t.name + ": quantisation type " + std::to_string(t.type) + " is not supported yet"); if (t.ne[0] % 32) throw std::runtime_error(t.name + ": row length is not a multiple of 32");
    const uint64_t tiles = (m.rows + 63) / 64, tb = f->bytes * 64 * (m.cols / 256); m.b = d.alloc(tb * tiles, Mem::Device); bytes += m.b.size; if (d.dry) return m;
    upload_tiles(d, t, m.b, tb);
    return m;
}
static std::vector<float> floats(const Tensor& t) { uint64_t k = 1; for (auto e : t.ne) k *= e; std::vector<float> v(k); dequant_row(t.type, t.data, v.data(), k); return v; }
static uint64_t count(const Tensor& t) { if (!row_bytes(t.type, 256)) throw std::runtime_error(t.name + ": unknown type"); uint64_t k = 1; for (auto e : t.ne) k *= e; return k; }
Buffer Ops::load_f32(const Tensor& t, uint64_t& bytes) { if (d.dry) { Buffer b = d.alloc(count(t) * 4, Mem::Device); bytes += b.size; return b; } const auto v = floats(t); Buffer b = d.alloc(v.size() * 4, Mem::Device); d.upload(b, v.data(), v.size() * 4); bytes += b.size; return b; }
Buffer Ops::load_f16(const Tensor& t, uint64_t& bytes) { if (d.dry) { Buffer b = d.alloc(count(t) * 2, Mem::Device); bytes += b.size; return b; } const auto v = floats(t); std::vector<uint16_t> h(v.size()); std::transform(v.begin(), v.end(), h.begin(), f32_to_f16); Buffer b = d.alloc(h.size() * 2, Mem::Device); d.upload(b, h.data(), h.size() * 2); bytes += b.size; return b; }
void Ops::mul(const Mat& m, const Buffer& xb, const Buffer& xs, const Buffer& y, uint32_t T, uint32_t rows, uint32_t) { mul_b(m, {&xb}, {&xs}, {&y}, T, rows); }
void Ops::mul_b(const Mat& m, Bind xb, Bind xs, Bind y, uint32_t T, uint32_t rows) {
    if (T <= 8) { mul_at(m, xb, xs, y, T, rows); return; } if (!rows) rows = m.rows; read += m.b.size * rows / m.rows;
    if (m.type == G_BF16) { struct { uint32_t K, rows; } p{m.cols, rows}; d.dispatch(get("mm_f16", {3, 8, {}, 32}), {{&m.b}, xb, y}, &p, rows / 64, (T + 63) / 64); return; }
    struct { uint32_t rows, sb, cols; } p{(rows + 63) / 64 * 64, m.cols / 256, T};
    const Buffer* g = book(m.type); std::vector<Bind> v{{&m.b}, xb, y}; if (g) v.push_back({g});
    d.dispatch(get(std::string("mm_wg_") + tile_format(m.type)->tag + "_n1", {g ? 4u : 3u, 12, {}, 32}), v, &p, (rows + 63) / 64, (T + 127) / 128);
}
void Ops::mul_at(const Mat& m, Bind xb, Bind xs, Bind y, uint32_t T, uint32_t rows) {
    if (!rows) rows = m.rows;
    // The Q6_K kernels for several columns round differently from the one-column kernel, and by the last layer the logits are
    // visibly different. With `alone` set, such a product gives each column what it would get by itself. Only formats
    // measured as bit-identical across widths (K4, K5, K8, mixed) stay together.
    if (alone && T > 1 && m.type != G_BF16) { const std::string tag = tile_format(m.type)->tag; if (tag != "k4" && tag != "k5" && tag != "k8" && tag != "kx") { for (uint32_t c = 0; c < T; c++) { mul_at(m, xb, xs, y, 1, rows); xb.off += uint64_t(m.cols) * 2; xs.off += uint64_t(m.cols) / 4; y.off += uint64_t(rows) * 4; } return; } }
    if (m.type == G_BF16) { read += m.b.size * T; struct { uint32_t K, rows; } p{m.cols, rows}; const uint32_t s = std::min(8u, m.cols / 256); d.dispatch(get("mv_f16x", {4, 8, {s, 64 * s}, 64}), {{&m.b}, xb, xs, y}, &p, (rows + 63) / 64, T); return; }
    const std::string tag = tile_format(m.type)->tag;
    if (T > 4 && (m.type == G_IQ4_NL || m.type == G_NVFP4)) { const uint32_t h = T / 2; mul_at(m, xb, xs, y, h, rows); xb.off += uint64_t(m.cols) * 2 * h; xs.off += uint64_t(m.cols) / 4 * h; y.off += uint64_t(rows) * 4 * h; mul_at(m, xb, xs, y, T - h, rows); return; }   // see mv_cb.comp
    read += m.b.size * rows / m.rows;
    struct { uint32_t rows, sb, xs, ys; } p{rows, m.cols / 256, m.cols / 32, rows};
    const uint32_t split = split_of(m.type, m.cols / 256, rows); const bool dot = m.type == G_Q6_K || m.type == G_Q8_0;
    const Buffer* g = book(m.type); std::vector<Bind> v{{&m.b}, xb, xs, y}; if (g) v.push_back({g});
    d.dispatch(get("mv_" + tag + "_c" + std::to_string(T), {g ? 5u : 4u, 16, dot ? std::vector<uint32_t>{split, 64 * split} : std::vector<uint32_t>{split, g && low_bits() ? 1u : 0u, 64 * split}, 64}), v, &p, (rows + 63) / 64);
}
}
