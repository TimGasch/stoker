#include "sampler.hpp"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
namespace rx {
std::vector<std::pair<int32_t, float>> Sampler::distribution(const SampleOpts& o, const float* l, uint32_t n, const std::unordered_set<int32_t>& seen) {
    std::vector<std::pair<float, int32_t>> h;                  // min-heap of the k best
    std::vector<std::pair<int32_t, float>> r; const uint32_t extra = o.presence > 0 ? uint32_t(std::min<size_t>(seen.size(), n)) : 0;
    const uint32_t k = std::min(n, std::max(1u, o.temperature > 0 ? (o.top_k ? o.top_k : 1024u) : 1u) + extra);   // top_k = 0 (off) is capped at 1024 candidates
    const auto cmp = [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    for (uint32_t i = 0; i < n;) {
        if (h.size() == k && i + 8 <= n && !_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(l + i), _mm256_set1_ps(h.front().first), _CMP_GT_OQ))) { i += 8; continue; }
        for (const uint32_t e = std::min(n, i + 8); i < e; i++) { if (h.size() < k) { h.push_back({l[i], int32_t(i)}); std::push_heap(h.begin(), h.end(), cmp); } else if (l[i] > h.front().first) { std::pop_heap(h.begin(), h.end(), cmp); h.back() = {l[i], int32_t(i)}; std::push_heap(h.begin(), h.end(), cmp); } }
    }
    if (o.presence != 0) for (auto& e : h) if (seen.count(e.second)) e.first -= o.presence;
    std::sort(h.begin(), h.end(), cmp);
    if (o.temperature <= 0) return {{h[0].second, 1.f}};
    if (o.top_k && h.size() > o.top_k) h.resize(o.top_k);
    double z = 0; std::vector<double> p; for (auto& e : h) { p.push_back(std::exp(double(e.first - h[0].first) / o.temperature)); z += p.back(); }
    double c = 0; size_t m = 0; for (; m < h.size(); m++) { if (m && (c / z >= o.top_p || p[m] < o.min_p * p[0])) break; c += p[m]; }
    for (size_t i = 0; i < m; i++) r.push_back({h[i].second, float(p[i] / c)});
    return r;
}
int32_t Sampler::pick(const float* l, uint32_t n) {
    const auto d = distribution(o_, l, n, seen_); int32_t t = d.back().first;
    if (d.size() > 1) { double u = std::uniform_real_distribution<double>(0, 1)(rng_); for (auto& e : d) { u -= e.second; if (u < 0) { t = e.first; break; } } } else t = d[0].first;
    if (o_.presence != 0) seen_.insert(t);
    return t;
}
}
