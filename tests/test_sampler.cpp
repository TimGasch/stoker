// Check the GPU-only sampling shortcut against the CPU distribution, including ties.
#include "sampler.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
using namespace rx;

int main() {
    std::mt19937 rng(123);
    for (uint32_t n : {1u, 7u, 32u, 33u, 257u, 151936u}) {
        std::vector<float> logits(n);
        for (auto& x : logits) x = float(rng() % 17);
        const auto best = std::max_element(logits.begin(), logits.end()) - logits.begin();
        for (float temp : {0.f, 0.8f}) for (float p : {0.f, 0.95f}) for (uint32_t k : {0u, 1u, 20u}) {
            SampleOpts opts;
            opts.temperature = temp;
            opts.top_p = p;
            opts.top_k = k;
            Sampler sampler(opts);
            const bool greedy = temp == 0 || p == 0 || k == 1;
            if (sampler.needs_logits() == greedy) return 1;
            if (greedy && sampler.pick(logits.data(), n) != best) return 2;
            opts.presence = 1.f;
            if (!Sampler(opts).needs_logits()) return 3;
        }
    }
    for (uint32_t n : {3u, 32u, 77u, 4097u, 151936u}) {
        std::vector<float> raw(n), adjusted(n);
        std::unordered_set<int32_t> seen;
        for (uint32_t i = 0; i < n; ++i) {
            raw[i] = float(rng() % 100) / 8;
            if (rng() % 3) seen.insert(int32_t(i));
            adjusted[i] = raw[i] - (seen.count(int32_t(i)) ? 1.5f : 0.f);
        }
        for (float temp : {0.f, 0.8f}) for (uint32_t k : {1u, 20u, 1024u}) {
            SampleOpts opts;
            opts.top_k = k; opts.temperature = temp; opts.top_p = 0.95f;
            const auto ref = Sampler::distribution(opts, adjusted.data(), n, {});
            opts.presence = 1.5f;
            if (ref != Sampler::distribution(opts, raw.data(), n, seen)) return 4;
        }
    }
    std::puts("sampler shortcuts and presence penalties passed");
}
