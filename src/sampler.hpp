// Token selection: temperature, top-k, top-p, min-p, presence penalty. temperature 0 = greedy.
#pragma once
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>
namespace rx {
struct SampleOpts { float temperature = 0, top_p = 1, min_p = 0, presence = 0; uint32_t top_k = 20; uint64_t seed = 0; };
class Sampler {
public:
    explicit Sampler(const SampleOpts& o) : o_(o), rng_(o.seed) {}
    // A single eligible token needs only the GPU winner. A presence penalty can
    // change that winner, so it still requires the scores on the host.
    bool needs_logits() const {
        return o_.presence != 0 || (o_.temperature > 0 && o_.top_k != 1 && o_.top_p > 0);
    }
    int32_t pick(const float* logits, uint32_t n);      // draws a token and remembers it for the presence penalty
    static std::vector<std::pair<int32_t, float>> distribution(const SampleOpts& o, const float* logits, uint32_t n, const std::unordered_set<int32_t>& seen);
private:
    SampleOpts o_; std::mt19937_64 rng_; std::unordered_set<int32_t> seen_;
};
}
