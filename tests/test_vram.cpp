#include "vram.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using rx::expert_budget;
    constexpr double card = double(16ull << 30), extra = double(8ull << 30);
    for (double base : {11.2, 11.6, 11.8}) {
        assert(expert_budget(card, 14e9, 3e9, base, 0, 0) == base * 1e9 - 3e9);
        assert(expert_budget(card + extra, 22e9, 3e9, base, 0, 0) == base * 1e9 + extra - 3e9);
    }
    assert(expert_budget(card, 15e9, 3e9, 11.6, 99, 0) == 9.2e9);
    assert(expert_budget(card + extra, 22e9, 3e9, 11.6, 19, 0) == 16e9);
    assert(expert_budget(card + extra, 22e9, 3e9, 11.6, 99, 0) == 9.2e9 + extra);
    assert(expert_budget(card + extra, 7e9, 3e9, 11.6, 0, 0) == 5.4e9);
    assert(expert_budget(card + extra, 22e9, 3e9, 11.6, 0, 4) == 4e9);
    assert(expert_budget(card, 1e9, 3e9, 11.6, 0, 0) == 0);
    for (int gib : {4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48}) {
        const double capacity = double(gib) * (1ull << 30);
        const double target = expert_budget(capacity, capacity, 0, 11.6, 0, 0);
        const double expected = gib <= 16 ? 11.6e9 * gib / 16 : 11.6e9 + capacity - card;
        assert(target == std::min(expected, capacity - 1.6e9));
        assert(expert_budget(capacity, capacity - target - 1, target + 1, 11.6, 0, 0) == 0);
        assert(expert_budget(capacity, 2e9, 0, 11.6, 0, 0) == 0.4e9);
    }
    assert(expert_budget(card / 2, 3e9, 4e9, 11.6, 0, 0) == 1.4e9);
    assert(expert_budget(card / 2, 8e9, 0, 11.6, 90, 0) == 6.1e9);
    std::puts("VRAM budget tests passed");
}
