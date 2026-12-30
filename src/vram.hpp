#pragma once
#include <algorithm>
#include <cmath>

namespace rx {
// Preserve each model's desktop and driver allowance from the 16 GiB reference card.
// Vulkan reports remaining bytes, whereas the process target includes existing buffers.
inline double expert_budget(double capacity, double remaining, double allocated,
                            double reference_gb, double requested_gb, double expert_limit_gb) {
    constexpr double gb = 1e9;
    constexpr double reference = double(16ull << 30);
    // Smaller cards scale the desktop allowance proportionally. Larger cards
    // keep the reference allowance and can spend the extra bytes on experts.
    const double scale = std::clamp(capacity / reference, 0.0, 1.0);
    const double extra = std::max(0.0, capacity - reference);
    double target = reference_gb * gb * scale + extra;
    if (std::isfinite(requested_gb) && requested_gb > 0)
        target = std::min(requested_gb * gb, 12.2 * gb * scale + extra);
    double room = std::min(remaining - 1.6 * gb, target - allocated);
    if (expert_limit_gb > 0) room = std::min(room, expert_limit_gb * gb);
    return std::max(0.0, room);
}
} // namespace rx
