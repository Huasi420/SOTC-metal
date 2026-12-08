// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <string_view>
#include "common/types.h"

namespace SotcLod {

constexpr u32 BankCount = 256;
using Report = std::array<u64, BankCount>;
inline std::array<std::atomic<u32>, BankCount> uses{};

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SOTC_NATIVE_LOD_STATS");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

inline void Mark(u32 bank) {
    uses[bank].fetch_add(1, std::memory_order_relaxed);
}

inline u32 Collect(Report& report) {
    // Match the existing runtime's bind-count fallback. Per-sample GPU LOD feedback is separate.
    constexpr u64 sampled_mip = 2;
    constexpr u64 unused_mip = 15;
    u32 sampled = 0;
    for (u32 i = 0; i < BankCount; ++i) {
        const u64 count = uses[i].exchange(0, std::memory_order_relaxed);
        const u64 priority = std::min<u64>(count * 256, 0xffffff);
        report[i] = ((count ? sampled_mip : unused_mip) << 56) | (priority << 32);
        sampled += count != 0;
    }
    return sampled;
}

} // namespace SotcLod
