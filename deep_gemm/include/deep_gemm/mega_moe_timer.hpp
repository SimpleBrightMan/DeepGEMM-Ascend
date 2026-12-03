#pragma once

#include <deep_gemm/ascend.hpp>

namespace deep_gemm::mega_moe::timer {

// Per-token arrival timer layout in GM (uint64_t words):
//   [0 .. kNumAIVs - 1]                         : kernel entry cycle per AIV
//   [kNumAIVs .. 2 * kNumAIVs - 1]              : kernel exit cycle per AIV
//   [2 * kNumAIVs + (tok * kStride + slot) * 2] : {cycle, meta}
//     where kStride = kNumTopk + 2:
//       slot 0 .. kNumTopk - 1 : routed top-k arrival
//       slot kNumTopk          : shared expert arrival
//       slot kNumTopk + 1      : all top-k (+ shared) ready
//     meta = (uint64_t(aiv_idx) << 32) | (uint64_t(dst_rank) << 16) | uint64_t(slot)

template <uint32_t kNumTopk>
__aicore__ __forceinline__ constexpr uint64_t get_timer_num_words(uint32_t num_tokens) {
    constexpr uint32_t kStride = kNumTopk + 2;
    return 2ull * kNumAIVs + static_cast<uint64_t>(num_tokens) * kStride * 2ull;
}

template <bool kEnableTimer>
__aicore__ __forceinline__ void record_aiv_start(__gm__ uint64_t* timer_buf, uint32_t aiv_idx) {
    if constexpr (kEnableTimer) {
        if (timer_buf != nullptr)
            asc_store_dev(timer_buf + aiv_idx, static_cast<uint64_t>(asc_get_system_cycle()));
    }
}

template <bool kEnableTimer>
__aicore__ __forceinline__ void record_aiv_end(__gm__ uint64_t* timer_buf, uint32_t aiv_idx) {
    if constexpr (kEnableTimer) {
        if (timer_buf != nullptr)
            asc_store_dev(timer_buf + kNumAIVs + aiv_idx, static_cast<uint64_t>(asc_get_system_cycle()));
    }
}

template <bool kEnableTimer, uint32_t kNumTopk>
__aicore__ __forceinline__ void record_token_arrival(
    __gm__ uint64_t* timer_buf,
    uint32_t token_idx,
    uint32_t slot,
    uint32_t aiv_idx,
    uint32_t dst_rank
) {
    if constexpr (kEnableTimer) {
        if (timer_buf == nullptr)
            return;
        constexpr uint32_t kStride = kNumTopk + 2;
        const uint64_t base = 2ull * kNumAIVs + (static_cast<uint64_t>(token_idx) * kStride + slot) * 2ull;
        if (asc_load_dev(timer_buf + base) == 0) {
            const uint64_t cyc = static_cast<uint64_t>(asc_get_system_cycle());
            const uint64_t meta = (static_cast<uint64_t>(aiv_idx) << 32) |
                                  (static_cast<uint64_t>(dst_rank & 0xffffu) << 16) |
                                  static_cast<uint64_t>(slot & 0xffffu);
            asc_store_dev(timer_buf + base, cyc);
            asc_store_dev(timer_buf + base + 1, meta);
        }
    }
}

} // namespace deep_gemm::mega_moe::timer
