#pragma once

#include <cstdint>
#ifdef __CCE__
#include <deep_gemm/ascend.hpp>
#endif

namespace deep_gemm::mega_moe::timer_v2 {

enum FixedTiming : uint32_t {
    KERNEL_TIMING = 0,
    AIV_METADATA,
    AIV_COMBINE_REDUCE,
    AIV_COMBINE_PUSH_SYNC,
    AIV_FINAL_PEER_WAIT,
    FIXED_TIMING_COUNT
};

enum DynamicTimingType : uint32_t {
    AIV_DISPATCH_PULL = 0,
    AIV_SWIGLU_QUANT,
    AIV_COMBINE_PUSH_LOAD,
    AIV_COMBINE_QUANT,
    AIV_COMBINE_PUSH_SEND,
    AIV_REDUCE_LOAD,
    AIV_REDUCE_COMPUTE,
    AIV_REDUCE_STORE,
    AIC_SHARED_GMM1,
    AIC_SHARED_GMM2,
    AIC_ROUTED_GMM1,
    AIC_ROUTED_GMM2,
    DYNAMIC_TYPE_COUNT
};

// Mirrors lueelu/DeepEP ascend_timer_v2.hpp: 96 logical lanes = 32 groups x [AIC, AIV0, AIV1]
inline constexpr uint32_t kNumCores = 96;
inline constexpr uint32_t kMaxDynamicIter = 512;
inline constexpr uint32_t kItemsPerCore = FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT * kMaxDynamicIter;
inline constexpr uint32_t kCountersPerCore = kItemsPerCore * 2;
inline constexpr uint32_t kCountersPerCoreAlign = (kCountersPerCore + 15) / 16 * 16;
inline constexpr uint32_t kTotalCounters = kCountersPerCoreAlign * kNumCores;
inline constexpr uint32_t kDynamicIterPerCoreAlign = (DYNAMIC_TYPE_COUNT + 15) / 16 * 16;
inline constexpr uint32_t kTotalBufferInt64 = kTotalCounters + kDynamicIterPerCoreAlign * kNumCores;

#ifdef __CCE__
template <bool kEnableTimer>
class MegaMoETimerV2 {
public:
    __aicore__ inline void init(__gm__ int64_t* buf, uint32_t core_idx, uint32_t lane) {
        if constexpr (kEnableTimer) {
            buf_ = buf;
            core_id_ = core_idx * 3u + lane;  // lane: 0=AIC, 1=AIV0, 2=AIV1
            for (uint32_t t = 0; t < DYNAMIC_TYPE_COUNT; ++ t)
                counts_[t] = 0;
        }
    }

    __aicore__ inline void start_fixed(FixedTiming t) {
        if constexpr (kEnableTimer) {
            if (buf_ == nullptr or core_id_ >= kNumCores)
                return;
            const uint32_t idx = core_id_ * kCountersPerCoreAlign + static_cast<uint32_t>(t) * 2u;
            asc_store_dev(buf_ + idx, static_cast<int64_t>(asc_get_system_cycle()));
        }
    }

    __aicore__ inline void end_fixed(FixedTiming t) {
        if constexpr (kEnableTimer) {
            if (buf_ == nullptr or core_id_ >= kNumCores)
                return;
            const uint32_t idx = core_id_ * kCountersPerCoreAlign + static_cast<uint32_t>(t) * 2u + 1u;
            asc_store_dev(buf_ + idx, static_cast<int64_t>(asc_get_system_cycle()));
        }
    }

    __aicore__ inline uint32_t begin_dyn(DynamicTimingType t) {
        if constexpr (kEnableTimer) {
            if (buf_ == nullptr or core_id_ >= kNumCores)
                return kMaxDynamicIter;
            const uint32_t ti = static_cast<uint32_t>(t);
            const uint32_t slot = counts_[ti]++;
            if (slot < kMaxDynamicIter) {
                const uint32_t item = FIXED_TIMING_COUNT + ti * kMaxDynamicIter + slot;
                const uint32_t idx = core_id_ * kCountersPerCoreAlign + item * 2u;
                asc_store_dev(buf_ + idx, static_cast<int64_t>(asc_get_system_cycle()));
            }
            return slot;
        }
        return 0;
    }

    __aicore__ inline void end_dyn(DynamicTimingType t, uint32_t slot) {
        if constexpr (kEnableTimer) {
            if (buf_ == nullptr or core_id_ >= kNumCores or slot >= kMaxDynamicIter)
                return;
            const uint32_t ti = static_cast<uint32_t>(t);
            const uint32_t item = FIXED_TIMING_COUNT + ti * kMaxDynamicIter + slot;
            const uint32_t idx = core_id_ * kCountersPerCoreAlign + item * 2u + 1u;
            asc_store_dev(buf_ + idx, static_cast<int64_t>(asc_get_system_cycle()));
        }
    }

    __aicore__ inline void flush() {
        if constexpr (kEnableTimer) {
            if (buf_ == nullptr or core_id_ >= kNumCores)
                return;
            const uint32_t base = kTotalCounters + core_id_ * kDynamicIterPerCoreAlign;
            for (uint32_t t = 0; t < DYNAMIC_TYPE_COUNT; ++ t)
                asc_store_dev(buf_ + base + t, static_cast<int64_t>(counts_[t]));
            asc_sync_data_barrier(DSB_DDR);
        }
    }

private:
    __gm__ int64_t* buf_ = nullptr;
    uint32_t core_id_ = kNumCores;
    uint32_t counts_[kEnableTimer ? DYNAMIC_TYPE_COUNT : 1]{};
};
#endif

} // namespace deep_gemm::mega_moe::timer_v2
