#pragma once

#include <deep_gemm/mega_moe.hpp>

namespace deep_gemm::mega_moe {

// Local-GM replay of the EP64 LL sender at H=5120. All input rows are ready.
// kWideUB appends whole slots from the retired dispatch/SwiGLU region.
template <uint32_t kAlgorithm, bool kSwapRows, bool kWideUB, bool kCopyOnly>
__global__ __mix__(1, 2) void aiv1_mxfp8_quant_bench(__gm__ bfloat16_t* input, __gm__ uint8_t* output,
                                                    uint32_t rows, uint32_t output_stride) {
    constexpr uint32_t hidden = 5120, ranks = 64;
    constexpr uint32_t payload = layout::combine_mxfp8_row_bytes(hidden);
    // Match aiv1_epilogue_comm's fixed regions, even though the replay does not use them.
    constexpr ub_ptr<bfloat16_t> accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> weights(1, STORE_BLOCK_M, accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> output_sf(2, STORE_BLOCK_M, weights.offset(1));
    constexpr ub_ptr<float8_e4m3_t> pull(1, hidden, output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<uint8_t> pull_sf(1, aligned(hidden / layout::kCombineMxGroup, kDataBlockBytes), pull.offset(kNumPullStages));
    constexpr ub_ptr<int64_t> offsets(1, ranks, aligned(pull_sf.offset(kNumPullStages), kDataBlockBytes));
    constexpr ub_ptr<uint32_t> delta(1, kDataBlockBytes / sizeof(uint32_t), aligned(offsets.offset(1), kDataBlockBytes));
    constexpr ub_ptr<bfloat16_t> push(1, hidden, delta.offset(1));
    constexpr ub_ptr<uint8_t> scratch(1, layout::kCombineScaleScratchBytes, kCombineScaleScratchAddr);
    constexpr ub_ptr<bfloat16_t> low(1, hidden);
    constexpr uint32_t mixed_stages = (scratch.addr - push.addr) / push.size_per_stage();
    constexpr uint32_t extra_stages = offsets.addr / low.size_per_stage();
    constexpr uint32_t stages = mixed_stages + (kWideUB ? extra_stages : 0);
    static_assert(push.addr == 148992 && mixed_stages == 11 && extra_stages == 14 && stages <= kNumPushStages && payload == 5280);

    asc_init();
    if ASCEND_IS_AIC {
        wait_intra_block<PIPE_S, 0>(IntraBlockEvent<0>{0});
        wait_intra_block<PIPE_S, 1>(IntraBlockEvent<1>{0});
        return;
    }
    const uint32_t sub = asc_get_sub_block_id();
    if (sub == 1) {
        uint32_t row = static_cast<uint32_t>(block_idx);
        uint32_t stage = 0;
        while (row < rows) {
            const auto slot = kWideUB && stage >= mixed_stages ? low[stage - mixed_stages] : push[stage];
            auto bf16 = slot.ptr();
            auto packed = slot.template ptr<uint8_t>();
            asc_lock(PIPE_MTE2, stage);
            copy_gm_to_ub(bf16, input + static_cast<uint64_t>(row) * hidden, 1, hidden,
                          hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage);
            if constexpr (!kCopyOnly) {
                asc_lock(PIPE_V, stage);
                if constexpr (kAlgorithm <= 1)
                    vf_quantize_combine_row<hidden, true, kAlgorithm == 1>(bf16, packed, scratch.ptr());
                else
                    vf_quantize_staged<kAlgorithm >= 3, kAlgorithm != 4>(bf16, packed, scratch.ptr());
                asc_unlock(PIPE_V, stage);
            }
            asc_lock(PIPE_MTE3, stage);
            copy_ub_to_gm(output + static_cast<uint64_t>(row) * output_stride, packed, 1, payload,
                          payload, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage);
            if (++stage == stages) stage = 0;
            row += kNumAICores;
            if constexpr (kSwapRows) row ^= kNumAICores / 2;
        }
    }
    // Include the final store in the mixed kernel's device completion time.
    set_intra_block(PIPE_MTE3, sub, 0);
}

} // namespace deep_gemm::mega_moe
