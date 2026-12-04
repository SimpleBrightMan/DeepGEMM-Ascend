#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Expand FP4 to FP8 divided by 64, preserving element order; weight SFs compensate with +6
template <uint32_t kNumElements>
__simd_vf__ inline void vf_cast_fp4_to_fp8_scaled(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kNumPackedBytesPerVector = sizeof(vector_int8_t) / 2;
    constexpr uint32_t kNumVectors = 8;
    static_assert(kNumElements / 2 % (kNumVectors * kNumPackedBytesPerVector) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t shift_right, shift_left, fp8_mask;
    asc_duplicate_scalar(shift_right, static_cast<int8_t>(2));
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift_left), uint16_t{4});  // Alternating byte shifts: 4, 0
    asc_duplicate_scalar(fp8_mask, static_cast<int8_t>(0x9c));  // Sign and shifted FP4 payload

    auto src_ptr = reinterpret_cast<__ubuf__ int8_t*>(src);
    auto dst_ptr = dst;

    for (uint32_t packed_byte_idx = 0; packed_byte_idx < kNumElements / 2; packed_byte_idx += kNumVectors * kNumPackedBytesPerVector) {
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
            vector_int8_t value;
            asc_loadalign_upsample_postupdate(value, src_ptr, kNumPackedBytesPerVector);
            asc_shiftleft(value, value, shift_left, mask);
            asc_shiftright(value, value, shift_right, mask);
            asc_and(value, value, fp8_mask, mask);
            asc_storealign_postupdate(dst_ptr, reinterpret_cast<vector_uint8_t&>(value), sizeof(vector_uint8_t), mask);
        }
    }
}

// Linear1 epilogue: SwiGLU and FP8 quantization
template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M>
__simd_vf__ inline void vf_swiglu_quant(__ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
                                        __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
                                        uint32_t valid_m, float activation_clamp) {
    constexpr uint32_t kNumRowsPerIteration = 2;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR;
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;
    static_assert(layout::BLOCK_N == 256);

    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        // Load gate/up as FP32
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
            asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                      reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
        }

        // Load route weights; odd tails use the allocated padding row
        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(route_weight[0], route_weights, 1);
            asc_loadalign_brc_postupdate(route_weight[1], route_weights, 1);
        }

        // Clamp gate above and up on both sides
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
            asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
            asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
            asc_exp_sub(value[pair_idx], reinterpret_cast<vector_float&>(zero_bf16), gate[pair_idx], pair_mask_b32);
        }

        // SwiGLU: gate * up / (1 + exp(-gate))
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight)
                asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
        }

        // Reduce amax for both 32-channel groups in each SF pair
        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;
            vector_uint32_t bits[2];
            asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair_idx], pair_mask_b32);
            asc_reduce_max(bits[1], bits[0], high_group_mask_b32);
            asc_reduce_max(bits[0], bits[0], group_mask_b32);
            asc_duplicate(bits[0], bits[0], pair_mask_b32);
            asc_duplicate(bits[1], bits[1], pair_mask_b32);

            // Round max(amax, 1e-4) / 448 up to a power of two
            asc_select(bits[0], bits[0], bits[1], group_mask_b32);
            asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pair_mask_b32);  // FP32 bits of 1e-4
            asc_add_scalar(bits[0], bits[0], 0x001fffffu, pair_mask_b32);  // Carry when significand > 1.75
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits[0]),
                           reinterpret_cast<vector_int32_t&>(bits[0]), -0x04000000, pair_mask_b32);  // Subtract 8 from exponent
            asc_min_scalar(bits[0], bits[0], 0x7f000000u, pair_mask_b32);
            vector_uint32_t inv_scale_bits;
            asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

            // Store FP8 and UE8M0 scales
            vector_fp8_e4m3fn_t value_fp8;
            asc_float2e4m3_rn_sat(value_fp8, value[pair_idx], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                        reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
            output_ptr += MX_SF_DIVISOR;

            // Pack both group scales into int16 entries indexed by SF pair and row
            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + sf_pair_idx * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx + m_offset);
        }
    }
}

template <typename rmsnorm_type>
__simd_callee__ inline void load_as_float(vector_float& value, __ubuf__ rmsnorm_type* ptr) {
    static_assert(std::is_same_v<rmsnorm_type, float> or std::is_same_v<rmsnorm_type, bfloat16_t>);
    if constexpr (std::is_same_v<rmsnorm_type, float>)
        asc_loadalign(value, ptr);
    else {
        asc_loadalign_unpack(reinterpret_cast<vector_bfloat16_t&>(value), ptr);
        asc_bfloat162float(value, reinterpret_cast<vector_bfloat16_t&>(value), asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    }
}

// Combine BF16 inputs in their fixed route order; input stride is num_channels
template <bool kRMSNorm, typename rmsnorm_type>
__simd_vf__ inline void vf_combine_reduce(__ubuf__ bfloat16_t* inputs, __ubuf__ rmsnorm_type* output,
                                          uint32_t num_inputs, uint32_t num_channels, __ubuf__ float* row_square_sum, bool is_first_chunk) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = output;

    vector_float square_sum;
    if constexpr (kRMSNorm) {
        if (is_first_chunk)
            asc_duplicate_scalar(square_sum, 0.0f);
        else
            asc_loadalign(square_sum, row_square_sum);
    }

    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++ input_idx) {
            vector_bfloat16_t value;
            vector_float value0, value1;
            asc_loadalign_postupdate(value, input_ptr, num_channels);

            // Widen BF16 exactly with zero low bits
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0), reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }

        // Store output; RMS uses the rounded BF16 values
        if constexpr (std::is_same_v<rmsnorm_type, bfloat16_t>) {
            vector_bfloat16_t output0, output1;
            asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            if constexpr (kRMSNorm) {
                asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
            }
        } else {
            asc_storealign_postupdate(output_ptr, sum0, kNumChannelsPerVector / 2, mask_b32);
            asc_storealign_postupdate(output_ptr, sum1, kNumChannelsPerVector / 2, mask_b32);
        }

        // Accumulate square sums in ascending 64-channel order
        if constexpr (kRMSNorm) {
            asc_mul(sum0, sum0, sum0, mask_b32);
            asc_add(square_sum, square_sum, sum0, mask_b32);
            asc_mul(sum1, sum1, sum1, mask_b32);
            asc_add(square_sum, square_sum, sum1, mask_b32);
        }
    }
    if constexpr (kRMSNorm)
        asc_storealign(row_square_sum, square_sum, mask_b32);
}

// Quantize one BF16 row [kHidden] in-place into packed MXFP8: [FP8_E4M3FN: kHidden B][UE8M0 scale: kHidden/32 B]
// Matches ops-transformer MegaMoE combine_quant_mode=4 (MXFP8 E4M3, group size = 32, E8M0 scale).
// Processes 128 BF16 elements per iteration via 256B asc_loadalign + asc_intlv for 2x ILP.
template <uint32_t kHidden>
__simd_vf__ inline void vf_bf16_to_mxfp8(__ubuf__ bfloat16_t* buf, __ubuf__ uint8_t* sf_tmp) {
    static_assert(kHidden % (2 * MX_SF_DIVISOR) == 0, "MXFP8 combine requires kHidden divisible by 128");
    constexpr uint32_t kScaleGroupSize = MX_SF_DIVISOR / 2;  // 32
    const auto group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const auto pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), kScaleGroupSize, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);  // (2 * 127) << 23

    auto src_ptr = buf;
    auto out_fp8 = reinterpret_cast<__ubuf__ uint8_t*>(buf);
    auto sf_out = reinterpret_cast<__ubuf__ int16_t*>(sf_tmp);
    for (uint32_t ch = 0; ch < kHidden; ch += 2 * MX_SF_DIVISOR) {
        vector_bfloat16_t bf16_vec;
        asc_loadalign_postupdate(bf16_vec, src_ptr, 2 * MX_SF_DIVISOR);
        vector_float val[2];
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(val[0]),
                  reinterpret_cast<vector_bfloat16_t&>(val[1]), zero_bf16, bf16_vec);

        #pragma unroll
        for (uint32_t p = 0; p < 2; ++ p) {
            vector_uint32_t bits0, bits1;
            asc_abs(reinterpret_cast<vector_float&>(bits0), val[p], pair_mask_b32);
            asc_reduce_max(bits1, bits0, high_group_mask_b32);
            asc_reduce_max(bits0, bits0, group_mask_b32);
            asc_duplicate(bits0, bits0, pair_mask_b32);
            asc_duplicate(bits1, bits1, pair_mask_b32);
            asc_select(bits0, bits0, bits1, group_mask_b32);

            // Round max(amax, 1e-4) / 448 up to power-of-two E8M0 scale
            asc_max_scalar(bits0, bits0, 0x38d1b717u, pair_mask_b32);
            asc_add_scalar(bits0, bits0, 0x001fffffu, pair_mask_b32);
            asc_and(bits0, bits0, exponent_mask, pair_mask_b32);
            asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits0),
                           reinterpret_cast<vector_int32_t&>(bits0), -0x04000000, pair_mask_b32);
            asc_min_scalar(bits0, bits0, 0x7f000000u, pair_mask_b32);

            vector_uint32_t inv_scale_bits;
            asc_sub(inv_scale_bits, inv_scale_bias, bits0, pair_mask_b32);
            asc_mul(val[p], val[p], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

            vector_fp8_e4m3fn_t val_fp8;
            asc_float2e4m3_rn_sat(val_fp8, val[p], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_fp8 + ch + p * MX_SF_DIVISOR),
                                        reinterpret_cast<vector_uint32_t&>(val_fp8), pair_mask_b32);

            asc_shiftright_scalar(bits0, bits0, 23, pair_mask_b32);
            asc_gather(bits1, bits0, high_group_idx);
            vector_uint8_t packed_sf, unused_sf;
            asc_intlv(packed_sf, unused_sf, reinterpret_cast<vector_uint8_t&>(bits0),
                      reinterpret_cast<vector_uint8_t&>(bits1));
            asc_storealign_1st(sf_out, reinterpret_cast<vector_int16_t&>(packed_sf), ch / MX_SF_DIVISOR + p);
        }
    }

    // Append UE8M0 scales right after FP8 payload (buffer has kHidden spare bytes)
    asc_mem_bar(VST_VLD);
    constexpr uint32_t kScaleBytes = kHidden / kScaleGroupSize;
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    for (uint32_t off = 0; off < kScaleBytes; off += sizeof(vector_uint8_t)) {
        vector_uint8_t sf_vec;
        asc_loadalign(sf_vec, sf_tmp + off);
        asc_storealign(out_fp8 + kHidden + off, sf_vec, mask_b8);
    }
}

// Dequantize routed MXFP8 inputs (+ optional BF16 shared expert) and accumulate in FP32.
// Keeps FP32 accumulators in vector registers (zero FP32 UB round-trips), unrolls 2x64 channels
// per iteration to share each UE8M0 scale load/shift across 128 elements, and iterates backwards
// with row-0 scales backed up to row0_sf_tmp so in-place output==inputs is hazard-free.
template <bool kRMSNorm, bool kHasSharedExperts, uint32_t kHidden, typename rmsnorm_type>
__simd_vf__ inline void vf_combine_reduce_mxfp8(__ubuf__ bfloat16_t* inputs, __ubuf__ rmsnorm_type* output,
                                                uint32_t num_inputs, __ubuf__ float* row_square_sum,
                                                __ubuf__ uint8_t* row0_sf_tmp) {
    static_assert(kHidden % (2 * MX_SF_DIVISOR) == 0, "MXFP8 combine requires kHidden divisible by 128");
    constexpr uint32_t kScaleGroupSize = MX_SF_DIVISOR / 2;  // 32
    constexpr uint32_t kNumScales = kHidden / kScaleGroupSize;
    constexpr uint32_t kScalesPerVec = sizeof(vector_float) / sizeof(float);  // 64
    constexpr uint32_t kScaleBatches = ceil_div(kNumScales, kScalesPerVec);
    constexpr uint32_t kElemsPerBatch = kScalesPerVec * kScaleGroupSize;  // 2048

    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_VL64);
    const uint32_t num_routed = kHasSharedExperts ? num_inputs - 1 : num_inputs;

    // Back up row-0 UE8M0 scales before backwards in-place writes overwrite [kHidden .. kHidden + kNumScales)
    if (num_routed > 0) {
        auto row0_sf_src = reinterpret_cast<__ubuf__ uint8_t*>(inputs) + kHidden;
        for (uint32_t off = 0; off < kNumScales; off += sizeof(vector_uint8_t)) {
            vector_uint8_t sf_vec;
            asc_loadalign(sf_vec, row0_sf_src + off);
            asc_storealign(row0_sf_tmp + off, sf_vec, mask_b8);
        }
        asc_mem_bar(VST_VLD);
    }

    // group_idx: [0..0 (x32), 1..1 (x32)]
    vector_int32_t arange_b32;
    vector_uint32_t group_idx;
    asc_arange(arange_b32, 0);
    asc_shiftright_scalar(group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), int16_t{5}, mask_b32);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);

    vector_float square_sum;
    if constexpr (kRMSNorm)
        asc_duplicate_scalar(square_sum, 0.0f);

    for (int32_t b = static_cast<int32_t>(kScaleBatches) - 1; b >= 0; -- b) {
        const uint32_t ch_begin = static_cast<uint32_t>(b) * kElemsPerBatch;
        const uint32_t ch_end = ch_begin + kElemsPerBatch < kHidden ? ch_begin + kElemsPerBatch : kHidden;
        const uint32_t sf_batch_off = static_cast<uint32_t>(b) * kScalesPerVec;
        for (int32_t ch_i = static_cast<int32_t>(ch_end) - static_cast<int32_t>(2 * MX_SF_DIVISOR);
             ch_i >= static_cast<int32_t>(ch_begin); ch_i -= static_cast<int32_t>(2 * MX_SF_DIVISOR)) {
            const uint32_t ch0 = static_cast<uint32_t>(ch_i);
            const uint32_t ch1 = ch0 + MX_SF_DIVISOR;
            const uint32_t sf_off0 = (ch0 - ch_begin) / kScaleGroupSize;
            vector_uint32_t scale_idx0, scale_idx1;
            asc_add_scalar(scale_idx0, group_idx, sf_off0, mask_b32);
            asc_add_scalar(scale_idx1, group_idx, sf_off0 + 2u, mask_b32);

            vector_float sum0, sum1;
            asc_duplicate_scalar(sum0, 0.0f);
            asc_duplicate_scalar(sum1, 0.0f);
            for (uint32_t input_idx = 0; input_idx < num_routed; ++ input_idx) {
                auto row_bytes = reinterpret_cast<__ubuf__ uint8_t*>(inputs + input_idx * kHidden);
                auto sf_ptr = (input_idx == 0 ? row0_sf_tmp : (row_bytes + kHidden)) + sf_batch_off;
                vector_uint8_t raw_sf;
                vector_uint32_t sf_bits;
                asc_loadalign_unpack4(raw_sf, sf_ptr);
                asc_shiftleft_scalar(sf_bits, reinterpret_cast<vector_uint32_t&>(raw_sf), int16_t{23}, mask_b32);

                vector_fp8_e4m3fn_t fp8_0, fp8_1;
                vector_float val0, val1, sc0, sc1;
                asc_loadalign_unpack4(fp8_0, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(row_bytes + ch0));
                asc_loadalign_unpack4(fp8_1, reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(row_bytes + ch1));
                asc_e4m32float(val0, fp8_0, mask_b32, ASC_DISPERSE_FIRST_QUARTER);
                asc_e4m32float(val1, fp8_1, mask_b32, ASC_DISPERSE_FIRST_QUARTER);
                asc_gather(reinterpret_cast<vector_uint32_t&>(sc0), sf_bits, scale_idx0);
                asc_gather(reinterpret_cast<vector_uint32_t&>(sc1), sf_bits, scale_idx1);
                asc_mul(val0, val0, sc0, mask_b32);
                asc_mul(val1, val1, sc1, mask_b32);
                asc_add(sum0, sum0, val0, mask_b32);
                asc_add(sum1, sum1, val1, mask_b32);
            }
            if constexpr (kHasSharedExperts) {
                vector_bfloat16_t shared_bf16;
                vector_float shared0, shared1;
                asc_loadalign(shared_bf16, inputs + num_routed * kHidden + ch0);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(shared0),
                          reinterpret_cast<vector_bfloat16_t&>(shared1), zero_bf16, shared_bf16);
                asc_add(sum0, sum0, shared0, mask_b32);
                asc_add(sum1, sum1, shared1, mask_b32);
            }

            if constexpr (std::is_same_v<rmsnorm_type, bfloat16_t>) {
                vector_bfloat16_t out0, out1;
                asc_float2bfloat16_rn(out0, sum0, mask_b32, ASC_POSITION_EVEN);
                asc_float2bfloat16_rn(out1, sum1, mask_b32, ASC_POSITION_EVEN);
                asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output + ch1), reinterpret_cast<vector_float&>(out1), mask_b32);
                asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output + ch0), reinterpret_cast<vector_float&>(out0), mask_b32);
                if constexpr (kRMSNorm) {
                    asc_bfloat162float(sum0, out0, mask_b16, ASC_POSITION_EVEN);
                    asc_bfloat162float(sum1, out1, mask_b16, ASC_POSITION_EVEN);
                }
            } else {
                asc_storealign(output + ch1, sum1, mask_b32);
                asc_storealign(output + ch0, sum0, mask_b32);
            }
            if constexpr (kRMSNorm) {
                asc_mul(sum0, sum0, sum0, mask_b32);
                asc_add(square_sum, square_sum, sum0, mask_b32);
                asc_mul(sum1, sum1, sum1, mask_b32);
                asc_add(square_sum, square_sum, sum1, mask_b32);
            }
        }
    }
    if constexpr (kRMSNorm)
        asc_storealign(row_square_sum, square_sum, mask_b32);
}

// Normalize the combined output in FP32.
template <uint32_t kHidden, typename rmsnorm_type>
__simd_vf__ inline void vf_rms_norm(__ubuf__ rmsnorm_type* row, __ubuf__ rmsnorm_type* weight,
                                    float rms_eps, __ubuf__ float* row_square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_float) / sizeof(float);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv_rms, value, weight_value, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t channel_idx = 0; channel_idx < kHidden; channel_idx += kNumChannelsPerVector) {
        load_as_float(value, row + channel_idx);
        load_as_float(weight_value, weight + channel_idx);
        asc_mul(value, value, inv_rms, mask_b32);
        asc_mul(value, value, weight_value, mask_b32);
        if constexpr (std::is_same_v<rmsnorm_type, float>) {
            asc_storealign(row + channel_idx, value, mask_b32);
        } else {
            vector_bfloat16_t packed;
            asc_float2bfloat16_rn(packed, value, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx), reinterpret_cast<vector_float&>(packed), mask_b32);
        }
    }
}

} // namespace deep_gemm::mega_moe
