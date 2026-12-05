#pragma once

#include <cstdlib>
#include <string_view>

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t* timer;
};

static uint32_t ll_first_gmm2_lookahead(uint32_t num_tokens) {
    const char* env = std::getenv("DG_LL_FIRST_GMM2_LOOKAHEAD");
    const std::string_view policy = env == nullptr ? "auto" : env;
    if (policy == "auto")
        return num_tokens == 256 ? 1u : 2u;
    DJ_HOST_ASSERT(policy == "1" or policy == "2", "DG_LL_FIRST_GMM2_LOOKAHEAD must be auto, 1 or 2");
    return policy == "1" ? 1u : 2u;
}

static bool ll_mxfp8_send_stagger(uint32_t num_tokens, uint32_t num_ranks, std::string_view combine_mode) {
    const char* env = std::getenv("DG_LL_MXFP8_SEND_STAGGER");
    const std::string_view policy = env == nullptr ? "auto" : env;
    DJ_HOST_ASSERT(policy == "auto" or policy == "0" or policy == "1",
                   "DG_LL_MXFP8_SEND_STAGGER must be auto, 0 or 1");
    return combine_mode == "mxfp8" and num_ranks > 1 and
        (policy == "1" or (policy == "auto" and num_ranks == 64 and num_tokens == 1024));
}

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const char* combine_format = "BFloat16";
    bool stagger_send = false;
    bool tile_quant = false;
    if (is_low_latency) {
        const char* choice = std::getenv("DG_MEGA_MOE_LL_COMBINE");
        const std::string_view mode = choice == nullptr ? "mxfp8" : choice;
        stagger_send = ll_mxfp8_send_stagger(args.num_tokens, config.num_ranks, mode);
        if (mode == "mxfp8") {
            const char* optimize = std::getenv("DG_LL_FP8_COMBINE");
            const bool optimized = optimize != nullptr and std::string_view(optimize) == "1";
            combine_format = optimized ? "MxFp8Optimized" : "MxFp8";
            tile_quant = optimized and mega_moe::layout::tile_combine_shape(args.num_tokens, config.hidden);
        }
        else if (mode == "half_bf16")
            combine_format = "HalfBFloat16";
        else
            DJ_HOST_ASSERT(mode == "bf16", "DG_MEGA_MOE_LL_COMBINE must be mxfp8, bf16 or half_bf16");
    }
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::mega_moe::layout::CombineWireFormat::{}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, combine_format, args.timer != nullptr,
        is_low_latency ? ll_first_gmm2_lookahead(args.num_tokens) : 2u, stagger_send, tile_quant);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    const char* vector_timer = std::getenv("DG_LL_COMBINE_PROFILE_SYNC");
    const uint32_t trace_vector_completion =
        args.timer != nullptr and vector_timer != nullptr and std::string_view(vector_timer) == "1";
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, trace_vector_completion);
}

} // namespace deep_gemm
