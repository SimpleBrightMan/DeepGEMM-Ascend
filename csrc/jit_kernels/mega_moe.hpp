#pragma once

#include <cstdlib>
#include <string_view>

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/timer/mega_moe_timer_v2.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

inline std::optional<torch::Tensor>& mega_moe_timer_v2_buffer() {
    static std::optional<torch::Tensor> buf = std::nullopt;
    return buf;
}

static void set_mega_moe_timer_v2_buffer(const std::optional<torch::Tensor>& buf) {
    if (buf.has_value()) {
        DJ_HOST_ASSERT(buf->scalar_type() == torch::kInt64 and buf->is_contiguous());
        DJ_HOST_ASSERT(buf->numel() >= static_cast<int64_t>(mega_moe::timer_v2::kTotalBufferInt64));
        DJ_HOST_ASSERT(buf->device().type() == c10::DeviceType::PrivateUse1);
    }
    mega_moe_timer_v2_buffer() = buf;
}

static int64_t get_mega_moe_timer_v2_buffer_size() {
    return static_cast<int64_t>(mega_moe::timer_v2::kTotalBufferInt64);
}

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
};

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
    const char* fp8_combine_env = std::getenv("DG_LL_FP8_COMBINE");
    const bool fp8_combine = is_low_latency and (args.rms_weight == nullptr) and
                             fp8_combine_env != nullptr and
                             !std::string_view(fp8_combine_env).empty() and
                             std::string_view(fp8_combine_env) != "0";
    const auto& timer_buf_opt = mega_moe_timer_v2_buffer();
    const bool enable_timer = timer_buf_opt.has_value();
    int64_t* timer_ptr = enable_timer ? timer_buf_opt->data_ptr<int64_t>() : nullptr;
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, fp8_combine, enable_timer);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, timer_ptr);
}

} // namespace deep_gemm
