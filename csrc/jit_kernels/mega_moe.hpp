#pragma once

#include <cstdlib>
#include <string>
#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoETokenTimerState {
    torch::Tensor buffer;
    uint32_t num_tokens = 0;
    uint32_t num_topk = 0;
    uint32_t num_shared_experts = 0;
    uint32_t num_aivs = 0;
    uint32_t rank_idx = 0;
    bool is_low_latency = false;

    static MegaMoETokenTimerState& instance() {
        static MegaMoETokenTimerState state;
        return state;
    }
};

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
    const char* timer_env = std::getenv("DG_MEGA_MOE_TIMER");
    const bool enable_timer = timer_env != nullptr and std::string(timer_env) != "0" and not std::string(timer_env).empty();
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, enable_timer);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    uint64_t* timer_ptr = nullptr;
    if (enable_timer) {
        auto& st = MegaMoETokenTimerState::instance();
        const uint32_t num_aivs = kNumAICores * 2;
        const int64_t stride = static_cast<int64_t>(config.num_topk) + 2;
        const int64_t num_words = 2 * static_cast<int64_t>(num_aivs) + static_cast<int64_t>(args.num_tokens) * stride * 2;
        if (not st.buffer.defined() or st.buffer.numel() < num_words or st.buffer.device() != args.y.device()) {
            st.buffer = torch::zeros({num_words}, torch::TensorOptions().dtype(torch::kInt64).device(args.y.device()));
        } else {
            st.buffer.narrow(0, 0, num_words).zero_();
        }
        st.num_tokens = args.num_tokens;
        st.num_topk = config.num_topk;
        st.num_shared_experts = config.num_shared_experts;
        st.num_aivs = num_aivs;
        st.rank_idx = args.sym_buffer.rank_idx;
        st.is_low_latency = is_low_latency;
        timer_ptr = reinterpret_cast<uint64_t*>(st.buffer.data_ptr<int64_t>());
    }

    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, timer_ptr);
}

} // namespace deep_gemm
