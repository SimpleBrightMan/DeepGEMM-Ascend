#include <deep_gemm/scheduler/mega_moe.hpp>
#include <cassert>
#include <numeric>
#include <vector>

namespace mm = deep_gemm::mega_moe;
namespace sched = mm::sched;
using Phase = sched::BlockPhase;
using Task = std::pair<Phase, uint32_t>;
constexpr mm::layout::Workspace workspace{{64, 384, 1, 32, 6, 5120, 2304}};

template <bool Early>
std::vector<Task> replay(uint32_t core, uint32_t blocks, bool weights_only) {
    sched::LinearTaskState state{};
    if (weights_only)
        state.task_base[2] = state.task_base[3] = ~0u;
    bool ready = weights_only;
    std::vector<Task> tasks;
    for (;;) {
        Phase phase;
        const auto task = sched::take_linear_task<workspace, true, Early>(
            32, ready ? blocks : 0, state, core, phase, ready);
        if (phase == Phase::kDone)
            return tasks;
        if (phase == Phase::kNone) {
            assert(!ready);
            ready = true;
        } else {
            tasks.emplace_back(phase, task);
        }
    }
}

int main() {
    for (uint32_t blocks = 0; blocks <= 12; ++blocks) {
        unsigned swaps = 0;
        for (unsigned core = 0; core < 32; ++core) {
            auto expected = replay<false>(core, blocks, false);
            if (blocks == 6) {
                for (size_t i = 1; i < expected.size(); ++i) {
                    auto [phase, task] = expected[i];
                    if (phase == Phase::kLinear2 && task < 20) {
                        assert(expected[i-1].first == Phase::kLinear1 && expected[i-1].second / 18 >= 4);
                        std::swap(expected[i-1], expected[i]);
                        ++swaps;
                    }
                }
            }
            assert(expected == replay<true>(core, blocks, false));
            std::vector<Task> weights;
            for (auto t : expected)
                if (t.first == Phase::kLinear1 || t.first == Phase::kLinear2)
                    weights.push_back(t);
            assert(weights == replay<true>(core, blocks, true));
        }
        assert(swaps == (blocks == 6 ? 20u : 0u));
    }
    for (unsigned m = 0; m <= 256; ++m) {
        assert(sched::assist_d1(1, m, 1) == (m > 0 && m <= 32));
        assert(!sched::assist_d1(0, m, 1) && !sched::assist_d1(2, m, 1) && !sched::assist_d1(1, m, 2));
    }
    for (unsigned m = 1; m <= 32; ++m) {
        for (unsigned step : {0u, 1u, 4u, 17u, 63u}) {
            uint32_t prefix[64]{};
            for (unsigned i = 0; i < m; ++i)
                ++prefix[(63 + i * step) % 64];
            std::partial_sum(prefix, prefix + 64, prefix);
            for (unsigned row = 0; row < m; ++row) {
                auto [rank, slot] = sched::first_wave_source<64>(prefix, row);
                assert(rank == std::upper_bound(prefix, prefix + 64, row) - prefix);
                assert(slot == row - (rank ? prefix[rank-1] : 0u));
            }
        }
    }
}
