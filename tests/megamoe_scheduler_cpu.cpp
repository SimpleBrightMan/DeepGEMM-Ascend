#include <cassert>
#include <array>
#include <set>
#include <utility>
#include <vector>
#include <deep_gemm/scheduler/mega_moe.hpp>

namespace sched = deep_gemm::mega_moe::sched;
namespace layout = deep_gemm::mega_moe::layout;
using Phase = sched::BlockPhase;
using Task = std::pair<Phase, uint32_t>;
static constexpr struct { layout::Config config; } flash{{64,384,1,1024,6,5120,2304}};

template <bool LL, uint32_t Lookahead>
std::vector<Task> replay(uint32_t bs, uint32_t blocks, uint32_t core, bool weights_only = false) {
    sched::LinearTaskState state{};
    if (weights_only)
        state.task_base[2] = state.task_base[3] = ~0u;
    std::vector<Task> result;
    bool metadata = weights_only;
    for (;;) {
        Phase phase;
        const auto task = sched::take_linear_task<flash,LL,Lookahead>(bs,blocks,state,core,phase,metadata);
        if (phase == Phase::kDone)
            return result;
        if (phase == Phase::kNone) {
            assert(!metadata);
            metadata = true;
            continue;
        }
        result.emplace_back(phase,task);
    }
}

static void check_staggered_send_rows() {
    constexpr uint32_t cores = deep_gemm::kNumAICores;
    constexpr uint32_t rounds = layout::BLOCK_M / cores;
    // Include zero-owned lanes, uneven expert tails and consecutive/reused ring blocks.
    for (uint32_t valid = 0; valid <= layout::BLOCK_M; ++valid) {
        for (uint32_t rank = 0; rank < 64; ++rank) {
            std::array<sched::StaggeredCombineRows,cores> cursors{};
            for (uint32_t block : {0u, 1u, 7u, 48u}) {
                std::array<bool,layout::BLOCK_M> seen{};
                for (uint32_t core = 0; core < cores; ++core)
                    cursors[core].begin(rank,block,core,valid);
                // A lane yields after each submitted row and resumes from the same cursor.
                for (uint32_t step = 0; step < rounds; ++step) {
                    for (uint32_t core = 0; core < cores && core + step * cores < valid; ++core) {
                        const uint32_t owned = 1 + (valid - core - 1) / cores;
                        const uint32_t phase = (rank / rounds + rank % rounds + block) % owned;
                        const uint32_t row = cursors[core].take(core,valid);
                        assert(row == core + ((step + phase) % owned) * cores);
                        assert(row < valid && !seen[row]);
                        seen[row] = true;
                    }
                }
                for (uint32_t row = 0; row < layout::BLOCK_M; ++row)
                    assert(seen[row] == (row < valid));
            }
        }
    }
}

int main() {
    check_staggered_send_rows();
    for (uint32_t bs : {0u, 64u, 256u, 1024u}) {
        for (uint32_t blocks : {0u, 1u, 2u, 6u, 24u, 49u}) {
            std::set<Task> seen;
            for (uint32_t core = 0; core < deep_gemm::kNumAICores; ++core) {
                const auto base = replay<true,2>(bs,blocks,core);
                const auto early = replay<true,1>(bs,blocks,core);
                const auto demand = replay<true,0>(bs,blocks,core);
                assert((replay<false,1>(bs,blocks,core) == replay<false,2>(bs,blocks,core)));
                std::vector<Task> routed;
                for (auto task : early) {
                    assert(seen.insert(task).second);
                    if (task.first == Phase::kLinear1 || task.first == Phase::kLinear2)
                        routed.push_back(task);
                }
                assert((routed == replay<true,1>(bs,blocks,core,true)));  // AIV0 and AIC agree.
                std::vector<Task> quant_tasks;
                for (auto task : demand)
                    if (task.first == Phase::kLinear1 || task.first == Phase::kLinear2)
                        quant_tasks.push_back(task);
                assert((quant_tasks == replay<true,0>(bs,blocks,core,true)));
                for (auto phase : {Phase::kLinear1,Phase::kLinear2,Phase::kSharedLinear1,Phase::kSharedLinear2}) {
                    std::vector<uint32_t> original, changed;
                    for (auto [p,i] : base) if (p == phase) original.push_back(i);
                    for (auto [p,i] : early) if (p == phase) changed.push_back(i);
                    assert(original == changed);
                }
                if (blocks == 6 || blocks == 24) {
                    auto first_gmm2 = [](const std::vector<Task>& tasks) {
                        int count = 0;
                        for (auto [phase,i] : tasks) {
                            if (phase == Phase::kLinear2) return count;
                            if (phase == Phase::kLinear1) ++count;
                        }
                        return -1;
                    };
                    assert(first_gmm2(base) == 3 && first_gmm2(early) == 2);
                    assert(first_gmm2(demand) <= first_gmm2(early));
                }
            }
            assert(seen.size() == (blocks + (bs + 255)/256) * (18 + 20));
        }
    }
}
