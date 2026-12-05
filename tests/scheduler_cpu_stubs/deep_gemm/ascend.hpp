#pragma once
// The scheduler's pure task selection uses the production host-compatible layout.
#include <algorithm>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm {
using std::min;
using mega_moe::layout::ceil_div;
constexpr int DSB_DDR = 0;
inline void asc_sync_data_barrier(int) {}
}
