# DeepGEMM Ascend

DeepGEMM Ascend is a port of DeepGEMM to the HUAWEI Ascend platform. It is fully API-compatible with DeepGEMM and supports BF16, FP8, FP4 GEMM, MQA logits, and MegaMoE. On Ascend platforms, users can simply install the package and use the same APIs and development workflow as DeepGEMM on other supported platforms.

DeepGEMM Ascend provides a lightweight abstraction over the Ascend MAD (matrix multiply-add) primitives, hiding much of the complexity associated with fractal layouts, alignment constraints, address calculations, and verbose low-level parameters. This enables GEMM kernels to remain both concise and efficient. DeepGEMM Ascend makes extensive use of Ascend-specific optimization techniques, such as sparse data loading and coroutine-based pipelining, to approach the performance limits of the Ascend hardware. These implementations can also serve as references for extreme performance optimization on the Ascend platform.

Despite its lightweight codebase, DeepGEMM Ascend can achieve peak hardware performance across a wide range of matrix shapes.

DeepGEMM Ascend 是华为昇腾平台上的 DeepGEMM 实现。它完全兼容 DeepGEMM 的 API，支持 BF16、FP8、FP4 GEMM、MQA logits 和 MegaMoE 算子。DeepGEMM Ascend 和 DeepGEMM 使用相同的包名，用户只需安装当前包，即可沿用其他平台上 DeepGEMM 的 API 和开发流程。

DeepGEMM Ascend 对昇腾平台的矩阵乘加原语（MAD）提供了一个轻量的抽象，能够隐藏分形矩阵布局、对齐约束、地址计算、参数转换等细节，让 GEMM kernel 的实现保持简洁高效。DeepGEMM Ascend 广泛采用昇腾平台特有的优化技术，包括稀疏数据加载、基于协程的流水线等，以接近硬件的性能极限。这些实现也可以作为昇腾平台极致性能优化的参考。

DeepGEMM Ascend 代码轻量，并且在多种矩阵形状上能达到硬件极限性能。

## News

- 2026.11.26: New release with latest features, optimizations, and fixes. Please see [#35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35) for more details.
- 2026.09.30: Initial release of DeepGEMM Ascend, with support for Ascend 950 devices. The kernels are designed to achieve near-peak hardware performance.

## Quick Start

### Requirements

- HUAWEI Ascend NPU (developed and validated on the Ascend 950 series)
- CANN 9.3.0 toolkit providing `bin/bisheng`, `bin/ld.lld`, with `aclnnGemmSyrk` headers and library installed
- Torch NPU package `torch_npu`
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- `tilelang`, used by the HC prenorm kernel (declared as a package dependency)
- `tree-sitter` and `tree-sitter-cpp`, used to generate Python type stubs when building from source

### Development

```bash
# Submodule must be cloned
git clone --recursive https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend

# Link some essential includes and build the C++ extension
cat develop.sh
./develop.sh
```

### Installation

```bash
pip install . --no-build-isolation
```

## Interfaces

### Kernel Interface

Please refer to [DeepGEMM's interfaces](https://github.com/deepseek-ai/DeepGEMM#interfaces) for the kernel APIs.

> [!NOTE]
> The scaling factor format on Ascend differs from NVIDIA's: each pair of UE8M0 scaling factors along the K dimension is packed into an `int16`, and the packed values are stored in MN-major order for optimal hardware efficiency.

Dense BF16, FP8, FP4 and mixed FP8×FP4 GEMMs accept `c` with shape `[M, N]` or `[1, N]`
and the same dtype as `d`. Full C uses atomic add. A contiguous `[1, N]` bias is loaded
and added in the AIV epilogue before the output cast.
The `bf16_gemm_nn` and `fp8_fp4_gemm_nn` interfaces take `A[M, K]` and `B[K, N]`:

```python
deep_gemm.bf16_gemm_nn(a, b, c=bias, d=d)
```

### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the number of AI cores the kernels may use
- `deep_gemm.set_npu_arch` / `get_npu_arch`: override/query the `dav-*` NPU architecture used for JIT compilation, `0` queries the device
- `deep_gemm.set_mk_alignment_for_contiguous_layout` / `get_mk_alignment_for_contiguous_layout`: set/get the group-level M/K alignment for contiguous layout
- `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout`: get the theoretical minimum M/K alignment
- `deep_gemm.use_deterministic_algorithms` / `get_deterministic_algorithms`: enable/disable deterministic algorithms
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the required layout
- `deep_gemm.transform_k_grouped_sf_into_required_layout`: transform K-grouped scaling factors into the required layout
- `deep_gemm.get_paged_mqa_logits_metadata`: build the scheduling metadata for the paged MQA kernels
- `deep_gemm.aclnn_fp8_fp4_gemm_{nt, nn, tn, tt}` and `deep_gemm.aclnn_bf16_gemm_{nt, nn, tn, tt}`: ACLNN reference GEMMs used to cross-check the kernels in tests
- `deep_gemm.batched_syrk` and `deep_gemm.batched_symm`: ACLNN wrappers computing `D = A @ A.mT` and `D = A @ B` (symmetric `A`), respectively; support 2D and batched 3D tensors.

### Environment Variables

Ascend home path is given by `ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME`.

Each `DG_JIT_*` variable falls back to the corresponding global `DJ_JIT_*` variable when unset, and is snapshotted when the JIT runtime is first created.

- General
    - `DG_JIT_DEBUG`: `0` or `1`, enable JIT debugging features, including compiler commands, load-time reporting, and the selected config per shape; `0` by default
    - `DG_PRINT_CONFIGS`: `0` or `1`, print the selected config for each shape, `0` by default
- JIT cache
    - `DG_JIT_CACHE_DIR`: string, cache directory (or a `:`-separated list of directories) for compiled kernels; lookup searches all paths front-to-back (first hit wins) and a cache miss compiles into the first path, `$HOME/.dj` by default
- Compiler output and artifacts
    - `DG_JIT_PRINT_COMPILER_COMMAND`: `0` or `1`, print compiler and disassembler commands, `0` by default
    - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print kernel load time, `0` by default
    - `DG_JIT_KERNEL_DEBUG_INFO`: `0` or `1`, add Bisheng kernel debug information, `0` by default
- Debugging
    - `DG_JIT_LAUNCH_TIMEOUT`: integer, Ascend kernel launch timeout in seconds; `300` by default, `0` disables it
    - `ASCEND_LAUNCH_BLOCKING`: synchronize the device after every launch, turning asynchronous launch errors into in-line failures

## Performance

Measured on Ascend 950DT (CANN 9.20) using `bench_msprof` with cold L2. Shapes and cases follow the DeepGEMM test suite and cover inference and training workloads of the DeepSeek model series; see `tests/` for reproduction.

### Dense GEMM

Dense GEMM reaches up to **99.8%** of the hardware limit across types:

| Type | M | N | K | Latency (us) | Computation (TFLOPS) | Hardware limit (TFLOPS) | Utilization (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP4×FP4 | 4096 | 7168 | 16384 | 565.6 | 1701 | 1730 | 98.3 |
| FP8×FP4 | 4096 | 7168 | 16384 | 1117.8 | 861 | 865 | 99.5 |
| FP8×FP8 | 4096 | 7168 | 16384 | 1117.6 | 861 | 865 | 99.5 |
| BF16×BF16 | 4096 | 7168 | 16384 | 2229.9 | 431 | 432 | 99.8 |

FP8 GEMM for inference:

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 2112 | 7168 | 15.0 | 258 | 1205 |
| 128 | 576 | 7168 | 10.1 | 105 | 564 |
| 128 | 24576 | 1536 | 20.6 | 468 | 2068 |
| 128 | 32768 | 512 | 10.4 | 415 | 1829 |
| 128 | 7168 | 16384 | 54.8 | 549 | 2456 |
| 128 | 4096 | 7168 | 19.0 | 397 | 1797 |
| 128 | 7168 | 2048 | 10.1 | 373 | 1670 |
| 4096 | 2112 | 7168 | 156.9 | 790 | 319 |
| 4096 | 576 | 7168 | 54.6 | 619 | 689 |
| 4096 | 24576 | 1536 | 362.2 | 854 | 137 |
| 4096 | 32768 | 512 | 164.3 | 837 | 129 |
| 4096 | 7168 | 16384 | 1117.6 | 861 | 186 |
| 4096 | 4096 | 7168 | 282.9 | 850 | 234 |
| 4096 | 7168 | 2048 | 143.4 | 838 | 181 |

### M-Grouped GEMM

Grouped GEMM for DeepSeek MoE experts (FP8×FP4, BF16 output). `#Groups` is the number of experts, and `M per group` the average tokens each receives.

| #Groups | M per group | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 8192 | 6144 | 7168 | 3722.4 | 818 | 104 |
| 4 | 8192 | 7168 | 3072 | 1778.0 | 856 | 98 |
| 4 | 8192 | 4096 | 4096 | 1356.1 | 855 | 148 |
| 4 | 8192 | 4096 | 2048 | 680.6 | 852 | 148 |
| 8 | 4096 | 6144 | 7168 | 3689.4 | 831 | 136 |
| 8 | 4096 | 7168 | 3072 | 1778.9 | 862 | 130 |
| 8 | 4096 | 4096 | 4096 | 1356.5 | 861 | 180 |
| 8 | 4096 | 4096 | 2048 | 681.0 | 858 | 179 |

### MQA Logits

MQA scoring for the DeepSeek Lightning Indexer. The kernel is FIX-pipe bound rather than compute bound, saturating the FIX pipe at 99% utilization.

| Type | Format | #Q Tokens | #K Tokens | #Heads | Dim | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill | FP8 | 4096 | 8192 | 32 | 128 | 302.6 | 681 | 283 |
| Prefill | FP4 | 4096 | 8192 | 32 | 128 | 277.4 | 743 | 277 |
| Decode | FP8 | 256 | 8192 | 32 | 128 | 150.9 | 565 | 2006 |
| Decode | FP4 | 256 | 8192 | 32 | 128 | 124.2 | 708 | 1349 |

### MegaMoE

Mega MoE fuses EP dispatch, two grouped GEMMs, SwiGLU, and combine. Benchmarked over EP8 with top-k=6 (each token routed to 6 experts) and one shared expert; all values are averaged across 8 ranks.

| #Experts | Hidden | Intermediate | Tokens | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) | Communication bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 5120 | 2304 | 64 | 138.7 | 228.5 | 1850.0 | 37.5 |
| 96 | 5120 | 2304 | 256 | 225.5 | 562.5 | 1257.4 | 91.6 |
| 96 | 7168 | 3072 | 64 | 222.2 | 266.4 | 2136.9 | 32.8 |
| 96 | 7168 | 3072 | 256 | 359.2 | 659.2 | 1425.4 | 80.5 |
| 384 | 5120 | 2304 | 4096 | 2567.7 | 790.3 | 567.5 | 128.8 |
| 384 | 5120 | 2304 | 16384 | 9768.6 | 831.0 | 325.0 | 135.2 |
| 384 | 7168 | 3072 | 4096 | 4600.7 | 823.4 | 531.3 | 100.6 |
| 384 | 7168 | 3072 | 16384 | 17904.2 | 846.3 | 269.3 | 103.3 |

#### 共享盘和 `deepep_test` 容器的 EP64 对照

在 `141.61.54.180` 宿主机上进入共享 checkout。每次只测优化 MXFP8，使用 Flash 配置、balanced 路由、BS64、BS256 和 BS1024。

```bash
cd /mnt/share/t00953803/DeepGEMM-Ascend
bash scripts/run_ep64_fp8_combine.sh
# 另采每个 rank 的 Timer v8 流水
ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
# 复用共享盘上已编译的 _C 并采集流水
SKIP_BUILD=1 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
```

本实验分支的 `DG_LL_FIRST_GMM2_LOOKAHEAD` 控制首轮 routed GMM2 之前额外预排的 GMM1 M 块数。默认 `auto` 在 LL 且实际 BS=256 时取 1，其他批量取 2。显式设为 `2` 可测原策略，`1` 可在任意 LL 批量测试提前策略。首轮之后均使用原 lookahead。主机扩展会将选择编码进 JIT 特化；切到此分支首次运行使用 `SKIP_BUILD=0`，之后切换开关可复用同一份 `_C`。节点日志逐 case 打印实际选择。

```bash
# 两轮均只测优化 MXFP8，改变首轮 lookahead 并采集块级流水。
BS_LIST="256 1024" DG_LL_FIRST_GMM2_LOOKAHEAD=2 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
BS_LIST="256 1024" DG_LL_FIRST_GMM2_LOOKAHEAD=auto SKIP_BUILD=1 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
```

每次运行后用 `scripts/report_ep64_combine.py --run <时间戳>` 固定本轮。比较相同格式的 `first_gmm2_issue`、`block0_send_done`、`all_send_done` 和无 kernel 打点的 64-rank 延迟。用 `BS_LIST=1024 DG_LL_FIRST_GMM2_LOOKAHEAD=1` 可单独验证大批量的调度假设。

#### BS256 的 GMM2 分 tile 量化实验

LL 优化 MXFP8 在实际 BS256、H5120 自动启用 `combine_quant=ntile`。每个 routed GMM2 N-tile 的 FIX 写回结束后，在已有分片进度字低 8 位累加计数，并在高位设置对应的 N-tile 位。AIV1 每次挑一个已就绪的 256 通道片，跨行读取本核至多 8 行。两个 4 KiB 输入槽配合两组 42,240 B 的整行输出缓冲；每片的 FP8 数据和 8 个 scale 直接写入各自的行内偏移。20 片拼齐后仍逐行发送 5,280 B。BS1024 使用原有整行量化。

```bash
# 首次构建最新 _C。对齐历史 lookahead=2，并在采集前逐位对照整行 MXFP8 结果。
BS_LIST=256 DG_LL_FIRST_GMM2_LOOKAHEAD=2 SKIP_BUILD=0 CHECK_SEND_ORDER=1 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
```

TXT 的 `tile_quant` 行统计本核首次观察到全部 20 片就绪前已提交的量化片数，以及从首片到全部就绪的窗口。它反映提交时机；无需在量化和发送之间插入 V→S 诊断等待。`block0_ready` 和 `AIV_COMBINE_BLOCK` 的起点仍使用全块就绪观察值。比较同一 BS、lookahead 和路由的旧 MXFP8 归档与本次无打点的最慢 rank P50/P95。

#### BS1024 的 MXFP8 combine 发送错峰

在同一个已就绪的 M 块内，每个 AIV1 仍负责 `core, core+32, ...`，从自己的行集合中轮转换一个起点。满块的 8 机 × 8 rank 配置使用 `(node_rank + local_rank + pool_m_block) % 8`。尾块按该核的实际行数取模。每次调度仍提交一整行，payload 与路由 metadata 使用同一个物理行号。调度只依赖 rank、块号和行数，适用于 balanced、uniform 和 skew 路由。

`DG_LL_MXFP8_SEND_STAGGER=auto` 默认仅在 LL、EP64、实际 BS1024 的 MXFP8 combine 开启。设为 `0` 使用原顺序，设为 `1` 可在其他多 rank LL MXFP8 用例测试。节点日志对每个 case 打印生效的 `send_order`。以下两轮固定 GMM 调度，分别测 MXFP8 原顺序和错峰顺序。首次运行在 node0 构建本分支的 `_C`，后续切换复用该扩展。

```bash
BS_LIST=1024 DG_LL_FIRST_GMM2_LOOKAHEAD=2 DG_LL_MXFP8_SEND_STAGGER=0 SKIP_BUILD=0 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
BS_LIST=1024 DG_LL_FIRST_GMM2_LOOKAHEAD=2 DG_LL_MXFP8_SEND_STAGGER=1 SKIP_BUILD=1 CHECK_SEND_ORDER=1 ENABLE_TIMER=1 bash scripts/run_ep64_fp8_combine.sh
```

`CHECK_SEND_ORDER=1` 在 MXFP8 性能采集前用相同输入各执行一次原顺序和错峰顺序，检查所有 rank 的有限输出逐位一致。它可与 `ROUTING=skew` 一起使用。报告列出 local rank 0–3 和 4–7 的发送块窗口，以及所有本地块写完的 `all_send_done`。用 30 轮无 kernel 打点的最慢 rank P50/P95 判断端到端收益。

默认 `SKIP_BUILD=0`，启动器每次在 node0 容器内执行一次 `build_ext --inplace` 增量构建。设为 `1` 时，node0 直接导入并核对共享 checkout 中的 `_C`，成功后再通过 SSH 和 `docker exec` 在 8 个容器内各启动 8 个进程。设备 kernel 在首次遇到新形状或 JIT 缓存未命中时仍会编译。构建和 worker 使用 HTTP/HTTPS 代理 `http://141.1.171.5:55667`。容器内 JIT 缓存和 GCC 12 兼容头分别位于 `/tmp/dg_jit_cache_ep64` 和 `/tmp/dg_stdlib_shim`。可用 `PROFILE_SYNC=1 ENABLE_TIMER=1` 采带向量完成等待的诊断流水。

共享盘 `ep64_logs/<时间戳>/` 保存各节点的日志、逐 rank 样本和可选的 trace。汇总先对每个 rank 的 30 次无打点 kernel 求均值，再列出 64 个 rank 均值的平均值和极差（最大减最小）。每个 rank 的 trace JSON 按物理 AI Core 分组，前三行依次是 AIC、AIV0 和 AIV1，下面是本核实际出现的 combine 细分轨道。

发送侧的 `AIV_COMBINE_BLOCK` 每核、每个 routed M 块记录一条。起点是本核首次观察到该块 GMM2 的所有 N 块就绪，终点是本核最后一行发送后 MTE3→S 等待返回；它包含各行之间交错的工作。一个满块为 256 行，每个 AIV1 发 8 行。尾块只记录有行的核。发送侧不插入量化 V→S 等待。`pool_m_block` 是 rank 内的块号，同一块所有参与核的最晚终点给出该 rank 的发送完成时刻。接收端消费和 reduce 有各自的打点。

`AIV_DISPATCH_BLOCK` 使用同一套 rank 内 M 块号。从本核首个有效行的源 metadata 已就绪、即将提交数据搬运开始，直到最后一个本地行的数据和 scale 经 MTE3 写入 dispatch ring。无行的核和未就绪的探测不产生时间条。

`AIV_SWIGLU_TILE` 和 `AIV_SHARED_SWIGLU_TILE` 各记录一个有效 GMM1 tile 的 epilogue。起点是首个 stage 提交 SwiGLU 前（FIX/权重等待仍排在 V 上），终点是最后一个 stage 的输出和 scale 经 MTE3→S 确认写完。满 tile 的两个半块合在同一条内，区间可包含两次推进间穿插的工作。关闭 timer 后没有这些诊断同步。

流水图隐藏 `KERNEL_TIMING` 和所有 `*_WAIT` 时间条。完整事件及其原始周期保存在 CSV 中。Timer v5 到 v8 的周期 CSV 均可在 CPU 上重新出图。

```bash
python3 deep_gemm/mega/timer.py /path/to/rank0000_timer.csv --out-dir /tmp/grouped-traces
```

要通过评论回传 BS256 和 BS1024 的性能数据，在能读取共享盘的主机上运行以下命令。脚本只需要 Python 3 标准库。

```bash
python3 scripts/report_ep64_combine.py
```

脚本对两个 BS 独立查找最近一次含 64 个 MXFP8 rank 文件的采集；只有部分 rank 时会列出缺失范围。旧归档中的 BF16/MXFP8 配对结果仍可读取。默认读 `ep64_logs`，也可指定 `--root` 或用 `--run` 固定一轮，以免其他 BS 选到旧时间戳。报告优先读完整周期 CSV，只有 JSON 时会注明不可恢复的指标；同一批次的 msprof CSV 用于计算无 kernel 打点的逐轮慢 rank 耗时和极差。

终端会打印 `ep64_logs/reports/` 下本次 TXT 文件的路径和字节数。按文件编号复制到评论即可，每份最多 60,000 字节，最多三份。

#### 在主节点一键测真实 EP64 MegaMoE

在第一台机器 `141.61.54.180` 上启动。其余七台按脚本中的 IP 顺序分配节点 rank。
每台使用 8 张卡，节点间使用兼容的 CPU 架构、Python、PyTorch 和 CANN 环境。多机运行只需在主节点拉取要测的分支。主节点通过 SSH 非交互登录其余节点，结束后通过 SCP 收集结果。首次连接会将主机密钥写入当前用户的 `known_hosts`。
启动器取主节点当前 Git 提交，在 `<repo>/.megamoe-runs/code/` 下准备只包含已提交源码和本次使用的 `_C` 扩展的运行副本。首次用主节点的开发环境编译扩展，按需初始化 DeepJIT 和 magic_enum 子模块。仅修改测试脚本时复用扩展。远端需对相同绝对路径有写权限，可直接通过 SSH 接收运行副本，无需 GitHub 访问或切换自己的工作分支。同一版本再次运行会命中缓存。
每次归档里的 `code_sync.json` 记录提交和各节点的 `source`、`synced` 或 `cached` 状态。`package.log` 保存主节点打包和编译日志。
默认走 LL，使用 FP8 激活、FP4 路由专家权重、一个 FP8 共享专家、384 个路由专家、Top-6、H=5120、I=2304、clamp=10。
默认输入按专家严格均衡，每 rank 的 token 数依次为 32、64、128、256、512、1024。`--routing uniform` 可改用随机路由。

在希望归档结果的目录运行，脚本路径替换为实际 checkout 的绝对路径：

```bash
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 0
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 1
```

在 `.180` 上用 `bash scripts/pull_and_run_megamoe_ep64.sh --timer 1` 可以先快进更新脚本所在仓库的当前分支，再用新版启动器运行；`--timer 0` 同样适用。主仓 HTTPS 拉取、子模块初始化和补取提交默认使用 HTTP 代理 `http://141.1.171.5:55667`。可用 `MEGAMOE_GIT_PROXY` 指定其他代理，设为空字符串可直连。代理仅在执行 Git 的子进程中生效。

各节点的非交互 shell 若需加载 CANN/Python，追加 `--env-file /absolute/path/to/env.sh`。
该文件在每台机器上分别 source。`--hosts` 可覆盖节点列表，第一项为当前主节点及 rendezvous 地址。`--port` 可覆盖默认端口 8361。

- `--timer 0` 使用无算子内打点的特化。每个 case 预热 10 次，msprof 正式采 30 次。预热前执行 AllReduce，正式每轮按清 L2、NPU sleep、单元素 FP32 AllReduce、MegaMoE 的顺序执行。每个 rank 的 `*_msprof.csv` 保留 30 个按设备时间排序的 kernel 主记录，含迭代编号、task ID、起止时间和耗时。`rank_max_percentiles.csv` 先按每轮取最慢 rank，再对 30 个值计算 P50/P95/P99（线性插值）。
- `--timer 1` 每个 BS 先做 AllReduce，再用同一输入、同一 timer-on 算子预热 10 轮。随后清零计时器缓冲区，做 AllReduce，执行第 11 轮，仅导出该轮所有 rank 的原始 cycle CSV 和 trace JSON。
- 每次启动在主节点当前目录按本地时间（月日时分，24 小时制）创建归档。例如 8 月 3 日 06:05 开启打点会生成 `megamoe_ep64_timer1_08030605`，同一分钟再次启动同一模式会生成 `megamoe_ep64_timer1_run2_08030605`。目录内含参数、每节点日志及 `nodeNN/caseNNN_bs*_shared1/rankNNNN_*`。远端节点的副本保存在 checkout 下的 `.megamoe-runs/<本次目录名>/nodeNN`。启动器在收齐并检查全部结果后返回成功。

#### LL MegaMoE 的 MXFP8 combine

LL 模式默认将路由专家输出按 E4M3FN 量化，每 32 个通道使用一个 E8M0 scale。H=5120 时每条路由记录发送 5,280 B，含 5,120 B 数据和 160 B scale。共享专家走本地 BF16 路径。

- `DG_LL_FP8_COMBINE=1` 启用 UB 原地量化和倒序向量归约。默认使用基础 MXFP8 路径。
- `DG_MEGA_MOE_LL_COMBINE=bf16` 选择 BF16 对照。`half_bf16` 只发送 BF16 行的前半部分，供流量实验使用，输出不可用。
- 传入 `timer=` 或使用 `--timer-dir` 时，发送侧按 M 块记录就绪和发送完成，接收侧记录接收、反量化归约和写回。`DG_LL_COMBINE_PROFILE_SYNC=1` 额外采集接收端归约的向量完成与依赖等待。测端到端性能时关闭打点。

EP64 启动器将主节点显式设置的这三个变量传给所有 worker。同一 EP 组应统一使用相同的 combine 格式。

#### 单机 EP8：采集 Flash EP64 算量模拟的设备侧 timer

设备源码基于官方 `main` 的 `fd5d22d`。此分支采集 v8，解码器兼容 v5/v6/v7，计时缓冲区大小保持一致。
真实 EP64 共 384 个 routed experts，每 rank 6 个。这里用实际 EP8、48 个 routed experts 保持每 rank 6 个，
H5120 / I2304 / TopK6；exact balanced 路由下每专家收 BS 条。`shared=1` 是 Flash 配置，`shared=0` 只是附加对照。
这是单机算量模拟，不是 EP64 通信、拓扑或端到端实测。用 8 张健康独占卡；两版各用独立 JIT 缓存和输出目录。

```bash
git submodule update --init --recursive
python -m pip install . --no-build-isolation

export DG_JIT_CACHE_DIR=/absolute/version-specific/jit
export TRACE_ROOT=/absolute/version-specific/traces
mkdir "$TRACE_ROOT"  # 当前 run 新目录，不覆盖原采集
COMMON=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 48 --num-topk 6
        --num-shared-experts 1 0 --activation-clamp 10 --routing balanced --low-latency 1
        --skip-baseline --skip-correctness --skip-prof)
# 可先用 --num-shared-experts 1 --num-tokens 32 在另一个输出目录做烟测。
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 32 64 94 128 256 512 1024 \
  --timer-dir "$TRACE_ROOT/regular"
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 4096 --timer-dir "$TRACE_ROOT/bs4096"
```

4096 单独启动，避免将常规组的注册容量从 1024 拉大到 4096。4096 是强制 low-latency 的边界。
`--timer-dir` 每个 case 预热 10 轮 timer-on forward，再导出第 11 轮的流水。
每个 case 每 rank 各有一份 `rank0000_timer.json` / `rank0000_timer.csv`（以 rank 为文件名）；CSV 保留原始 cycle，
跨 rank 时钟**没有对齐**。GMM 的 ISSUE 不等于 FIX 完成，不能用它推算硬件忙时或 timer 开销。

自己的脚本可以直接传 `timer=`：

```python
from deep_gemm.mega.timer import allocate_timer, export_trace

timer = allocate_timer(y.device)
deep_gemm.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, timer=timer)
export_trace(timer.cpu().numpy(), "traces/my_run", rank=global_rank)
```

每次采集使用新 buffer 或在同一 stream 中先清零；在 kernel 完成前不要释放或复用。单 rank 的设备 buffer 约 324 MiB；每个逻辑核、每类动态事件上限 8192 条，超限会报错，不输出截断结果。默认 `timer=None`，JIT 使用关闭打点的特化。

`*_ISSUE` 标的是 Scalar 发出指令的区间，不是 DMA、向量或 FIX 完成。GMM1/GMM2 的 ISSUE 从首块输入就绪后开始（若有原生 Scalar 等待），到发布 issued 计数为止；共享专家的 GMM、SwiGLU 和 GMM2 等待单独命名。AIV0 权重预处理在低延时模式按 tile 记，流式模式按会让出执行权的 K block 记。`AIV_METADATA` 包含原生 metadata 完成等待。旧的 v2–v4 原始缓冲需用各自版本的解码器。

### HC Prenorm GEMM

Prenorm GEMM for the DeepSeek mHC (Manifold-Constrained Hyper-Connections) module, which nearly saturates the HBM write bandwidth.

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 13 | 24 | 28672 | 6.7 | 3 | 519 |
| 137 | 24 | 28672 | 9.6 | 20 | 1110 |
| 512 | 24 | 28672 | 15.4 | 46 | 2082 |
| 4096 | 24 | 28672 | 72.7 | 78 | 3276 |
| 8192 | 24 | 28672 | 136.7 | 82 | 3463 |

## Contributors

* Project Leads: Kexing Zhou, Zhean Xu, Chenggang Zhao
* GEMM Kernels: Kexing Zhou, Zhean Xu, Yunfan Xiao, Yuhao Meng
* MQA Logits: Anyi Xu, Zhean Xu, Kaifeng Chen
* mHC Kernel: Yuxuan Zhou, Chenggang Zhao, Ruifan Xu, Huanqi Cao, Chenhao Xu
* MegaMoE: Zhean Xu
* SF Layout Kernels: Guanglin Li
* Infrastructure: Kexing Zhou, Kuai Yu

## Acknowledgements

DeepGEMM-Ascend follows the design of the upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) project, which is inspired by [CUTLASS](https://github.com/nvidia/cutlass). The JIT runtime is provided by [DeepJIT](https://github.com/deepseek-ai/DeepJIT). The mHC kernel is backed by [Tilelang](https://github.com/tile-ai/tilelang). We sincerely thank the developers of these projects for their contributions, and gratefully acknowledge Huawei for its technical support and engineering expertise throughout the development of DeepGEMM-Ascend.

## License

This code repository is released under the [MIT License](LICENSE).

## Citation

If you use DeepGEMM-Ascend in your work, please cite:

```bibtex
@misc{deepgemm_ascend2026,
  title     = {DeepGEMM-Ascend: Clean and Efficient BLAS Kernel Library on Ascend NPU},
  author    = {Kexing Zhou and Zhean Xu and Anyi Xu and Chenggang Zhao and
               Yuxuan Zhou and Yunfan Xiao and Guanglin Li and Kaifeng Chen and Yuhao Meng and
               Huanqi Cao and Ruifan Xu and Chenhao Xu and Kuai Yu},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/deepseek-ai/DeepGEMM-Ascend}
}
```
