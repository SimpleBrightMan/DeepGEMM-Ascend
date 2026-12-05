# AIV1 MXFP8 整行量化对照

在 Ascend 950DT 单卡上比较 MegaMoE 的整行量化与 `torch_npu.npu_dynamic_mx_quant`。从本分支构建 `_C` 后运行。使用和 MegaMoE 相同的 CANN、Python 环境及 bisheng 兼容头。

```bash
git submodule update --init -- third-party/deep-jit third-party/magic_enum
DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 python setup.py build_ext --inplace
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:${PYTHONPATH:-}" \
  python scripts/bench_aiv1_mxfp8_quant.py --audit-tiling --out "quant_$(date +%Y%m%d_%H%M%S)"
```

### 负载与输出

H=5120，每行输入 10,240 B 的 BF16，沿末维每 32 个元素共用一个 E8M0 scale。AIV1 在每核相同的 UB 地址使用 11 个 10,240 B 原地槽和一份 256 B scale 临时区。输入从本地 GM 连续排列的行读取，MTE2、V、MTE3 沿用发送路径的 BufferID 和缓存模式。每行用一次 DataCopy 写回本地 GM 中的 5,280 B 有效载荷，默认行距 10,240 B。所有行一开始即就绪，结束时等待最后一笔写回。测试中没有 GMM、dispatch、路由查询或跨卡通信。

256 行对应一个满 M 块，1,024 行用于观察单次调用随输入增大的变化。EP64、Top-6、均衡路由下，每个 rank 的总 routed 行数为 `BS × 6`，BS256 和 BS1024 分别对应 1,536 行和 6,144 行。

| 记录名 | 运行内容 |
|---|---|
| `production32` | 32 个 AIV1。256 和 1,536 行使用 BS256 的分组归约及行顺序，1,024 和 6,144 行使用 BS1024 的普通整行归约及行顺序 |
| `official32`、`official_default` | 官方 API，`axis=-1, block_size=32, scale_alg=0, round_mode="rint", dst_type=torch.float8_e4m3fn`。分别限制到 32 个向量核、使用设备默认配置。官方直接输出 data 和 scale 两个张量 |
| `other_math32` | 固定生产路径的行分配、输出地址和核数，只切换分组归约和普通归约 |
| `compact32` | 保持量化方法与核数，输出行距改成 5,280 B |
| `both64` | 两个 AIV 子核都参与量化，共 64 个向量核 |
| `copy32` | 相同的行分配、UB 槽和 GM 搬运字节数，跳过向量量化 |

### 测量口径

脚本用相同 BF16 输入逐字节检查 FP8 data、scale 和行尾保护区。另用专门构造的 BF16 位型检查极小值、符号零和非有限值，差异单列在 `edge_cases.csv`。

设备耗时来自 msprof 的单次 kernel 记录。默认每轮预热 10 次、采 30 次，跑两轮并反转方法顺序。`cold` 每次清 L2，`warm` 重用输入且不主动清 L2。计时区间不含 JIT 编译、Python 调度、输出校验或把官方的两个输出拼成通信行。官方算子使用自己的 UB 布局和 tiling。

`summary.csv` 包含 P50、P95、有效读写吞吐量和 AIV 流水计数，`samples/` 下保留逐次记录。`--audit-tiling` 另外从官方 kernel 的 `kernel_details.csv` 导出实际 block 数至 `tiling.csv`。

### 950DT 实测（2026-12-05）

单卡 Ascend950DT_9582，CANN 9.3.0.P257、torch_npu 2.10.0.post7。下表是清 L2 后的 kernel P50，单位 µs。每格 60 个样本。四个形状的官方 block 数分别核对为 32 和 64。

| 输入行数 | 生产路径 32 AIV1 | 官方 32 AIV | 官方 64 AIV | 同 32 核耗时比 |
|---:|---:|---:|---:|---:|
| 256 | 8.69 | 4.74 | 4.90 | 1.83× |
| 1,024 | 38.99 | 9.14 | 7.58 | 4.27× |
| 1,536（BS256 每 rank） | 39.29 | 11.89 | 9.14 | 3.30× |
| 6,144（BS1024 每 rank） | 221.23 | 36.28 | 22.32 | 6.10× |

6,144 行保持 32 核和线性行序，切换到已有分组归约后为 149.13 µs。只将输出行距从 10,240 B 缩为 5,280 B 时为 221.05 µs，只搬运时为 32.03 µs。生产路径的 AIV vector ratio 为 98.9%。这些控制项独立测量，流水重叠使各项耗时不能相加。

常规有限输入的 data 和 scale 均逐字节一致。定向样例中，组内全为最小正规 BF16（±2⁻¹²⁶）时双方 scale 码均为 0，本实现量化为 ±2，官方量化为有符号零。含 Inf 或 NaN 的测试组双方 scale 码均为 255，本实现输出的 data 字节为 127，官方为 0。上述样例的原始值见 `edge_cases.csv`。
