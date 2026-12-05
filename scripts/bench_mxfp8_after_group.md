# MXFP8 单行量化：分组归约之后

基准是 `xdnjust/DeepGEMM-Ascend` 的 `codex/ep64-aiv1-combine@a1e87ee`。微测和融合算子调用同一份原地量化函数。默认使用该提交的 grouped 版本。对于 H=5120、LL、optimized MXFP8、grouped 开启且按真实路由发送的配置，`DG_LL_COMBINE_STAGED_QUANT=1` 在原有 AIV1 的 `PIPE_V` 槽中启用分段 BF16 缩放。每行在本槽生成 5,120 B data 和 160 B scale，仍经一次 MTE3 写入原目标 rank。11 槽、256 B scratch、GMM2 ready 条件和 reduce 均沿用基线。

### EP64 融合算子对照

在 node0 宿主机的共享 checkout 切到本分支后执行。首轮编译原生扩展，并在计时前用相同输入分别执行两版，逐字节检查所有有效接收行的 data、scale 和最终输出。两轮测量均只跑 MXFP8，使用不同通信端口。设备 JIT 仍会为首次用到的特化生成缓存。

```bash
export REPO_DIR="$PWD" MXFP8_ONLY=1 BS_LIST="256 1024" ENABLE_TIMER=0 SEND_AB=0
run_dir="$REPO_DIR/ep64_logs/quant_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$run_dir/grouped" CHECK_STAGED_QUANT=1 DG_LL_COMBINE_STAGED_QUANT=0 SKIP_BUILD=0 BASE_PORT=29600 bash scripts/run_ep64_fp8_combine.sh
sleep 5
LOG_DIR="$run_dir/staged" CHECK_STAGED_QUANT=0 DG_LL_COMBINE_STAGED_QUANT=1 SKIP_BUILD=1 BASE_PORT=29601 bash scripts/run_ep64_fp8_combine.sh
```

两次启动都会打印本次 `EP64 logs` 路径。以下命令按 iteration 对齐各 rank，取当轮最慢 rank 的 kernel duration，再跨轮取 P50/P95。若两次均设 `ENABLE_TIMER=1`，同一命令还会读取独立采集的 timer CSV，比较每核每个 ready block 的量化及发包跨度，以及各活跃核的 block 跨度之和。后者剔除 block 之间的空档，包含 block 内穿插的工作与最后一次 MTE3 完成等待。

`tail-block/paired` 只取两份 trace 中均在本核最后一次 dispatch、SwiGLU issue 区间结束后开始的相同 rank、core、pool block，适合观察尾段。

```bash
python3 scripts/report_fused_quant.py "$run_dir/grouped" "$run_dir/staged" | tee "$run_dir/quant-ep64.txt"
```

### 单卡复现

在 Ascend950DT 上构建并测量：

```bash
git submodule update --init -- third-party/deep-jit third-party/magic_enum
DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 python setup.py build_ext --inplace --force
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/bench_mxfp8_after_group.py --rounds 4 --samples 30 --out math-results
python scripts/bench_mxfp8_after_group.py --ub-sweep --rows 1536 6144 --rounds 4 --samples 30 --out ub-results
```

每次只使用 32 个 AIV1；普通量化与实验量化都写连续的 5,280 B 有效载荷，GM 行距为 10,240 B。输入已就绪，末尾等待 MTE3 退休。常规设置为 11 个原地槽及 256 B 临时区。`--ub-sweep` 固定数学，单独启用低地址段的 14 个额外槽。官方 `torch_npu.npu_dynamic_mx_quant` 使用 axis=-1、RINT、E4M3FN、block_size=32 和 scale_alg=0，限制为 32 个向量核，分别输出 data 和 scale。

### 实验方法

- `grouped`：分支现有的四组归约，每处理 128 个 BF16 元素计算一次 scale 和倒数。
- `staged_f32`：每次解交织读 256 个元素，生成 8 个相邻组的最大指数。每行分两段，先处理 4,096 个元素的 128 个 scale，再处理剩余 1,024 个元素的 32 个 scale。沿用 256 B scratch，先存 16 位组指数，再原址存倒数。按 datablock 广播读倒数，FP32 缩放与裁剪，合并四个 FP8 分量后写出 256 B。各段完成后写最终 scale，避免覆盖未读取的 BF16 输入。
- `staged_bf16`：在相同分段和布局下，用 BF16 乘 2 的幂并裁剪到 ±448，再转换写出 FP8。scale 及异常值规则取自基准 sender。
- `staged_cast_sat`：去掉显式裁剪的数值反例。脚本从性能排名中剔除任何校验失败的版本。

冷 L2、每轮 10 次预热，再取 30 个设备 kernel 记录，四轮交替顺序。常规输入逐字节对比最新 grouped 及官方输出。边界检查以当前 grouped 为准，覆盖全部 65,536 个 BF16 位型，并改变同组其他元素的峰值。所有候选都检查行尾保护区。`checks.csv` 保存数据和 scale 差异，`samples/` 保存逐轮原始记录。

### 实测

23.1 单卡 Ascend950DT，CANN 9.3.0.P257，torch_npu 2.10.0.post7，设备 kernel P50（µs）：

| 输入行数 | 当前 grouped | 分段 FP32 | 分段 BF16 | 官方 32 核 |
|---:|---:|---:|---:|---:|
| 256 | 8.62 | 5.40 | 5.12 | 4.70 |
| 1,536 | 39.29 | 19.50 | 17.50 | 11.95 |
| 6,144 | 149.26 | 69.97 | 61.79 | 36.30 |

1,536 和 6,144 分别是 balanced EP64、Top-6、BS256 和 BS1024 的单 rank routed 行数。正式表中两种分段版本都通过数值检查。去掉裁剪后，256 行常规输入有 7,157 个 data 字节与基准不同。这里的 kernel 时间只覆盖量化与本地写回。

独立的 UB 对照里，6,144 行的当前 grouped 在 11 槽和 25 槽下均为 149.29 µs，分段 BF16 为 61.79 和 61.87 µs。1,536 行当前 grouped 分别为 39.20 和 39.16 µs。该对照仅改变可轮转的槽数。

### 四卡融合算子实测

23.1 单机 EP4，24 个 routed expert，每 rank 6 个，H=5120，I=2304，Top-6，shared=1。在均衡及偏斜路由下，BS256 和 BS1024 的接收端 data、scale 及最终输出均逐字节通过两版对照。六个 EP64 模板特化已在同版本 CANN 上编译，集群耗时待实测。

均衡路由，无 timer，每个配置 30 轮，每轮用最慢 rank 的设备 kernel 时间取 P50。BS256 为 214.06 → 212.78 µs，BS1024 为 770.07 → 770.62 µs。

另按 grouped、staged、staged、grouped 的顺序采集四份真实融合 timer。下表是两组配对观测，各组数值均为 grouped → staged，单位 µs。

| BS | 指标 | 第一组 P50 | 第二组 P50 |
|---:|---|---:|---:|
| 256 | 每个活跃 AIV1 核各 combine block 跨度之和 | 58.91 → 57.99 | 59.06 → 58.45 |
| 256 | 尾段同一 block | 9.19 → 9.95 | 9.29 → 9.74 |
| 1024 | 每个活跃 AIV1 核各 combine block 跨度之和 | 355.09 → 317.64 | 345.46 → 310.65 |
| 1024 | 尾段同一 block | 8.58 → 7.74 | 8.48 → 8.11 |

BS1024 尾段单 block 的 P95 两次分别从 13.62 升至 14.62 µs、12.58 升至 14.84 µs。融合数据支持该版本缩短 BS1024 的典型 AIV1 combine 时间；EP4 的端到端 P50 持平。用户提供的约 890 µs 是 grouped 基线的 EP64 耗时。
