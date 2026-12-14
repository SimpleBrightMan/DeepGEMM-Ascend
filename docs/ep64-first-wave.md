# EP64 Flash 首波流水实验

只针对 LL A8W4，H=5120、I=2304、384 个路由专家、top-k=6、1 个共享专家，每 rank 输入 1–32 行。默认不开启实验。四种模式保持权重、输入、路由、URMA V0、时钟设置和计数阈值一致。

| DG_EP64_FIRST_WAVE | 模式 | 变化 |
|---:|---|---|
| 0 | base | 原调度 |
| 1 | d1 | AIV0 发布 metadata 后、权重流水前，用一个 FP4 槽暂存第二个路由块的拉取数据。AIV1 跳过这个块的拉取，仍负责回发 |
| 2 | b0 | 仅在 6 个路由 M 块时，首块 GMM2 的 20 个 N 分片与各自前一个 GMM1 任务交换顺序 |
| 3 | both | 同时开启两项 |

块号从 0 开始，跳过空专家。D1 仅接管独占一个 M 块、有效行数不超过 32 的第二块，其他情况保留 AIV1 路径。AIV0 每核最多拉一行，空核也发布进度，MTE3 排在权重覆盖 UB 之前。B0 保持下一块 GMM2 的原有顺序，不引入全核屏障。所有 rank 使用相同模式。

## 从 Windows 手动启动

本地需要 Python 3.10+、Git 和 OpenSSH。先将工作目录切到本 PR 的干净 checkout。首次使用先准备锁定的头文件依赖。单独运行控制脚本只打包 HEAD，不连接任何机器。

```powershell
git submodule update --init -- third-party/deep-jit third-party/magic_enum
python scripts/ep64_first_wave.py
```

把八台裸机的 SSH 目标按节点顺序写进仓库外的文本文件，一行一个，例如 `user@node0`。提前确认本地 OpenSSH 对目标机和跳板的主机密钥及免交互认证均已配置。脚本使用 ProxyJump 转发压缩包到容器，无需在跳板上保存文件、在裸机上换算挂载路径或在容器里访问 GitHub。

下面的变量按现场配置填写。MASTER_ADDR 是所有容器可达的第 0 节点通信地址。若与 SSH 地址相同，可以省略 --master-addr。

```powershell
$nodes = Get-Content ..\ep64-hosts.txt
$jump = 'user@jump-host:port'
$master = 'node0-communication-address'
python scripts/ep64_first_wave.py --run --jump $jump --hosts @nodes --master-addr $master --bs 32
```

默认容器为 `deepep_test`，容器内目录为 `/workspace`。默认环境脚本为 `/usr/local/Ascend/cann-9.3.0.P257/set_env.sh`，解释器为 `/usr/local/python3.12.13/bin/python`。用 `--container`、`--root`、`--env-file`、`--python` 覆盖。容器需具备编译本仓库的 CANN、C++20、torch、torch_npu、msprof 环境，每台 8 张可用 NPU。脚本不会启动、重启或清理容器。

每台主机独立接收并校验同一份源码包，编译当前扩展并验证导入路径。8 台全部成功后才开始集合通信。每次使用独立的节点目录和 JIT 缓存，不改已安装的 wheel。每个 BS 新建一次进程组。默认端口从 29600 开始，每档加 1。可用 `--port` 修改起始端口，`--timeout` 设置各档运行超时秒数。默认开启设备时钟对齐，`--lead-us 0` 可统一关闭。

先跑 `--bs 32`，再用 `--bs 8 16 32 --routing uniform` 验证不均匀路由。可用 `--modes 0 1` 或 `--modes 0 2` 单独验证。对照组 0 必须在首位。复测可用 `--modes 0 3 2 1` 检查候选执行顺序的影响。

## 判读

每档先在两个输入种子上检查 timer 开关两种二进制的 BF16 输出与模式 0 逐位一致，再对每个模式分别做 10 次预热和 30 次 timer-off PMU 采样。另做 10 次 timer-on 预热，导出第 11 次的 CSV 和 JSON。逐位比较仅检验与主线等价性。

本机 `.megamoe-runs/first-wave-*/` 下的 `summary.csv` 是主表。每轮先取 64 个 rank 的最大耗时，再算 P50、P95。delta_us 为当前 P50 减去同 BS 的基线 P50，负数表示更快。每档的 JSON 包含逐轮极差和逐 rank 诊断。节点日志及原始 CSV、JSON 在同一输出目录，完整 msprof 工程保留在各容器的运行目录。不要把含现场配置的 config.json 提交到仓库。

- D1 看 d1_ranks、D1 最晚提交、首个 GMM1 的 WAIT 及首个权重发射领先时间。如果权重推迟而 GMM1 也推迟，不能把领先时间缩短当作收益。
- B0 看 b0_ranks、B0 最后一片发射结束、第一笔和最后一笔 URMA 提交及末个 CQE。balanced 下脚本会核对实际调度，未命中预期将报错。uniform 和 skew 下允许按块回退。
- trace_median 列来自另一次带 timer 的采样，按 rank 汇总中位数。事件时刻相对各 rank 的最早 kernel 起点。发射跨度包含排队，不能直接视作硬件空闲。性能以不带 timer 的整核结果为准。
