# PR #53 · EP64 Flash BS32 首波流水测试

**交给测试会话的任务**　用一台控制机启动一次 EP64、每 rank BS32、balanced 路由的四组对照，跑完后按第 4 节验收并按第 5 节回报。默认只跑这一次。只做测试和分析，保留代码、容器和其他作业的原状。若只要求准备命令，停在本地核对步骤，不加 `--run`。

本次验证两个问题。AIV0 帮忙拉取第二块能否缩短首波等待？首块 GMM2 提前一个任务能否让回发提前并缩短整核耗时？已有的 EP32 单 rank 流水只用于提出假设，**基准取本次同一轮实验里的模式 0**。

## 1. 固定测试条件

Flash LL A8W4，8 台 × 8 NPU，H=5120、I=2304、384 个路由专家、top-k=6、1 个共享专家、activation clamp=10，URMA V0 Combine。块号从 0 开始，按非空专家展开。控制脚本在同一进程组内切换 `DG_EP64_FIRST_WAVE`，无需手工设置环境变量。

| 模式 | 名称 | 改动 | balanced 预期 d1_ranks | balanced 预期 b0_ranks |
|---|---|---|---:|---:|
| 0 | base | 原始调度 | 0 | 0 |
| 1 | d1 | AIV0 在 metadata 后、权重展开前接手 D1。AIV1 继续拉 D0 和后续块，并负责回发 | 64 | 0 |
| 2 | b0 | 把首块 GMM2 的全部 20 个 N 分片各提前一个 GMM1 任务，保持 B1 顺序 | 0 | 64 |
| 3 | both | 同时开启 D1 和 B0 | 64 | 64 |

D1 要求第二块所在专家只占一块且有效行数不超过 32，32 个 AIV0 都要提交进度。B0 要求本 rank 恰好有 6 个路由块。非均衡路由下允许各 rank 按条件回退。

## 2. 选择启动入口

只选一个入口。控制机需有 Python 3.10+ 和 OpenSSH 客户端。下文用 `python3`，Windows 可换成 `python`。所有命令都在**控制机**执行，只启动一个控制脚本。

### A. 已收到离线包，优先用这个入口

离线包由测试负责人单独提供，未放入公开仓库。若收到 `ep64_first_wave.zip`，先在空目录解压得到 `ep64_first_wave.pyz`。若已有 pyz，直接进入它所在的可写目录。这个入口无需 Git、子模块或控制机上的 CANN。

```bash
python3 -m zipfile -e ep64_first_wave.zip .
```

先执行本地检查。以下命令只校验并展开内置源码包，不连接服务器。

```bash
python3 ep64_first_wave.pyz --bs 32 --routing balanced --modes 0 1 2 3
```

本次离线版打印的源码提交应为 `4b5db493aba1982bae0991a99294249bcbf627c0`。后续仅更新本文的提交不会包含在旧包里。核对输出的八台 SSH 目标和顺序。离线版默认直连预配置的八台主机，若与本次分配不一致，用 `--hosts` 后跟八个实际 SSH 目标覆盖，并重新核对。

### B. 只有 PR，没有离线包

在新目录取 [PR #53](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/53) 当前版本。若已有对应的干净 checkout，可从子模块步骤开始。控制器打包本地 HEAD，已跟踪文件有未提交修改时会中止。若工作区已有其他改动，请另外取一份干净源码。

```bash
git clone --no-checkout --depth 1 https://github.com/baimangmang3/DeepGEMM-Ascend-public.git ep64-pr53
cd ep64-pr53
git fetch origin refs/pull/53/head
git switch --detach FETCH_HEAD
git submodule update --init -- third-party/deep-jit third-party/magic_enum
git rev-parse HEAD
python3 scripts/ep64_first_wave.py
```

把八个 SSH 目标写入仓库外的 `../ep64-hosts.txt`，一行一个 `user@host` 或 SSH 别名，按节点 0 至 7 排列，无空行。Linux 使用 LF 换行。源码版需要显式传 `--hosts`。

## 3. 确认环境并执行

- 使用已分配的八台机器。控制机应能通过 `ssh -o BatchMode=yes` 免交互连接各裸机，并能在已有的 `deepep_test` 容器中执行命令。需要跳板时，在启动命令中追加 `--jump user@jump-host:port`。认证使用现场 OpenSSH 配置，文档和日志中不要写入密码。
- 确认每个容器有 8 张可用 NPU、可写的 `/workspace`、可编译本仓库的 CANN 和 C++20 工具链、torch、torch_npu、msprof、tar、sha256sum 和 timeout。脚本在容器内解压，无需换算裸机挂载目录。
- 默认 `--env-file /usr/local/Ascend/cann-9.3.0.P257/set_env.sh`、`--python /usr/local/python3.12.13/bin/python`。现场不同可追加这两个参数及 `--container`、`--root` 覆盖。`--python` 指容器内解释器。
- 默认用首个 SSH 目标去掉用户名后的地址作为 MASTER_ADDR。若使用 SSH 别名、管理网或容器网络不同，请追加 `--master-addr` 和所有容器均可达的节点 0 地址。默认 `--port 29600`，多档 BS 逐档递增。保留默认时钟对齐 `--lead-us 200000`。缺少现场信息时，只向测试负责人确认缺失项。

**只执行下列与入口对应的一条启动命令。** 若需要自定义地址、跳板或环境，把参数附在对应命令末尾。

离线版，Linux 或 Windows

```bash
python3 ep64_first_wave.pyz --run --bs 32 --routing balanced --modes 0 1 2 3
```

源码版，Linux Bash

```bash
mapfile -t nodes < ../ep64-hosts.txt
python3 scripts/ep64_first_wave.py --run --hosts "${nodes[@]}" --bs 32 --routing balanced --modes 0 1 2 3
```

源码版，Windows PowerShell

```powershell
$nodes = Get-Content ..\ep64-hosts.txt
python scripts/ep64_first_wave.py --run --hosts @nodes --bs 32 --routing balanced --modes 0 1 2 3
```

记下**带 `--run` 的命令**打印的 `Output` 路径，本地检查也会创建一个不同目录。脚本先向八台容器发送同一源码包、校验 SHA-256、独立编译并检查扩展导入，再启动集合通信。每次启动使用独立目录和 JIT 缓存。等待控制脚本退出，编译完成或单节点结束都不代表全组完成。

## 4. 验收与分析

1. **正确性**。控制脚本应以 0 退出，八个节点均已回收结果。worker 先对两个输入种子、所有模式、timer 开关两种二进制检查 BF16 有限值和与模式 0 逐位一致性，性能采样和 trace 后再次对比输出。这里检查与原调度等价性，未使用独立数学参考。
2. **覆盖率**。检查 `summary.csv` 有 BS32 的 base、d1、b0、both 四行，`d1_ranks` 和 `b0_ranks` 与第 1 节表格一致。每组应有 64 份 `*_msprof.csv`、64 份 `*_timer.csv` 和 64 份 `*_timer.json`。每个 PMU CSV 有 30 行采样。trace 的 `metadata.timer_protocol` 应为 11，启用对齐时同一模式下 64 份 `clock_alignment.reference_cycle` 应一致。
3. **性能**。每组先预热 10 次，再采集 30 次关闭 timer 的融合 kernel 耗时。每轮取 64 个 rank 的最大值，再对这 30 个值求 P50、P95。`delta_us` 等于本组 P50 减 base 的 P50，负值表示更快。将 both 与表现最好的单项比较，判断叠加是否划算。P50 改善但 P95 退化时如实报告。
4. **流水证据**。另做 10 次 timer-on 预热，导出第 11 次。`summary.csv` 中 `trace_median_` 开头的列是这次单独采样的跨 rank 中位数，时间相对各 rank 的 kernel 起点。D1 看 `d1_last_submit_us`、`first_gmm1_wait_us`、`first_gmm1_start_us` 和 `first_weight_lead_us`。若只有权重发射变晚，领先量缩短不能证明反压减少。B0 看 `b0_last_issue_us`、`first_urma_submit_us`、`last_urma_submit_us` 和 `last_cqe_us`。首发提前也要检查尾部是否推迟。ISSUE 是标量发射记录，AIC WAIT 请查原始 CSV，部分事件在 JSON 中隐藏。

下列可选检查可在本次 `Output` 目录中保存为 `check_bs32.py`，用 `python3 check_bs32.py` 执行。适用于上面的完整四组 balanced 测试。

```python
import csv
import json
from pathlib import Path

cfg = json.loads(Path("config.json").read_bytes())
assert cfg["run"] and cfg["bs"] == [32] and cfg["routing"] == "balanced"
with open("summary.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 4 and all(r["bs"] == "32" for r in rows)
by_mode = {r["mode"]: r for r in rows}
for mode, name in enumerate(("base", "d1", "b0", "both")):
    r = by_mode[name]
    assert (int(r["d1_ranks"]), int(r["b0_ranks"])) == (64 * (mode & 1), 64 * (mode >> 1)), name
    refs = set()
    for rank in range(64):
        d = Path(f"node{rank // 8}/bs32/{mode}")
        stem = f"rank{rank:04d}"
        with (d / f"{stem}_msprof.csv").open(newline="") as f:
            assert [int(x["iteration"]) for x in csv.DictReader(f)] == list(range(1, 31)), (d, rank)
        assert (d / f"{stem}_timer.csv").stat().st_size > 0
        meta = json.loads((d / f"{stem}_timer.json").read_bytes())["metadata"]
        assert meta["timer_protocol"] == 11 and meta["kernel_span_us"] > 0
        if cfg["lead_us"]:
            refs.add(meta["clock_alignment"]["reference_cycle"])
    if cfg["lead_us"]:
        assert len(refs) == 1 and None not in refs, (name, refs)
    print(name, "64/64", "P50", r["p50_us"], "P95", r["p95_us"], "delta", r["delta_us"])
```

## 5. 回传结果

在测试会话中给出本次源码提交、路由、BS、时钟设置、正确性结论和结果目录。附上 `summary.csv` 及 `bs32_base.json`、`bs32_d1.json`、`bs32_b0.json`、`bs32_both.json`。这些汇总 JSON 包含每轮最慢 rank、极差和逐 rank 诊断。需要复盘时取同一 rank 的四组原始 trace，例如 `node0/bs32/0/rank0000_timer.csv` 和同名 JSON。保留其他 rank 的原件。`config.json` 和日志可能包含现场地址，仅在本地核对，分享前脱敏。

| 模式 | BF16 对比 | D1 / B0 命中 rank 数 | P50 µs | P95 µs | ΔP50 µs | 关键流水变化 |
|---|---|---|---:|---:|---:|---|
| base | | | | | | |
| d1 | | | | | | |
| b0 | | | | | | |
| both | | | | | | |

分别给出 D1、B0 和组合的结论，标明是否缩短整核耗时、是否有尾延迟代价。单次波动较小时保留“不确定”结论。需要复测时，可用 `--modes 0 3 2 1` 改变候选顺序，或单独跑 `--bs 8 16 32 --routing uniform`。不同轮次、不同路由分开汇报。

## 6. 失败时如何定位

| 现象 | 首先检查 |
|---|---|
| 只有源码包和 config.json | 确认使用了 `--run`，并打开了正确的 Output 目录 |
| SSH、拷贝、编译或导入失败 | `nodeN-build.log` 内首条错误、容器目录、CANN 环境和 Python 版本 |
| 集合通信超时或时钟对齐失败 | `nodeN-worker.log`、节点顺序、容器可达的 MASTER_ADDR 和端口。单独关闭对齐的诊断结果不得混入默认成绩 |
| BF16 不一致、调度未命中或采样缺失 | 记录节点、rank、模式、seed、timer 状态与首条异常，保留本轮目录。不要把不完整结果当成性能结论 |
| 计算已结束但回收失败 | `nodeN-collect.log` 和容器中的 `<root>/<本次输出目录名>/nodeN/results/`。优先保留已有结果，避免重复启动 |

默认每档超时 3600 秒。若发生故障，先确认本次其他节点的 worker 是否已退出，再决定是否复跑。反馈失败阶段、已完成的模式和脱敏后的报错，不重启容器或终止其他任务。
