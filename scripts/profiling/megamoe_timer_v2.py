#!/usr/bin/env python3
"""MegaMoE Timer v2 profiler & Perfetto exporter (modeled on lueelu/DeepEP ascend_timer_v2).

Captures per-core [AIC, AIV0, AIV1] stage timelines for BF16 vs MXFP8 LL Combine,
specifically exposing AIV_COMBINE_QUANT (vf_bf16_to_mxfp8), AIV_COMBINE_PUSH_SEND,
and AIV_REDUCE_COMPUTE (vf_combine_reduce_mxfp8 vs vf_combine_reduce).
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import deep_gemm
from deep_gemm.testing.envs import init_dist
from test_mega_moe import MegaMoECase

FIXED_NAMES = [
    "KERNEL_TIMING",
    "AIV_METADATA",
    "AIV_COMBINE_REDUCE",
    "AIV_COMBINE_PUSH_SYNC",
    "AIV_FINAL_PEER_WAIT",
]

DYNAMIC_NAMES = [
    "AIV_DISPATCH_PULL",
    "AIV_SWIGLU_QUANT",
    "AIV_COMBINE_PUSH_LOAD",
    "AIV_COMBINE_QUANT",
    "AIV_COMBINE_PUSH_SEND",
    "AIV_REDUCE_LOAD",
    "AIV_REDUCE_COMPUTE",
    "AIV_REDUCE_STORE",
    "AIC_SHARED_GMM1",
    "AIC_SHARED_GMM2",
    "AIC_ROUTED_GMM1",
    "AIC_ROUTED_GMM2",
]

N_CORES = 96
MAX_DYNAMIC_ITER = 512
ITEMS_PER_CORE = len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER
COUNTERS_PER_CORE_ALIGN = (ITEMS_PER_CORE * 2 + 15) // 16 * 16
TOTAL_COUNTERS = COUNTERS_PER_CORE_ALIGN * N_CORES
DYNAMIC_ITER_PER_CORE_ALIGN = (len(DYNAMIC_NAMES) + 15) // 16 * 16
# Ascend 950DT asc_get_system_cycle() runs at 1000 MHz (1000 cycles / us, matches lueelu/DeepEP CYCLE_TO_US)
TICKS_PER_US = 1000.0
LANE_NAMES = ("AIC", "AIV0", "AIV1")


def parse_buffer(raw: np.ndarray):
    events = []
    min_ts = None
    for core_id in range(N_CORES):
        base = core_id * COUNTERS_PER_CORE_ALIGN
        group_id, lane_id = divmod(core_id, 3)
        lane = LANE_NAMES[lane_id]
        # Fixed events
        for fi, name in enumerate(FIXED_NAMES):
            s = int(raw[base + fi * 2])
            e = int(raw[base + fi * 2 + 1])
            if s > 0 and e > s:
                if min_ts is None or s < min_ts:
                    min_ts = s
                events.append((core_id, group_id, lane, name, 0, s, e))
        # Dynamic events
        cnt_base = TOTAL_COUNTERS + core_id * DYNAMIC_ITER_PER_CORE_ALIGN
        for di, name in enumerate(DYNAMIC_NAMES):
            cnt = min(int(raw[cnt_base + di]), MAX_DYNAMIC_ITER)
            for slot in range(cnt):
                item = len(FIXED_NAMES) + di * MAX_DYNAMIC_ITER + slot
                s = int(raw[base + item * 2])
                e = int(raw[base + item * 2 + 1])
                if s > 0 and e > s:
                    if min_ts is None or s < min_ts:
                        min_ts = s
                    events.append((core_id, group_id, lane, name, slot, s, e))
    return min_ts or 0, events


def export_perfetto_and_csv(raw: np.ndarray, out_dir: Path, tag: str, bs: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    min_ts, events = parse_buffer(raw)

    # 1. CSV
    csv_path = out_dir / f"events_{tag}_bs{bs}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["core_id", "group_id", "lane", "event", "slot", "start_us", "end_us", "dur_us"])
        for core_id, group_id, lane, name, slot, s, e in events:
            su = (s - min_ts) / TICKS_PER_US
            eu = (e - min_ts) / TICKS_PER_US
            w.writerow([core_id, group_id, lane, name, slot, f"{su:.3f}", f"{eu:.3f}", f"{eu - su:.3f}"])

    # 2. Perfetto JSON
    trace_events = []
    for g in range(N_CORES // 3):
        trace_events.append({
            "name": "process_name", "ph": "M", "pid": g, "tid": 0,
            "args": {"name": f"CoreGroup {g:02d}"},
        })
        for li, lname in enumerate(LANE_NAMES):
            trace_events.append({
                "name": "thread_name", "ph": "M", "pid": g, "tid": li,
                "args": {"name": lname},
            })
    for core_id, group_id, lane, name, slot, s, e in events:
        if name == "KERNEL_TIMING":
            continue
        trace_events.append({
            "name": name,
            "cat": lane,
            "ph": "X",
            "ts": (s - min_ts) / TICKS_PER_US,
            "dur": (e - s) / TICKS_PER_US,
            "pid": group_id,
            "tid": core_id % 3,
            "args": {"slot": slot},
        })
    json_path = out_dir / f"trace_{tag}_bs{bs}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"traceEvents": trace_events, "displayTimeUnit": "ns"}, f)

    # 3. Per-event summary stats
    stats = {}
    for _, _, _, name, _, s, e in events:
        dur = (e - s) / TICKS_PER_US
        stats.setdefault(name, []).append(dur)
    per_core_sum = {}
    for core_id, _, _, name, _, s, e in events:
        dur = (e - s) / TICKS_PER_US
        key = (name, core_id)
        per_core_sum[key] = per_core_sum.get(key, 0.0) + dur

    summary = {}
    for name, durs in stats.items():
        arr = np.array(durs, dtype=np.float64)
        core_sums = [v for (n, _), v in per_core_sum.items() if n == name]
        summary[name] = {
            "count": len(durs),
            "mean_us": float(arr.mean()),
            "p95_us": float(np.percentile(arr, 95)),
            "max_core_sum_us": float(max(core_sums)) if core_sums else 0.0,
            "mean_core_sum_us": float(np.mean(core_sums)) if core_sums else 0.0,
        }
    return summary, json_path, csv_path


def print_comparison(bf16_sum: dict, mxfp8_sum: dict, bs: int):
    order = FIXED_NAMES + DYNAMIC_NAMES
    print(f"\n==================== MegaMoE Timer v2 Stage Breakdown (BS={bs}) ====================")
    print(f"{'Stage':<24} | {'BF16 core-sum (us)':>18} | {'MXFP8 core-sum (us)':>19} | {'Diff (us)':>10} | {'MXFP8 cnt':>9}")
    print("-" * 92)
    for name in order:
        b = bf16_sum.get(name)
        m = mxfp8_sum.get(name)
        if b is None and m is None:
            continue
        bv = b["mean_core_sum_us"] if b else 0.0
        mv = m["mean_core_sum_us"] if m else 0.0
        mc = m["count"] if m else 0
        print(f"{name:<24} | {bv:>18.2f} | {mv:>19.2f} | {mv - bv:>+10.2f} | {mc:>9d}")
    print("===================================================================================\n", flush=True)


def worker(local_rank, args):
    rank, world_size, group = init_dist(local_rank, args.num_processes)
    buf_size = deep_gemm._C.get_mega_moe_timer_v2_buffer_size()
    timer_buf = torch.zeros(buf_size, dtype=torch.int64, device="npu")

    base = deep_gemm.SymmBuffer(
        group, args.num_experts, args.num_tokens, args.num_topk,
        args.hidden, args.intermediate_hidden, num_shared_experts=args.num_shared_experts)
    case = MegaMoECase(
        group, args.hidden, args.intermediate_hidden, args.num_experts, args.num_topk,
        args.num_tokens, num_shared_experts=args.num_shared_experts,
        with_baseline=False, base=base, rms_norm=False, routing=args.routing)
    case.create_inputs(args.num_tokens)

    summaries = {}
    for mode, tag in [(0, "bf16"), (1, "mxfp8")]:
        os.environ["DG_LL_FP8_COMBINE"] = str(mode)
        deep_gemm._C.set_mega_moe_timer_v2_buffer(timer_buf)
        # Warmup
        for _ in range(args.warmup):
            timer_buf.zero_()
            case.run_fused(low_latency=True)
        torch.npu.synchronize()
        dist.barrier(group)
        # Capture
        timer_buf.zero_()
        case.run_fused(low_latency=True)
        torch.npu.synchronize()
        raw = timer_buf.cpu().numpy()
        deep_gemm._C.set_mega_moe_timer_v2_buffer(None)
        if rank == 0:
            summary, jp, cp = export_perfetto_and_csv(raw, Path(args.out_dir), tag, args.num_tokens)
            summaries[tag] = summary
            print(f"[Rank 0] Saved {tag} Perfetto JSON: {jp} | CSV: {cp}", flush=True)
        dist.barrier(group)

    if rank == 0:
        print_comparison(summaries["bf16"], summaries["mxfp8"], args.num_tokens)

    case.buffer.destroy()
    base.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-processes", type=int, default=8)
    p.add_argument("--hidden", type=int, default=5120)
    p.add_argument("--intermediate-hidden", type=int, default=2304)
    p.add_argument("--num-experts", type=int, default=48)
    p.add_argument("--num-topk", type=int, default=6)
    p.add_argument("--num-shared-experts", type=int, default=1)
    p.add_argument("--num-tokens", type=int, default=64)
    p.add_argument("--routing", choices=("uniform", "skew"), default="uniform")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out-dir", type=str, default="megamoe_timer_v2_out")
    args = p.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
