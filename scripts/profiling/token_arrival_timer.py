#!/usr/bin/env python3
"""Collect per-token top-k arrival point timestamps (get_system_cycle) for MegaMoE (LL & Normal)
and export compact Perfetto / Chrome Trace JSON (point markers only, no long bars) + CSV summary.

Example:
    DG_MEGA_MOE_TIMER=1 python scripts/profiling/token_arrival_timer.py \
        --num-processes 8 --hidden 5120 --intermediate-hidden 2304 \
        --num-experts 48 --num-topk 6 --num-shared-experts 1 \
        --num-tokens 64 --low-latency 1 --output ./token_timer_out
"""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
CYCLE_TO_US = 1000.0  # Ascend 950DT system cycle = 1 GHz (1000 cycles / us)


def decode_timer_buffer(buf_np, num_tokens, num_topk, num_shared, num_aivs, rank_idx):
    raw = buf_np.view('uint64')
    aiv_starts = raw[:num_aivs]
    aiv_ends = raw[num_aivs:2 * num_aivs]
    valid_starts = aiv_starts[aiv_starts > 0]
    valid_ends = aiv_ends[aiv_ends > 0]
    base_cycle = int(valid_starts.min()) if len(valid_starts) else 0
    end_cycle = int(valid_ends.max()) if len(valid_ends) else base_cycle

    stride = num_topk + 2
    records = []
    body = raw[2 * num_aivs:]
    for tok in range(num_tokens):
        for slot in range(stride):
            idx = (tok * stride + slot) * 2
            cyc = int(body[idx])
            if cyc == 0:
                continue
            meta = int(body[idx + 1])
            aiv_idx = (meta >> 32) & 0xffffffff
            dst_rank = (meta >> 16) & 0xffff
            if slot < num_topk:
                kind = f'k{slot}'
                label = f'tok{tok}_k{slot}'
                cat = f'topk_{slot}'
            elif slot == num_topk:
                kind = 'shared'
                label = f'tok{tok}_shared'
                cat = 'shared'
            else:
                kind = 'all'
                label = f'tok{tok}_ALL'
                cat = 'all_ready'
            records.append({
                'rank': rank_idx,
                'token': tok,
                'slot': slot,
                'kind': kind,
                'label': label,
                'cat': cat,
                'aiv': aiv_idx,
                'core': aiv_idx // 2,
                'sub_aiv': aiv_idx % 2,
                'dst_rank': dst_rank,
                'cycle': cyc,
                'rel_us': (cyc - base_cycle) / CYCLE_TO_US,
            })
    return base_cycle, end_cycle, records


def build_trace_events(base_cycle, end_cycle, records, rank_idx, event_mode='instant', tick_dur_us=0.05):
    pid = f'rank{rank_idx}'
    events = [
        {'ph': 'M', 'name': 'process_name', 'pid': pid, 'tid': 0,
         'args': {'name': f'rank {rank_idx} (token top-k arrivals)'}},
        {'ph': 'i', 's': 'p', 'name': 'kernel_start', 'cat': 'boundary',
         'pid': pid, 'tid': 'summary', 'ts': 0.0, 'args': {'cycle': base_cycle}},
        {'ph': 'i', 's': 'p', 'name': 'kernel_end', 'cat': 'boundary',
         'pid': pid, 'tid': 'summary', 'ts': round((end_cycle - base_cycle) / CYCLE_TO_US, 4),
         'args': {'cycle': end_cycle}},
    ]
    seen_tids = set()
    for r in records:
        tid = f"core{r['core']:02d}_aiv{r['sub_aiv']}"
        if tid not in seen_tids:
            seen_tids.add(tid)
            events.append({
                'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': tid,
                'args': {'name': f"core {r['core']:02d} / AIV{r['sub_aiv']} (aiv={r['aiv']})"},
            })
        ts = round(r['rel_us'], 4)
        args = {
            'token': r['token'],
            'kind': r['kind'],
            'dst_rank': r['dst_rank'],
            'aiv': r['aiv'],
            'cycle': r['cycle'],
            'rel_us': ts,
        }
        if event_mode == 'tick':
            events.append({
                'ph': 'X', 'name': r['label'], 'cat': r['cat'],
                'pid': pid, 'tid': tid, 'ts': ts, 'dur': tick_dur_us, 'args': args,
            })
        else:
            events.append({
                'ph': 'i', 's': 't', 'name': r['label'], 'cat': r['cat'],
                'pid': pid, 'tid': tid, 'ts': ts, 'args': args,
            })
    return events


def worker(local_rank, args):
    os.environ['DG_MEGA_MOE_TIMER'] = '1'
    sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
    import torch
    import torch.distributed as dist
    import deep_gemm
    from deep_gemm.testing.envs import init_dist
    from test_mega_moe import MegaMoECase

    rank, world_size, group = init_dist(local_rank, args.num_processes)
    low_latency = None if args.low_latency == 'auto' else args.low_latency == '1'
    case = MegaMoECase(
        group, args.hidden, args.intermediate_hidden, args.num_experts,
        args.num_topk, max(args.num_tokens, 1), args.num_shared_experts,
        with_baseline=False, routing=args.routing,
    )
    try:
        case.create_inputs(args.num_tokens)
        for _ in range(args.warmups):
            case.run_fused(low_latency=low_latency)
        torch.npu.synchronize()
        dist.barrier(group)

        # Capture one clean timed run
        case.run_fused(low_latency=low_latency)
        torch.npu.synchronize()

        buf, num_tokens, num_topk, num_shared, num_aivs, r_idx, is_ll = deep_gemm._C.get_mega_moe_token_timer()
        base_cycle, end_cycle, records = decode_timer_buffer(
            buf.numpy(), num_tokens, num_topk, num_shared, num_aivs, r_idx)

        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        mode_tag = 'll' if is_ll else 'norm'

        csv_path = out_dir / f'rank_{rank}_{mode_tag}_tokens{num_tokens}.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'rank', 'token', 'slot', 'kind', 'label', 'aiv', 'core', 'sub_aiv', 'dst_rank', 'cycle', 'rel_us'
            ])
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in writer.fieldnames})

        trace_events = build_trace_events(
            base_cycle, end_cycle, records, rank,
            event_mode=args.event_mode, tick_dur_us=args.tick_dur_us)
        trace_path = out_dir / f'rank_{rank}_{mode_tag}_tokens{num_tokens}.json'
        trace_path.write_text(json.dumps({'traceEvents': trace_events, 'displayTimeUnit': 'us'}, separators=(',', ':')))

        if rank == 0:
            kernel_us = (end_cycle - base_cycle) / CYCLE_TO_US
            print(f'[TIMER] mode={mode_tag} rank=0 tokens={num_tokens} kernel={kernel_us:.2f} us '
                  f'events={len(records)} -> {trace_path}', flush=True)
            by_kind = {}
            for r in records:
                by_kind.setdefault(r['kind'], []).append(r['rel_us'])
            for k in sorted(by_kind.keys()):
                vals = sorted(by_kind[k])
                p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
                print(f'  {k:>6s}: n={len(vals):4d} | min={vals[0]:7.2f} us | '
                      f'med={median(vals):7.2f} us | p95={p95:7.2f} us | max={vals[-1]:7.2f} us', flush=True)
        dist.barrier(group)
    finally:
        case.destroy()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description='MegaMoE per-token top-k arrival point timer')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=5120)
    parser.add_argument('--intermediate-hidden', type=int, default=2304)
    parser.add_argument('--num-experts', type=int, default=48)
    parser.add_argument('--num-topk', type=int, default=6)
    parser.add_argument('--num-shared-experts', type=int, default=1)
    parser.add_argument('--num-tokens', type=int, default=64)
    parser.add_argument('--low-latency', choices=('auto', '0', '1'), default='1')
    parser.add_argument('--routing', choices=('uniform', 'skew'), default='uniform')
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--event-mode', choices=('instant', 'tick'), default='instant',
                        help='instant (ph=i zero-width point) or tick (ph=X short marker)')
    parser.add_argument('--tick-dur-us', type=float, default=0.05)
    parser.add_argument('--output', type=str, default='./token_timer_out')
    args = parser.parse_args()

    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)


if __name__ == '__main__':
    main()
