"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 8
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
]
DYNAMIC_NAMES_V5 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV_COMBINE_LOAD_ISSUE', 'AIV_COMBINE_QUANT_ISSUE', 'AIV_COMBINE_PUSH_ISSUE',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_QUANT_READY_WAIT', 'AIV_COMBINE_QUANT_VECTOR',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
]
BLOCK_SEND = 'AIV_COMBINE_BLOCK'
BLOCK_DISPATCH = 'AIV_DISPATCH_BLOCK'
TILE_LEAD = 'AIV_COMBINE_TILE_LEAD'
BLOCK_FAMILIES = {BLOCK_SEND, BLOCK_DISPATCH, TILE_LEAD}
DYNAMIC_NAMES_V6 = [BLOCK_SEND if name == 'AIV_COMBINE_ISSUE' else name for name in DYNAMIC_NAMES_V5]
V7_FAMILIES = {'AIV_DISPATCH_ISSUE': BLOCK_DISPATCH, 'AIV_SWIGLU_ISSUE': 'AIV_SWIGLU_TILE',
               'AIV_SHARED_SWIGLU_ISSUE': 'AIV_SHARED_SWIGLU_TILE'}
DYNAMIC_NAMES_V7 = [V7_FAMILIES.get(name, name) for name in DYNAMIC_NAMES_V6]
DYNAMIC_NAMES = [TILE_LEAD if name == 'AIV_COMBINE_LOAD_ISSUE' else
                 'AIV_COMBINE_TILE_META' if name == 'AIV_COMBINE_QUANT_ISSUE' else name for name in DYNAMIC_NAMES_V7]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
TOTAL_BUFFER_SIZE = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {
    'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
}
COMBINE_TRACKS = {
    TILE_LEAD: (1, 'first to all N-tiles ready'),
    BLOCK_DISPATCH: (11, 'M block dispatch complete'),
    'AIV_SWIGLU_TILE': (12, 'SwiGLU tile complete'),
    'AIV_SHARED_SWIGLU_TILE': (12, 'SwiGLU tile complete'),
    BLOCK_SEND: (5, 'M block send complete'),
    'AIV_COMBINE_LOAD_ISSUE': (1, 'sender load'),
    'AIV_COMBINE_QUANT_ISSUE': (3, 'quantize issue'),
    'AIV_COMBINE_QUANT_VECTOR': (4, 'quantize completion'),
    'AIV_COMBINE_PUSH_ISSUE': (5, 'matrix-row send'),
    'AIV_COMBINE_RECV_ISSUE': (6, 'receiver load'),
    'AIV_COMBINE_DEQUANT_REDUCE_ISSUE': (8, 'dequantize/reduce issue'),
    'AIV_COMBINE_REDUCE_VECTOR': (9, 'reduce completion'),
    'AIV_COMBINE_WRITEBACK_ISSUE': (10, 'output writeback'),
}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family == TILE_LEAD:
        return 'tile_ready_window'
    if family == BLOCK_DISPATCH or family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
        return 'mte3_completion'
    if family == BLOCK_SEND:
        return 'block_send_completion'
    if family.endswith('_VECTOR'):
        return 'diagnostic_vector_completion'
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    return 'scalar_envelope'


def decode(raw, rank=0):
    if len(raw) != TOTAL_BUFFER_SIZE:
        raise ValueError(f'rank {rank}: expected {TOTAL_BUFFER_SIZE} int64 values for timer v{TIMER_PROTOCOL_VERSION}, got {len(raw)}')
    version = int(raw[VERSION_OFFSET])
    if version not in (5, 6, 7, TIMER_PROTOCOL_VERSION):
        raise ValueError(f'rank {rank}: unsupported timer version {version}')
    dynamic_names = {5: DYNAMIC_NAMES_V5, 6: DYNAMIC_NAMES_V6, 7: DYNAMIC_NAMES_V7, 8: DYNAMIC_NAMES}[version]
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * COUNTERS_PER_CORE
        count_base = N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE
        lane_version = int(raw[base + VERSION_OFFSET])
        if lane_version != version:
            raise ValueError(f'rank {rank} lane {lane}: timer version {lane_version}, expected {version}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith('AIV_'):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            events.append((rank, core, LANES[lane_idx], family, index, start, end))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(dynamic_names):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index, optional=family in BLOCK_FAMILIES)
    return events


def export_trace(raw, directory, rank=0, file_tag=''):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    events = decode(raw, rank)
    version = int(raw[VERSION_OFFSET])
    early_tiles = {}
    if version >= 8:
        meta = 2 * (len(FIXED_NAMES) + DYNAMIC_NAMES.index('AIV_COMBINE_TILE_META') * MAX_DYNAMIC_ITER)
        for _, core, lane, family, block, _, _ in events:
            if family == TILE_LEAD:
                n = int(raw[(core * len(LANES) + LANES.index(lane)) * COUNTERS_PER_CORE + meta + 2 * block])
                if not 0 <= n < 20:
                    raise ValueError(f'rank {rank} core {core} block {block}: invalid early tile count {n}')
                early_tiles[core, block] = n
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer' + (f'_{file_tag}' if file_tag else '')
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        header = ('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle', 'category')
        if version >= 6:
            header += ('pool_m_block',)
        if version >= 7:
            header += ('timer_protocol',)
        if version >= 8:
            header += ('early_quant_tiles',)
        writer.writerow(header)
        for event in events:
            row = (*event, category(event[3]))
            if version >= 6:
                row += (event[4] if event[3] in BLOCK_FAMILIES else '',)
            if version >= 7:
                row += (version,)
            if version >= 8:
                row += (early_tiles[event[1], event[4]] if event[3] == TILE_LEAD else '',)
            writer.writerow(row)

    write_trace_json(events, directory / f'{stem}.json', rank, version, early_tiles)
    return len(events)


def write_trace_json(events, path, rank, version=TIMER_PROTOCOL_VERSION, early_tiles=None):
    """One viewer process per physical core, three main threads followed by optional detail tracks."""
    origin = min(event[-2] for event in events)
    cores = N_CORE_COUNT // len(LANES)
    slots = 1 + max(slot for slot, _ in COMBINE_TRACKS.values())
    stride = 1 + len(LANES) * slots

    def track_ids(core, lane_index, slot=0):
        pid = (1 + rank * cores + core) * stride
        # Reserve the first three thread IDs for the three main lanes.
        order = lane_index if slot == 0 else len(LANES) + lane_index * (slots - 1) + slot - 1
        return pid, pid + 1 + order

    with path.open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        separator = ''

        def write_event(record):
            nonlocal separator
            out.write(separator)
            separator = ','
            json.dump(record, out, separators=(',', ':'))

        def metadata(kind, pid, tid, **args):
            write_event(dict(ph='M', name=kind, pid=pid, tid=tid, args=args))

        tracks = {(core, lane_index, 0, lane) for core in range(cores) for lane_index, lane in enumerate(LANES)}
        for _, core, lane, family, *_ in events:
            if family in COMBINE_TRACKS:
                slot, label = COMBINE_TRACKS[family]
                tracks.add((core, LANES.index(lane), slot, f'Detail · {lane} · {slot:02d} {label}'))
        for core in range(cores):
            pid, _ = track_ids(core, 0)
            metadata('process_name', pid, 0, name=f'Rank {rank:04d} · AI Core {core:02d}')
            metadata('process_sort_index', pid, 0, sort_index=rank * cores + core)
        for core, lane_index, slot, label in sorted(tracks, key=lambda t: track_ids(*t[:3])):
            pid, tid = track_ids(core, lane_index, slot)
            metadata('thread_name', pid, tid, name=label)
            metadata('thread_sort_index', pid, tid, sort_index=tid - pid - 1)
        visible_count = 0
        for _, core, lane, family, index, start, end in events:
            if family == 'KERNEL_TIMING' or family.endswith('_WAIT'):
                continue
            name = family if index < 0 else f'{family}_{index}'
            track = COMBINE_TRACKS.get(family, (0, ''))[0]
            pid, tid = track_ids(core, LANES.index(lane), track)
            args = dict(event_family=family, lane_iteration=index) if track else {}
            if family in BLOCK_FAMILIES:
                args = dict(event_family=family, pool_m_block=index)
            if family == TILE_LEAD and early_tiles is not None:
                args['early_quant_tiles'] = early_tiles[core, index]
            write_event(dict(ph='X', name=name, cat=category(family), pid=pid, tid=tid, args=args,
                             ts=(start - origin) / CYCLES_PER_US, dur=(end - start) / CYCLES_PER_US))
            visible_count += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=version, cycles_per_us=CYCLES_PER_US,
                       rank=rank, origin_cycle=origin, clock='rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       vector_completion='Diagnostic PIPE_V -> PIPE_S wait after draining dependencies; serializes overlap',
                       index='Dispatch/combine BLOCK intervals use the rank-local pool M-block ID; other events use lane-local sequence'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return visible_count


def regroup_csv(path, out_dir):
    events = []
    early_tiles = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        version = 6 if 'pool_m_block' in (reader.fieldnames or ()) else 5
        for row in reader:
            if 'timer_protocol' in row:
                version = int(row['timer_protocol'])
            events.append((int(row['rank']), int(row['core']), row['lane'], row['family'],
                           int(row['local_index']), int(row['start_cycle']), int(row['end_cycle'])))
            if row['family'] == TILE_LEAD:
                early_tiles[int(row['core']), int(row['local_index'])] = int(row['early_quant_tiles'])
    if not events or len({event[0] for event in events}) != 1:
        raise ValueError('Expected a nonempty, single-rank timer CSV')
    out_dir.mkdir(parents=True, exist_ok=True)
    return write_trace_json(events, out_dir / path.with_suffix('.json').name, events[0][0], version, early_tiles)


def main():
    parser = argparse.ArgumentParser(description='Export a core-grouped trace from a timer v5-v8 buffer or its cycle CSV')
    parser.add_argument('raw', type=Path, help='little-endian int64 snapshot or rank timer .csv')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    if args.raw.suffix.lower() == '.csv':
        print(f'{regroup_csv(args.raw, args.out_dir)} events written to {args.out_dir}')
        return
    if args.raw.stat().st_size != TOTAL_BUFFER_SIZE * 8:
        parser.error(f'expected exactly {TOTAL_BUFFER_SIZE * 8} bytes for protocol v{TIMER_PROTOCOL_VERSION}')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, TOTAL_BUFFER_SIZE)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
