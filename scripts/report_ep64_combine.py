"""Summarize the latest EP64 MXFP8 captures for BS256 and BS1024, on CPU."""

import argparse
import csv
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import tempfile


BATCHES = (256, 1024)
MODES = ('bf16', 'mxfp8')
LANES = ('AIC', 'AIV0', 'AIV1')
RANKS = set(range(64))
SEND, REDUCE = 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE'
BLOCK = 'AIV_COMBINE_BLOCK'
TILE_LEAD = 'AIV_COMBINE_TILE_LEAD'
KERNEL = 'KERNEL_TIMING'
STAMP = r'\d{8}_\d{6}(?:_\d+)?'
LIMIT = 60_000  # Leave room for comment formatting and CRLF conversion.


def find_runs(root):
    """Index directory names, not every event file on the shared filesystem."""
    runs = {}
    for d in root.iterdir():
        if not d.is_dir():
            continue
        if re.fullmatch(STAMP, d.name):
            folders = {}
            for mode in MODES:
                for kind in ('timer', 'samples'):
                    folders[mode, kind] = sorted(d.glob(f'{mode}_{kind}_node*_{d.name}'))
            if any(folders[m, 'timer'] for m in MODES):
                runs[d.name] = (d, folders)
        else:
            # Older shared-disk launcher: timer_bf16_uniform_<stamp>/case.../rank*_timer.csv
            match = re.fullmatch(r'timer_(bf16|mxfp8)_(uniform|balanced|skew)_(' + STAMP + ')', d.name)
            if match:
                mode, routing, stamp = match.groups()
                _, folders = runs.setdefault(f'{stamp}-{routing}', (root, {}))
                folders[mode, 'timer'] = [d]
    return runs


def inventory(folders, kind):
    files = {}
    label = 'timer' if kind == 'timer' else 'msprof'
    pattern = re.compile(r'rank(\d+)_' + label + r'(?:_[\w-]+)?\.(csv|json)$')
    for mode in MODES:
        for folder in folders.get((mode, kind), []):
            node = re.search(r'_node(\d+)_', folder.name)
            for case in folder.glob('case*_bs*_shared1'):
                match = re.fullmatch(r'case\d+_bs(256|1024)_shared1', case.name)
                if not match:
                    continue
                bs = int(match[1])
                for path in case.glob(f'rank*_{label}*'):
                    m = pattern.fullmatch(path.name)
                    if not m or (kind == 'samples' and m[2] != 'csv') or not path.stat().st_size:
                        continue
                    rank = int(m[1])
                    if rank not in RANKS or (node and int(node[1]) != rank // 8):
                        raise ValueError(f'Unexpected rank/node in {path}')
                    options = files.setdefault((bs, mode, rank), {})
                    if m[2] in options:
                        raise ValueError(f'Ambiguous {bs}/{mode}/rank{rank}: {options[m[2]]} and {path}')
                    options[m[2]] = path
    return files


def choose_runs(root, requested):
    runs = find_runs(root)
    if requested and requested not in runs:
        raise ValueError(f'No timer run {requested!r} in {root}')
    selected, fallback, inspected = {}, {}, []
    for name in [requested] if requested else sorted(runs, reverse=True):
        directory, folders = runs[name]
        files = inventory(folders, 'timer')
        result = (name, directory, folders, files)
        counts = {}
        for bs in BATCHES:
            counts[bs] = sum((bs, 'mxfp8', r) in files for r in RANKS)
            if counts[bs]:
                fallback.setdefault(bs, result)
                if requested or counts[bs] == 64:
                    selected.setdefault(bs, result)
        inspected.append((name, counts))
        if len(selected) == len(BATCHES):
            break
    for bs, result in fallback.items():
        selected.setdefault(bs, result)
    return selected, inspected


def csv_events(path, rank):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        names = next(reader, [])
        idx = [names.index(k) for k in ('rank', 'core', 'lane', 'family', 'start_cycle', 'end_cycle')]
        block_col = names.index('pool_m_block') if 'pool_m_block' in names else None
        early_col = names.index('early_quant_tiles') if 'early_quant_tiles' in names else None
        yield 8 if early_col is not None else 7 if 'timer_protocol' in names else 6 if block_col is not None else 5
        for row in reader:
            r, core, lane, family, start, end = (row[i] for i in idx)
            if int(r) != rank:
                raise ValueError(f'CSV contains rank {r}, expected {rank}')
            block = int(row[block_col]) if family == BLOCK and block_col is not None else None
            early = int(row[early_col]) if family == TILE_LEAD and early_col is not None else None
            yield int(core), lane, family, int(start), int(end), block, early


def json_events(path, rank):
    with path.open(encoding='utf-8') as f:
        data = json.load(f)
    meta = data['metadata']
    if 'rank' in meta and int(meta['rank']) != rank:
        raise ValueError('JSON rank mismatch')
    if meta.get('cycles_per_us') != 1000:
        raise ValueError('Unsupported clock scale')
    yield meta.get('timer_protocol', 5)
    events = data['traceEvents']
    processes, threads = {}, {}
    for e in events:
        if e['ph'] != 'M':
            continue
        if e['name'] == 'process_name':
            m = re.fullmatch(r'Rank (\d+) · AI Core (\d+)', e['args']['name'])
            if m:
                if int(m[1]) != rank:
                    raise ValueError('JSON process rank mismatch')
                processes[e['pid']] = int(m[2])
        elif e['name'] == 'thread_name':
            threads[e['pid'], e['tid']] = e['args']['name']
    tracks = {}
    for (pid, tid), name in threads.items():
        lane = re.search(r'\b(AIC|AIV[01])\b', name)
        if pid in processes and lane:
            tracks[pid, tid] = processes[pid], lane[1]
        elif lane and pid == rank:
            old = re.match(r'(AIC|AIV[01]) (\d+)', name)
            if old:
                tracks[pid, tid] = int(old[2]), old[1]
    if len(set(tracks.values())) != 96:
        raise ValueError('JSON does not declare all 96 lanes')
    for e in events:
        if e['ph'] == 'X':
            core, lane = tracks[e['pid'], e['tid']]
            family = e.get('args', {}).get('event_family') or re.sub(r'_\d+$', '', e['name'])
            start = round(e['ts'] * 1000)
            block = e.get('args', {}).get('pool_m_block') if family == BLOCK else None
            yield core, lane, family, start, start + round(e['dur'] * 1000), block, e.get('args', {}).get('early_quant_tiles')


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def length(intervals):
    return sum(b - a for a, b in intervals)


def read_rank(path, rank):
    # Per-family fields: count, sum of durations, first start, last end (cycles).
    lanes = {(core, lane): {} for core in range(32) for lane in LANES}
    ranges = [defaultdict(list) for _ in range(32)]
    events = csv_events(path, rank) if path.suffix == '.csv' else json_events(path, rank)
    block_capture = next(events) >= 6
    blocks = {}
    tile_lead = []
    for core, lane, family, start, end, block, early in events:
        if end < start or start < 0 or (core, lane) not in lanes:
            raise ValueError('Invalid interval or lane')
        stats = lanes[core, lane].setdefault(family, [0, 0, start, end])
        stats[0] += 1
        stats[1] += end - start
        stats[2], stats[3] = min(stats[2], start), max(stats[3], end)
        if family == TILE_LEAD:
            if lane != 'AIV1' or not isinstance(early, int) or not 0 <= early < 20:
                raise ValueError('Invalid early quantization count')
            tile_lead.append((early, (end-start)/1000))
        if family == BLOCK:
            if lane != 'AIV1' or not isinstance(block, int) or block < 0:
                raise ValueError('Invalid sender block ID or lane')
            mask, first, last = blocks.get(block, (0, start, end))
            if mask & (1 << core):
                raise ValueError(f'Duplicate sender block {block} on core {core}')
            blocks[block] = mask | (1 << core), min(first, start), max(last, end)
        if lane == 'AIV1' and family != KERNEL:
            group = 'parent' if family in (SEND, REDUCE) else 'wait' if family.endswith('_WAIT') else 'other'
            ranges[core][group].append((start, end))
    envelopes = [families[KERNEL] for families in lanes.values() if KERNEL in families]
    full = len(envelopes) == 96
    if (path.suffix == '.csv' or envelopes) and not full:
        raise ValueError(f'Only {len(envelopes)}/96 kernel envelopes')
    if full:
        for families in lanes.values():
            count, _, start, end = families[KERNEL]
            if count != 1 or any(s[2] < start or s[3] > end for s in families.values()):
                raise ValueError('Duplicate envelope or event outside kernel')
    origin = min((s[2] for families in lanes.values() for s in families.values()), default=0)
    for c in range(32):
        groups = ranges[c]
        wait = merged(groups['wait'])
        metrics = {'reduce_issue': lanes[c, 'AIV1'].get(REDUCE, (0, 0))[1]}
        if full:
            wall = lanes[c, 'AIV1'][KERNEL][1]
            metrics.update(wall=wall, waits=length(wait))
        if block_capture:
            metrics['send_block'] = lanes[c, 'AIV1'].get(BLOCK, (0, 0))[1]
        else:
            parent = merged(groups['parent'])
            metrics.update(parent=length(parent), send_issue=lanes[c, 'AIV1'].get(SEND, (0, 0))[1])
            if full:
                union = merged(parent + wait)
                metrics.update(
                    parent_less_wait=length(union) - length(wait),
                    uncovered=wall - length(merged(union + groups['other'])),
                )
        send = lanes[c, 'AIV1'].get(BLOCK if block_capture else SEND)
        if send:
            metrics['block_span' if block_capture else 'send_span'] = send[3] - send[2]
            if full:
                metrics['post_block' if block_capture else 'post_send'] = lanes[c, 'AIV1'][KERNEL][3] - send[3]
        lanes[c, 'metrics'] = metrics
    lanes['blocks'] = blocks if block_capture else None
    lanes['tile_lead'] = tile_lead
    return lanes, origin, full


def percentile(values, q):
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lo = int(x)
    return ordered[lo] + (x - lo) * (ordered[math.ceil(x)] - ordered[lo])


def fmt(x):
    return '-' if x is None else f'{x:.3f}'


def ranks_text(ranks):
    return ','.join(str(r) for r in sorted(ranks)) or '-'


def read_samples(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [int(row['iteration']) for row in rows] != list(range(1, 31)):
        raise ValueError('Expected iterations 1..30')
    values = [float(row['duration_us']) for row in rows]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('Invalid msprof duration')
    return values


def report_samples(out, samples, bs, issues, modes=MODES):
    both = {}
    for mode in modes:
        by_rank = {}
        for r in sorted(RANKS):
            p = samples.get((bs, mode, r), {}).get('csv')
            if p:
                try:
                    by_rank[r] = read_samples(p)
                except (OSError, ValueError, KeyError, csv.Error) as e:
                    issues.append(f'{p.name}: {e}')
        both[mode] = by_rank
    paired = sorted(set.intersection(*(set(both[m]) for m in modes)))
    out.append(
        f'MSPROF timer-off, 30 launches. Common ranks={len(paired)}/64; missing={ranks_text(RANKS - set(paired))}'
    )
    if not paired:
        return
    out.append(
        'mode rankMean rankMeanRange iterMaxP50 iterMaxP95 iterMaxP99 iterRangeP50 iterRangeP95 worstRange iter fastRank slowRank'
    )
    for mode in modes:
        data = both[mode]
        rank_means = [mean(data[r]) for r in paired]
        maxima, spreads = [], []
        for i in range(30):
            vals = [data[r][i] for r in paired]
            maxima.append(max(vals))
            spreads.append(max(vals) - min(vals))
        worst = spreads.index(max(spreads))
        out.append(
            ' '.join(
                [
                    mode,
                    *map(
                        fmt,
                        [
                            mean(rank_means),
                            max(rank_means) - min(rank_means),
                            *(percentile(maxima, q) for q in (0.5, 0.95, 0.99)),
                            percentile(spreads, 0.5),
                            percentile(spreads, 0.95),
                            max(spreads),
                        ],
                    ),
                    str(worst + 1),
                    str(min(paired, key=lambda r: data[r][worst])),
                    str(max(paired, key=lambda r: data[r][worst])),
                ]
            )
        )


def analyze(bs, traces, samples, directory, run):
    out = [f'===== BS{bs} run={run} =====']
    issues = []
    # Retain the comparison for historical paired captures.
    mx_ranks = {r for r in RANKS if (bs, 'mxfp8', r) in traces}
    modes = MODES if mx_ranks and all((bs, 'bf16', r) in traces for r in mx_ranks) else ('mxfp8',)
    comparison = len(modes) == 2
    report_samples(out, samples, bs, issues, modes)
    data = {mode: {} for mode in modes}
    for mode in modes:
        counts = defaultdict(int)
        for r in sorted(RANKS):
            options = traces.get((bs, mode, r), {})
            for ext in ('csv', 'json'):
                if ext not in options:
                    continue
                p = options[ext]
                try:
                    lanes, origin, full = read_rank(p, r)
                except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as e:
                    issues.append(f'{p.name}: {e}')
                    continue
                data[mode][r] = lanes, origin, full
                counts[ext if full else 'json-visible-only'] += 1
                break
        out.append(f'{mode} trace sources={dict(counts)}; missing ranks={ranks_text(RANKS - data[mode].keys())}')
        tag = run.split('-')[0]
        log = directory / f'{mode}_node0_{tag}.log'
        if '-' in run:  # older launcher
            log = directory / f'ep64_{mode}_{run.split("-", 1)[1]}_node0_{tag}.log'
        if log.is_file():
            with log.open(errors='replace') as f:
                for line in f:
                    if re.search(r'\btokens=\s*' + str(bs) + r'\b', line):
                        out.append(f'{mode} node0: {line.strip()[:650]}')
                        break
    paired = sorted(set.intersection(*(set(data[m]) for m in modes)))
    coverage = 'paired' if comparison else 'MXFP8'
    out.append(f'TRACE {coverage} ranks={len(paired)}/64; file errors/fallbacks={len(issues)}')
    out.extend('! ' + s[:240] for s in issues[:8])
    if not paired:
        return out
    keys = [(r, c) for r in paired for c in range(32)]

    def lane(mode, r, c, kind):
        return data[mode][r][0][c, kind]

    def sender(mode, rank):
        return BLOCK if data[mode][rank][0]['blocks'] is not None else SEND

    vector_ranks = {}
    workloads = {}
    for mode in modes:
        vector_ranks[mode] = {
            r
            for r in paired
            if any(
                'AIV_COMBINE_REDUCE_VECTOR' in lane(mode, r, c, kind)
                or 'AIV_COMBINE_QUANT_VECTOR' in lane(mode, r, c, kind)
                for c in range(32)
                for kind in ('AIV0', 'AIV1')
            )
        }
        workloads[mode] = {
            r: sum(lane(mode, r, c, 'AIV1').get(sender(mode, r), (0,))[0] for c in range(32)) for r in paired
        }
        block_times = [
            (last - first, r, block, first, last, mask)
            for r in paired
            for block, (mask, first, last) in (data[mode][r][0]['blocks'] or {}).items()
        ]
        if block_times:
            lead = [v for rank in paired for v in data[mode][rank][0]['tile_lead']]
            if lead:
                early, windows = zip(*lead)
                out.append(f'{mode} tile_quant: coreBlocks={len(lead)} withEarly={sum(n>0 for n in early)} '
                           f'earlyTilesMean={mean(early):.2f}/20 earlyTilesP50={percentile(early,.5):.1f} '
                           f'firstToAllReadyUsP50={percentile(windows,.5):.3f} firstToAllReadyUsP95={percentile(windows,.95):.3f}')
                out.append('Early tiles were submitted before this core first observed all 20 FIX tiles ready; this counts issue, not Vector completion.')
            milestones = defaultdict(list)
            send_by_half = defaultdict(list)
            for rank in paired:
                lanes, origin, full = data[mode][rank]
                blocks = lanes['blocks']
                if blocks is not None:
                    send_by_half[(rank % 8) // 4].append(
                        mean(lanes[c, 'metrics']['send_block'] for c in range(32)) / 1000
                    )
                if not full or not blocks or 0 not in blocks:
                    continue
                starts = [
                    lanes[c, 'AIC']['AIC_GMM2_ISSUE'][2] for c in range(32) if 'AIC_GMM2_ISSUE' in lanes[c, 'AIC']
                ]
                if starts:
                    milestones['first_gmm2_issue'].append((min(starts) - origin) / 1000)
                milestones['block0_ready'].append((blocks[0][1] - origin) / 1000)
                milestones['block0_send_done'].append((blocks[0][2] - origin) / 1000)
                milestones['all_send_done'].append((max(b[2] for b in blocks.values()) - origin) / 1000)
            for half, times in sorted(send_by_half.items()):
                out.append(
                    f'{mode} local_rank={4 * half}-{4 * half + 3}: n={len(times)} ranks, '
                    f'sum of sender block windows us/lane, rankMean={mean(times):.3f} rankP95={percentile(times, 0.95):.3f}'
                )
            for label, times in milestones.items():
                out.append(
                    f'{mode} {label}: n={len(times)} rank-local us from kernel origin, '
                    f'p50={percentile(times, 0.5):.3f} p95={percentile(times, 0.95):.3f}'
                )
            cycles, r, block, first, last, mask = max(block_times)
            us = [t[0] / 1000 for t in block_times]
            origin = data[mode][r][1]
            out.append(
                f'{mode} M-block elapsed, first observed ready to last sender MTE3 completion on the same rank: '
                f'n={len(us)} mean={mean(us):.3f} p50={percentile(us, 0.5):.3f} p95={percentile(us, 0.95):.3f} '
                f'max={cycles / 1000:.3f} us (rank={r} block={block} active_cores={bin(mask).count("1")} '
                f'ready_us={(first - origin) / 1000:.3f} done_us={(last - origin) / 1000:.3f})'
            )
        rows = sum(n for r, n in workloads[mode].items() if sender(mode, r) == SEND)
        core_blocks = sum(n for r, n in workloads[mode].items() if sender(mode, r) == BLOCK)
        out.append(
            f'{mode}: optional vector diagnostics on {len(vector_ranks[mode])}/{len(paired)} ranks; '
            f'v5 row-issue records={rows}, completed sender core-block records={core_blocks}.'
        )
    if comparison:
        diff = vector_ranks['bf16'] ^ vector_ranks['mxfp8']
        if diff:
            out.append(
                f'! Completion instrumentation differs on ranks {ranks_text(diff)}; timer-on deltas are confounded.'
            )
        unequal = {
            r
            for r in paired
            if sender('bf16', r) == sender('mxfp8', r) and workloads['bf16'][r] != workloads['mxfp8'][r]
        }
        if unequal:
            out.append(
                f'! Routed send counts differ across modes on ranks {ranks_text(unequal)}; compare per-call costs.'
            )
        out.append(
            'AIV1 same rank/core pairs, us/lane. metric n BFmean MXmean delta(MX-BF) delta% BFp95 MXp95 pairedDeltaP95'
        )
    else:
        out.append('AIV1 MXFP8, us/lane. metric n mean p95')
    for metric in (
        'parent',
        'parent_less_wait',
        'send_issue',
        'send_block',
        'reduce_issue',
        'wall',
        'waits',
        'uncovered',
        'send_span',
        'post_send',
        'block_span',
        'post_block',
    ):
        if not comparison:
            vals = [
                lane('mxfp8', r, c, 'metrics')[metric] / 1000
                for r, c in keys
                if metric in lane('mxfp8', r, c, 'metrics')
            ]
            if vals:
                out.append(f'{metric} {len(vals)} {mean(vals):.3f} {percentile(vals, 0.95):.3f}')
            continue
        pairs = [
            (lane('bf16', r, c, 'metrics').get(metric), lane('mxfp8', r, c, 'metrics').get(metric)) for r, c in keys
        ]
        pairs = [(a / 1000, b / 1000) for a, b in pairs if a is not None and b is not None]
        if not pairs:
            out.append(f'{metric} 0 -')
            continue
        a, b = zip(*pairs)
        av, bv = mean(a), mean(b)
        values = [
            av,
            bv,
            bv - av,
            100 * (bv - av) / av if av else None,
            percentile(a, 0.95),
            percentile(b, 0.95),
            percentile([y - x for x, y in pairs], 0.95),
        ]
        out.append(f'{metric} {len(pairs)} ' + ' '.join(map(fmt, values)))

    out.append(
        'FAMILIES by lane. Each mode: observed calls / mean us per lane / mean ns per call / p95 us per lane; dash=absent.'
    )
    for kind in ('AIV1', 'AIV0', 'AIC'):
        by_mode = {m: [lane(m, r, c, kind) for r, c in keys] for m in modes}
        families = sorted({f for rows in by_mode.values() for row in rows for f in row} - {KERNEL})
        for family in families:
            row = [kind, family]
            for mode in modes:
                # Filtered JSON provides no native WAIT measurements, even for other cores of its rank.
                valid = [
                    s for (r, _), s in zip(keys, by_mode[mode]) if not family.endswith('_WAIT') or data[mode][r][2]
                ]
                n = sum(s[family][0] for s in valid if family in s)
                if n:
                    ticks = [s[family][1] if family in s else 0 for s in valid]
                    row.append(
                        f'{n}/{mean(ticks) / 1000:.3f}/{sum(ticks) / n:.1f}/{percentile(ticks, 0.95) / 1000:.3f}'
                    )
                else:
                    row.append('-')
            out.append(' '.join(row))
    out.append(
        f'RANK TABLE: rank; {", ".join(modes)}: sendRecords reduceCalls meanParentOrBlockUs meanParentLessWaitUs maxAIV1WallUs'
    )
    for r in paired:
        row = [str(r)]
        for mode in modes:
            metrics = [lane(mode, r, c, 'metrics') for c in range(32)]
            counts = [workloads[mode][r], sum(lane(mode, r, c, 'AIV1').get(REDUCE, (0,))[0] for c in range(32))]
            metric = 'send_block' if sender(mode, r) == BLOCK else 'parent'
            values = [
                mean(v[metric] for v in metrics) / 1000,
                mean(v['parent_less_wait'] for v in metrics) / 1000 if 'parent_less_wait' in metrics[0] else None,
                max(v['wall'] for v in metrics) / 1000 if data[mode][r][2] else None,
            ]
            row.extend([*map(str, counts), *map(fmt, values)])
        out.append(' '.join(row))

    # Correlate the same physical core's three lanes without aligning different rank clocks.
    chosen = []
    for mode in modes:
        full_keys = [(r, c) for r, c in keys if data[mode][r][2]]
        if full_keys:
            r, c = max(full_keys, key=lambda k: lane(mode, *k, 'metrics')['wall'])
            chosen.append((f'longest {mode} wall', r, c))
        else:
            for metric in ('parent', 'send_block'):
                visible = [(r, c) for r, c in keys if metric in lane(mode, r, c, 'metrics')]
                if visible:
                    r, c = max(visible, key=lambda k: lane(mode, *k, 'metrics')[metric])
                    chosen.append((f'longest {mode} {metric}', r, c))
    if comparison:
        for metric in ('parent', 'send_block'):
            common = [(r, c) for r, c in keys if all(metric in lane(m, r, c, 'metrics') for m in modes)]
            if common:
                r, c = max(
                    common, key=lambda k: lane('mxfp8', *k, 'metrics')[metric] - lane('bf16', *k, 'metrics')[metric]
                )
                chosen.append((f'largest paired {metric} increase', r, c))
    seen = set()
    for reason, r, c in chosen:
        out.append(f'CORE DETAIL {reason}: rank={r} node={r // 8} core={c}')
        if (r, c) in seen:
            out.append('See same core above.')
            continue
        seen.add((r, c))
        out.append('mode/lane family calls sum_us first_us last_us (rank-local origin for this capture)')
        for mode in modes:
            origin = data[mode][r][1]
            for kind in LANES:
                for f, (n, total, a, b) in sorted(lane(mode, r, c, kind).items(), key=lambda item: item[1][2]):
                    out.append(
                        f'{mode}/{kind} {f} {n} {total / 1000:.3f} {(a - origin) / 1000:.3f} {(b - origin) / 1000:.3f}'
                    )
    return out


def write_parts(out_dir, run, lines):
    pages = [bytearray()]
    for line in lines:
        raw = (line + '\n').encode('ascii', 'backslashreplace')
        # Budget for a small part label and for pasting on CRLF platforms.
        if len(pages[-1]) + pages[-1].count(b'\n') + len(raw) + 128 > LIMIT:
            pages.append(bytearray())
        pages[-1].extend(raw)
    if len(pages) > 3 or any(len(p) + p.count(b'\n') + 128 > LIMIT for p in pages):
        raise ValueError('Report exceeded its three-part budget')
    out_dir.mkdir(exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(prefix=run + '-', dir=out_dir))
    for i, p in enumerate(pages, 1):
        file = dest / f'ep64-{i}-of-{len(pages)}.txt'
        file.write_bytes(f'EP64 trace report {run} [{i}/{len(pages)}]\n'.encode('ascii') + p)
        print(f'{file.resolve()} ({file.stat().st_size} bytes)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root', type=Path, default=Path(os.getenv('LOG_DIR') or Path(__file__).resolve().parents[1] / 'ep64_logs')
    )
    parser.add_argument('--run', help='explicit timestamp directory, or timestamp-routing for the older launcher')
    parser.add_argument('--out-dir', type=Path, help='parent for report files (default: <root>/reports)')
    args = parser.parse_args()
    try:
        selected, inspected = choose_runs(args.root, args.run)
        lines = [
            f'SOURCE log root={str(args.root.resolve())[:500]}',
            'EP64 / 8 nodes x 8 ranks / 32 cores per rank. Focus BS256 and BS1024; 1000 device cycles per us.',
            'One timer-on capture per mode and case. Rank clocks independent. Pair by rank/core; compare durations only.',
            'parent = union of AIV1 SEND (AIV_COMBINE_ISSUE) and REDUCE (AIV_REDUCE_ISSUE) scopes.',
            'v6 send_block = sum of core-local M-block windows, including interleaved work. block_span ends at the last MTE3 fence; post_block starts there. No sender per-row or isolated quantization timing.',
            'parent_less_wait = parent minus measured WAIT intersections. Excludes gaps; scalar issue proxy, not hardware busy time.',
            'waits = union of named waits; uncovered = kernel minus all recorded intervals. Uncovered is not necessarily idle.',
            'send_span = first send start to last send end including gaps. post_send = kernel end minus last send issue end.',
            'Parent/child/diagnostic timers overlap. Do not add family totals. BF16 lacks separate load/push/recv issue marks.',
            'QUANT_VECTOR / REDUCE_VECTOR indicate completion diagnostics (extra fences). ISSUE alone does not time DMA or vector completion.',
            'JSON-only filtered captures omit KERNEL_TIMING and WAIT: full-envelope metrics unavailable. Cycle CSV preferred.',
            'MSPROF rankMeanRange is max-min of rank means; iterRange is max-min across ranks within one iteration.',
            'Wire format reference H5120: 10240 B BF16 or 5280 B MXFP8 per routed send. Trace contains no packet counts or peer addresses.',
        ]
        lines.append(
            'Newest timer-run inventory (timestamp, MXFP8 ranks BS256/BS1024): '
            + '; '.join(f'{n} {p[256]}/{p[1024]}' for n, p in inspected[:5])
        )
        for bs in BATCHES:
            if bs not in selected:
                lines.append(f'BS{bs}: no MXFP8 trace found.')
                continue
            run, directory, folders, traces = selected[bs]
            if inspected and run != inspected[0][0]:
                lines.append(f'BS{bs} uses an older capture ({run}); the newest timer run is {inspected[0][0]}.')
            samples = inventory(folders, 'samples')
            print(f'Reading run {run} BS{bs} ...', flush=True)
            lines.extend(analyze(bs, traces, samples, directory, run))
        if not selected:
            lines.append(
                'No target trace files found. Check --root / LOG_DIR and whether a capture with ENABLE_TIMER=1 exists.'
            )
        label = max((v[0] for v in selected.values()), default='no-mxfp8-traces')
        write_parts(args.out_dir or args.root / 'reports', label, lines)
    except (OSError, ValueError) as e:
        parser.exit(1, f'EP64 trace report: {e}\n')


if __name__ == '__main__':
    main()
