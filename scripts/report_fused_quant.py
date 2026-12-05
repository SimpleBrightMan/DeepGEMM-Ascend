"""Compare two MXFP8 sweep directories from run_ep64_fp8_combine.sh."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def measurements(root, ranks):
    samples, blocks, tail_blocks = {}, {}, {}
    for path in root.rglob('rank*.csv'):
        case = re.fullmatch(r'case\d+_bs(\d+)_shared1', path.parent.name)
        record = re.match(r'rank(\d+)_(msprof|timer)(?:_|\.)', path.name)
        if not case or not record or any(part.startswith('bf16_') for part in path.relative_to(root).parts):
            continue
        bs, rank, kind = int(case[1]), int(record[1]), record[2]
        table = samples if kind == 'msprof' else blocks
        if (bs, rank) in table:
            raise ValueError(f'{path}: duplicate BS{bs} rank{rank}, supply one run per directory')
        with path.open(newline='') as f:
            rows = csv.DictReader(f)
            times = {}
            if kind == 'msprof':
                for r in rows:
                    key = int(r['iteration'])
                    if key in times:
                        raise ValueError(f'{path}: duplicate iteration {key}')
                    times[key] = float(r['duration_us'])
            else:
                starts, last_other = {}, defaultdict(int)
                for r in rows:
                    if r['lane'] != 'AIV1':
                        continue
                    core = int(r['core'])
                    if r['family'] in ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE'):
                        last_other[core] = max(last_other[core], int(r['end_cycle']))
                    if r['family'] != 'AIV_COMBINE_BLOCK':
                        continue
                    key = core, int(r['local_index'])
                    if key in times:
                        raise ValueError(f'{path}: duplicate core/block {key}')
                    starts[key] = int(r['start_cycle'])
                    times[key] = (int(r['end_cycle']) - starts[key]) / 1000
                tail_blocks[bs, rank] = {key: t for key, t in times.items() if starts[key] >= last_other[key[0]]}
        if (not times and kind == 'msprof') or any(t <= 0 for t in times.values()):
            raise ValueError(f'{path}: missing or invalid durations')
        table[bs, rank] = times
    result = {}
    for table, metric in ((samples, 'kernel/slowest-rank'), (blocks, 'combine-block')):
        for bs in sorted({b for b, _ in table}):
            if {r for b, r in table if b == bs} != set(range(ranks)):
                raise ValueError(f'{root}: incomplete rank set for BS{bs} {metric}')
            per_rank = [table[bs, r] for r in range(ranks)]
            if table is samples:
                if any(row.keys() != per_rank[0].keys() for row in per_rank):
                    raise ValueError(f'{root}: unpaired iterations in BS{bs}')
                result[bs, metric] = {i: max(row[i] for row in per_rank) for i in per_rank[0]}
            else:
                spans = {(r, core, block): t for r, row in enumerate(per_rank) for (core, block), t in row.items()}
                if spans:
                    result[bs, metric] = spans
                    sums = defaultdict(float)
                    for (r, core, _), t in spans.items():
                        sums[r, core] += t
                    result[bs, 'combine-sum/active-core'] = dict(sums)
                    result[bs, 'tail-block/paired'] = {(r, c, i): t for r in range(ranks)
                                                        for (c, i), t in tail_blocks[bs, r].items()}
    return result


def summarize(data):
    values = list(data.values())
    return median(values), quantiles(values, n=100, method='inclusive')[94] if len(values) > 1 else values[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grouped', type=Path)
    parser.add_argument('staged', type=Path)
    parser.add_argument('--ranks', type=int, default=64)
    args = parser.parse_args()
    old, new = (measurements(p, args.ranks) for p in (args.grouped, args.staged))
    if not old or old.keys() != new.keys():
        parser.error('need matching BS, samples and/or timer captures from both runs')
    print('BS   metric                       n   grouped P50/P95 us   staged P50/P95 us    delta P50 us')
    for (bs, metric), a in sorted(old.items()):
        b = new[bs, metric]
        if metric == 'tail-block/paired':
            common = a.keys() & b.keys()
            if not common:
                continue
            a = {k: a[k] for k in common}
            b = {k: b[k] for k in common}
        if a.keys() != b.keys():
            parser.error(f'BS{bs} {metric}: the two runs cover different iterations or routed blocks')
        a50, a95 = summarize(a)
        b50, b95 = summarize(b)
        print(f'{bs:4} {metric:25} {len(a):6}   {a50:8.2f}/{a95:8.2f}   {b50:8.2f}/{b95:8.2f}    {b50-a50:+9.2f}')
