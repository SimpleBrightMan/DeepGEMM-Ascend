"""Compare the eight BS256 balanced EP64 sender experiments using v6 block timers."""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
from statistics import mean
import tempfile

from report_ep64_combine import BLOCK, percentile


CORES = 32
BLOCKS = 6
RANKS = 64
CYCLES_PER_US = 1000


def predicted_peer_local_rank(core, offset):
    # Each expert receives four rows per source rank. Dispatch permutes its 256 rows
    # with stride five. Consecutive rows owned by this sender are 32 apart.
    owner = (core + offset) % CORES
    return (owner * 5 // 4) % 8


@dataclass
class CoreSend:
    first: int
    last: int
    durations: tuple

    @property
    def total_us(self):
        return sum(self.durations) / CYCLES_PER_US


def read_blocks(path, rank):
    intervals = [[None] * BLOCKS for _ in range(CORES)]
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        columns = ('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle', 'pool_m_block')
        if not all(header.count(name) == 1 for name in columns):
            raise ValueError(f'{path}: expected a timer v6 CSV header including pool_m_block')
        ri, ci, li, fi, ii, si, ei, bi = (header.index(name) for name in columns)
        expected_rank = str(rank)
        for row in rows:
            if len(row) != len(header) or row[ri] != expected_rank:
                raise ValueError(f'{path}:{rows.line_num}: invalid CSV row or rank (expected {rank})')
            if row[fi] != BLOCK:
                continue
            try:
                core, block, index, start, end = (int(row[i]) for i in (ci, bi, ii, si, ei))
            except ValueError as error:
                raise ValueError(f'{path}:{rows.line_num}: invalid sender field') from error
            if (row[li] != 'AIV1' or not 0 <= core < CORES or not 0 <= block < BLOCKS
                    or block != index or not 0 < start < end):
                raise ValueError(f'{path}:{rows.line_num}: invalid {BLOCK} interval {row}')
            if intervals[core][block] is not None:
                raise ValueError(f'{path}: duplicate core {core} block {block}')
            intervals[core][block] = (start, end)
    result = []
    for core, records in enumerate(intervals):
        missing = [i for i, record in enumerate(records) if record is None]
        if missing:
            raise ValueError(f'{path}: core {core} missing block(s) {missing}')
        if any(records[i][1] > records[i + 1][0] for i in range(BLOCKS - 1)):
            raise ValueError(f'{path}: overlapping or out-of-order block times on core {core}')
        result.append(CoreSend(records[0][0], records[-1][1], tuple(end - start for start, end in records)))
    return result


def rank_files(folder):
    files = {}
    for path in folder.glob('node*/timer/case001_bs256_shared1/rank*_timer*.csv'):
        match = re.fullmatch(r'rank(\d{4})_timer(?:_[\w-]+)?\.csv', path.name)
        if not match:
            raise ValueError(f'Invalid rank filename: {path}')
        rank = int(match[1])
        if rank >= RANKS or path.parents[2].name != f'node{rank // 8}':
            raise ValueError(f'Unexpected rank/node in {path}')
        if rank in files:
            raise ValueError(f'Duplicate rank {rank}: {files[rank]} and {path}')
        files[rank] = path
    missing = sorted(set(range(RANKS)) - files.keys())
    if missing:
        raise ValueError(f'{folder}: missing timer CSVs for rank(s) {missing}')
    return [files[r] for r in range(RANKS)]


def rank_span_us(cores):
    return (max(c.last for c in cores) - min(c.first for c in cores)) / CYCLES_PER_US


def report(root):
    variants = list(product(('bf16', 'mxfp8'), ('real', 'replay'), (0, 16)))
    files = {v: rank_files(root / f'{v[0]}_{v[1]}_offset{v[2]}') for v in variants}
    csv_path = root / 'per_core.csv'
    # Publish one complete detail table only after every capture has passed validation.
    tmp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=root, delete=False)
    lines = [
        'BS256 balanced EP64. Six AIV_COMBINE_BLOCK durations summed per physical AIV1 core, in us.',
        'Rank spans use the earliest block start and latest block end on the same rank (including gaps).',
        'Group A = the 16 physical cores targeting local ranks 0-3 at offset 0; group B = the other 16.',
        'A/B target groups are inferred from balanced routing. Replay uses pre-filled UB payloads.',
        'mode kind offset  r0c00Sum  r0Mean  allCoreMean  r0Span  rankSpanP50  maxRankSpan  r0groupA  r0groupB  A/Btarget',
    ]
    try:
        with tmp:
            writer = csv.writer(tmp)
            writer.writerow(['mode', 'kind', 'offset', 'rank', 'core', 'predicted_peer_local_rank',
                             'first_start_us_from_rank_send', 'last_finish_us_from_rank_send',
                             *[f'block{i}_us' for i in range(BLOCKS)], 'sum_us', 'rank_span_us'])
            for mode, kind, offset in variants:
                ranks = [read_blocks(path, rank) for rank, path in enumerate(files[mode, kind, offset])]
                spans = [rank_span_us(cores) for cores in ranks]
                for rank, cores in enumerate(ranks):
                    first = min(c.first for c in cores)
                    for core, send in enumerate(cores):
                        ticks = [send.first - first, send.last - first, *send.durations]
                        writer.writerow([mode, kind, offset, rank, core, predicted_peer_local_rank(core, offset),
                                         *[f'{v / CYCLES_PER_US:.3f}' for v in ticks],
                                         f'{send.total_us:.3f}', f'{spans[rank]:.3f}'])
                groups = [[send.total_us for c, send in enumerate(ranks[0]) if predicted_peer_local_rank(c, 0) // 4 == half]
                          for half in range(2)]
                values = [ranks[0][0].total_us, mean(c.total_us for c in ranks[0]),
                          mean(c.total_us for cores in ranks for c in cores), spans[0],
                          percentile(spans, 0.5), max(spans), mean(groups[0]), mean(groups[1])]
                targets = '0-3/4-7' if offset == 0 else '4-7/0-3'
                lines.append(f'{mode:6s} {kind:6s} {offset:2d}  ' + '  '.join(f'{x:9.3f}' for x in values) + f'  {targets}')
        Path(tmp.name).replace(csv_path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print('\n'.join(lines))
    print(f'Per-core block durations and per-rank spans: {csv_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='send_ab directory from SEND_AB=1')
    try:
        report(parser.parse_args().root)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f'{error}\n')
