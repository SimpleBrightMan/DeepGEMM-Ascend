import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import report_ep64_combine as report


def capture(root, stamp, bs, mode, rank, kind='timer'):
    node = rank // 8
    d = root / stamp / f'{mode}_{kind}_node{node}_{stamp}' / f'case001_bs{bs}_shared1'
    d.mkdir(parents=True, exist_ok=True)
    label = 'timer' if kind == 'timer' else 'msprof'
    return d / f'rank{rank:04d}_{label}_node{node}_{stamp}.csv'


def write_trace(path, rank):
    with path.open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(('rank', 'core', 'lane', 'family', 'start_cycle', 'end_cycle'))
        for c in range(32):
            for lane in report.LANES:
                w.writerow((rank, c, lane, report.KERNEL, 1000, 2000))
        for family, a, b in [
            (report.SEND, 200, 600),
            (report.REDUCE, 500, 800),
            ('AIV_COMBINE_QUANT_READY_WAIT', 550, 650),
            ('AIV_COMBINE_WAIT', 620, 850),
            ('AIV_SWIGLU_ISSUE', 100, 250),
        ]:
            w.writerow((rank, 0, 'AIV1', family, 1000 + a, 1000 + b))


class ReportTests(unittest.TestCase):
    def test_block_completion_follows_last_participating_core(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp = '20261205_120000'
            files = {}
            for mode in report.MODES:
                path = capture(root, stamp, 256, mode, 0)
                files[256, mode, 0] = {'csv': path}
                with path.open('w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(('rank', 'core', 'lane', 'family', 'start_cycle', 'end_cycle', 'pool_m_block'))
                    for core in range(32):
                        for lane in report.LANES:
                            w.writerow((0, core, lane, report.KERNEL, 1000, 2000, ''))
                        w.writerow((0, core, 'AIV1', report.BLOCK, 1100 + core, 1300 + core, 0))
                    w.writerow((0, 0, 'AIV1', report.BLOCK, 1500, 1800, 2))
                    w.writerow((0, 1, 'AIV1', report.BLOCK, 1512, 1900, 2))
            result = '\n'.join(report.analyze(256, files, {}, root, stamp))
            self.assertIn('n=2 mean=0.316', result)
            self.assertIn('max=0.400 us (rank=0 block=2 active_cores=2 ready_us=0.500 done_us=0.900)', result)
            self.assertIn('v5 row-issue records=0, completed sender core-block records=34', result)
            self.assertIn('block0_send_done: n=1 rank-local us from kernel origin, p50=0.331', result)
            self.assertIn('all_send_done: n=1 rank-local us from kernel origin, p50=0.900', result)
            self.assertIn(
                'mxfp8 local_rank=0-3: n=1 ranks, sum of sender block windows us/lane, rankMean=0.222', result
            )
            self.assertNotIn('local_rank=4-7', result)

    def test_overlapping_waits_and_nested_events(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'trace.csv'
            write_trace(path, 0)
            lanes, origin, full = report.read_rank(path, 0)
            self.assertTrue(full)
            self.assertEqual(origin, 1000)
            m = lanes[0, 'metrics']
            self.assertEqual((m['parent'], m['waits'], m['parent_less_wait'], m['uncovered']), (600, 300, 350, 250))
            self.assertEqual(m['post_send'], 400)
            self.assertEqual(lanes[1, 'metrics']['uncovered'], 1000)

    def test_tail_windows_clip_at_last_local_work_and_exclude_gaps(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'trace.csv'
            with path.open('w', newline='') as stream:
                w = csv.writer(stream)
                w.writerow(('rank', 'core', 'lane', 'family', 'start_cycle', 'end_cycle', 'pool_m_block'))
                for core in range(32):
                    for lane in report.LANES:
                        w.writerow((0, core, lane, report.KERNEL, 0, 900, ''))
                for core, last_work in enumerate(('AIV_SHARED_SWIGLU_TILE', 'AIV_SWIGLU_TILE', 'AIV_DISPATCH_BLOCK')):
                    for family in ('AIV_DISPATCH_BLOCK', 'AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
                        w.writerow((0, core, 'AIV1', family, 50, 400 if family == last_work else 100, ''))
                    w.writerow((0, core, 'AIV1', report.BLOCK, 200, 500, 0))
                    w.writerow((0, core, 'AIV1', report.BLOCK, 700, 800, 1))
            lanes, _, _ = report.read_rank(path, 0)
            for core in range(3):
                self.assertEqual(lanes[core, 'metrics']['tail_to_last_send'], 400)
                self.assertEqual(lanes[core, 'metrics']['tail_send_windows'], 200)
            self.assertNotIn('tail_to_last_send', lanes[3, 'metrics'])

    def test_filtered_json_and_legacy_track_names(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'trace.json'
            for grouped in (True, False):
                events = []
                for c in range(32):
                    pid = c + 200 if grouped else 7
                    if grouped:
                        events.append(
                            dict(
                                ph='M',
                                name='process_name',
                                pid=pid,
                                tid=0,
                                args={'name': f'Rank 0007 · AI Core {c:02d}'},
                            )
                        )
                    for i, lane in enumerate(report.LANES):
                        events.append(
                            dict(
                                ph='M',
                                name='thread_name',
                                pid=pid,
                                tid=3 * c + i,
                                args={'name': lane if grouped else f'{lane} {c:02d}'},
                            )
                        )
                events.append(
                    dict(ph='X', pid=200 if grouped else 7, tid=2, name=report.SEND + '_0', ts=1.25, dur=0.37)
                )
                path.write_text(
                    json.dumps(dict(metadata={'cycles_per_us': 1000}, traceEvents=events)), encoding='utf-8'
                )
                lanes, _, full = report.read_rank(path, 7)
                self.assertFalse(full)
                self.assertEqual(lanes[0, 'metrics']['parent'], 370)
                self.assertNotIn('waits', lanes[0, 'metrics'])
                self.assertNotIn('uncovered', lanes[0, 'metrics'])

    def test_latest_complete_pair_selected_per_batch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bs, stamp in [(256, '20261205_090000'), (1024, '20261205_093000')]:
                for rank in range(64):
                    for mode in report.MODES:
                        capture(root, stamp, bs, mode, rank).write_text('x')
            recent = '20261205_100000'
            for mode in report.MODES:
                capture(root, recent, 256, mode, 0).write_text('x')
            capture(root, '20261205_110000', 256, 'bf16', 0, 'samples').write_text('x')
            chosen, seen = report.choose_runs(root, None)
            self.assertEqual((chosen[256][0], chosen[1024][0]), ('20261205_090000', '20261205_093000'))
            self.assertEqual(seen[0], (recent, {256: 1, 1024: 0}))
            forced, _ = report.choose_runs(root, recent)
            self.assertEqual(forced[256][0], recent)

    def test_new_mxfp8_only_run_wins_and_produces_complete_metrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = '20261205_090000', '20261205_100000'
            for rank in range(64):
                for mode in report.MODES:
                    capture(root, old, 1024, mode, rank).write_text('x')
                write_trace(capture(root, new, 1024, 'mxfp8', rank), rank)
                p = capture(root, new, 1024, 'mxfp8', rank, 'samples')
                p.write_text('iteration,duration_us\n' + ''.join(f'{i},{100 + rank}\n' for i in range(1, 31)))
            chosen, _ = report.choose_runs(root, None)
            run, directory, folders, traces = chosen[1024]
            self.assertEqual(run, new)
            result = '\n'.join(report.analyze(1024, traces, report.inventory(folders, 'samples'), directory, run))
            self.assertIn('TRACE MXFP8 ranks=64/64', result)
            self.assertIn('mxfp8 131.500 63.000 163.000', result)
            self.assertIn('AIV1 MXFP8, us/lane', result)
            self.assertIn('RANK TABLE: rank; mxfp8:', result)
            self.assertNotIn('BFmean', result)

    def test_single_iteration_range_uses_common_ranks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp = '20261205_090000'
            for mode in report.MODES:
                for rank in [0, 1, 2] if mode == 'bf16' else [0, 1]:
                    p = capture(root, stamp, 256, mode, rank, 'samples')
                    with p.open('w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(['iteration', 'duration_us'])
                        for i in range(1, 31):
                            w.writerow([i, 100 + 10 * ((rank + i) % 2) if rank < 2 else 300])
            files = report.inventory(
                {(m, 'samples'): list((root / stamp).glob(m + '_samples_*')) for m in report.MODES}, 'samples'
            )
            out = []
            report.report_samples(out, files, 256, [])
            self.assertIn('Common ranks=2/64', out[0])
            self.assertEqual(
                out[2].split()[1:8], ['105.000', '0.000', '110.000', '110.000', '110.000', '10.000', '10.000']
            )

    def test_comment_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = [str(i) + ' ' + ('x' * 120) for i in range(1200)]
            report.write_parts(root, '20261205_090000', lines)
            parts = sorted(root.glob('*/*.txt'))
            self.assertEqual(len(parts), 3)
            restored = []
            for p in parts:
                data = p.read_bytes()
                self.assertLessEqual(len(data.replace(b'\n', b'\r\n')), 60000)
                restored.extend(data.decode('ascii').splitlines()[1:])
            self.assertEqual(lines, restored)


if __name__ == '__main__':
    unittest.main()
