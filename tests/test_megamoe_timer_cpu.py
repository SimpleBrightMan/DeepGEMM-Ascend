import ast
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'timer.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.TIMER_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end


class TimerTests(unittest.TestCase):
    def test_quant_tile_is_on_aiv0_and_v7_keeps_old_slot(self):
        raw = Raw()
        raw.event(1, 'AIV0_COMBINE_QUANT_TILE', 2100, 3600)
        self.assertIn((0, 0, 'AIV0', 'AIV0_COMBINE_QUANT_TILE', 0, 2100, 3600), timer.decode(raw))
        raw = Raw()
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 7
        raw.event(2, 'AIV0_COMBINE_QUANT_TILE', 2100, 3600)
        self.assertIn((0, 0, 'AIV1', 'AIV_COMBINE_QUANT_ISSUE', 0, 2100, 3600), timer.decode(raw))

    def test_flash_ep64_simulation_routes_balance_across_ep8(self):
        # Load just the pure routing function; the benchmark module imports torch_npu.
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'balanced_route_ids')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'balanced_route_ids', 'exec'), scope)
        generate = scope['balanced_route_ids']
        for bs in (32, 64, 94, 128, 256, 512, 1024, 4096):
            with self.subTest(bs=bs):
                counts = Counter()
                for rank in range(8):
                    rows = generate(bs, 6, 48, 8, rank)
                    self.assertEqual(len(rows), bs)
                    self.assertTrue(all(len(set(row)) == len(row) == 6 for row in rows))
                    counts.update(expert for row in rows for expert in row)
                self.assertEqual(counts, Counter({expert: bs for expert in range(48)}))

    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_SWIGLU_TILE', 3200, 3450)
        raw.event(2, timer.BLOCK_DISPATCH, 1200, 1400)
        raw.event(1, 'AIV_COMBINE_RECV_ISSUE', 3500, 3700)
        raw.event(5, timer.BLOCK_SEND, 4000, 4200)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(raw, directory, 12, 'node1_example'), 103)
            stem = Path(directory) / 'rank0012_timer_node1_example'
            result = json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertEqual(result['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
            by_name = {event['name']: event for event in result['traceEvents'] if event['ph'] == 'X'}
            swiglu = by_name['AIV_SWIGLU_TILE_0']
            self.assertEqual((swiglu['cat'], swiglu['ts'], swiglu['dur']), ('mte3_completion', 2.2, .25))
            self.assertEqual(len(by_name), 6)
            self.assertEqual(by_name['AIV_DISPATCH_BLOCK_0']['args']['pool_m_block'], 0)
            self.assertNotIn('AIV_SHARED_GMM2_WAIT_0', by_name)
            self.assertNotIn('KERNEL_TIMING', by_name)
            self.assertEqual(by_name['AIC_SHARED_GMM1_ISSUE_0']['cat'], 'issue')
            metadata = [e for e in result['traceEvents'] if e['ph'] == 'M']
            cores = {e['pid']: e['args']['name'] for e in metadata if e['name'] == 'process_name'}
            lanes = {(e['pid'], e['tid']): e['args']['name'] for e in metadata if e['name'] == 'thread_name'}
            self.assertEqual(len(cores), 32)
            for name, core, lane in [
                ('AIC_SHARED_GMM1_ISSUE_0', 0, 'AIC'), ('AIV_GMM1_PROLOGUE_ISSUE_0', 0, 'AIV0'),
                ('AIV_SWIGLU_TILE_0', 0, 'Detail · AIV1'), ('AIV_COMBINE_RECV_ISSUE_0', 0, 'Detail · AIV0'),
                ('AIV_COMBINE_BLOCK_0', 1, 'Detail · AIV1'),
            ]:
                event = by_name[name]
                self.assertEqual(cores[event['pid']], f'Rank 0012 · AI Core {core:02d}')
                self.assertTrue(lanes[event['pid'], event['tid']].startswith(lane))
            for pid in cores:
                ordered = sorted((e['args']['sort_index'], lanes[pid, e['tid']])
                                 for e in metadata if e['pid'] == pid and e['name'] == 'thread_sort_index')
                self.assertEqual([label for _, label in ordered[:3]], list(timer.LANES))
            dest = Path(directory) / 'regrouped'
            self.assertEqual(timer.regroup_csv(stem.with_suffix('.csv'), dest), 6)
            self.assertEqual(json.loads((dest / stem.with_suffix('.json').name).read_text(encoding='utf-8')), result)
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn(('AIV0', '2000', '3200'),
                          {(r['lane'], r['start_cycle'], r['end_cycle']) for r in rows})
            self.assertIn('AIV_SHARED_GMM2_WAIT', {r['family'] for r in rows})
            self.assertEqual([r['pool_m_block'] for r in rows if r['family'] == timer.BLOCK_SEND], ['0'])
            self.assertEqual(by_name['AIV_COMBINE_BLOCK_0']['args']['pool_m_block'], 0)

    def test_sparse_block_ids_and_v5_row_compatibility(self):
        raw = Raw()
        raw.event(2, timer.BLOCK_SEND, 2000, 3000, count=3)
        offset = (2 * timer.COUNTERS_PER_CORE +
                  2 * (len(timer.FIXED_NAMES) + timer.DYNAMIC_NAMES.index(timer.BLOCK_SEND) * timer.MAX_DYNAMIC_ITER))
        raw.data[offset + 4], raw.data[offset + 5] = 3100, 3900
        blocks = [event[4:] for event in timer.decode(raw) if event[3] == timer.BLOCK_SEND]
        self.assertEqual(blocks, [(0, 2000, 3000), (2, 3100, 3900)])
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 5
        raw.data[offset+2], raw.data[offset+3] = 3010, 3090
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            stem = Path(directory) / 'rank0000_timer'
            result = json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertEqual(result['metadata']['timer_protocol'], 5)
            names = [e['name'] for e in result['traceEvents'] if e['ph'] == 'X']
            self.assertEqual(names, [f'AIV_COMBINE_ISSUE_{i}' for i in range(3)])
            dest = Path(directory) / 'regrouped'
            timer.regroup_csv(stem.with_suffix('.csv'), dest)
            self.assertEqual(json.loads((dest / 'rank0000_timer.json').read_text(encoding='utf-8')), result)

    def test_sparse_dispatch_and_legacy_v6_issues(self):
        raw = Raw()
        raw.event(2, timer.BLOCK_DISPATCH, 0, 0, count=2)
        offset = (2 * timer.COUNTERS_PER_CORE +
                  2 * (len(timer.FIXED_NAMES) + timer.DYNAMIC_NAMES.index(timer.BLOCK_DISPATCH) * timer.MAX_DYNAMIC_ITER))
        raw.data[offset+2], raw.data[offset+3] = 1500, 1800
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1900, 2400)
        visible = [e[3:5] for e in timer.decode(raw) if e[4] >= 0]
        self.assertEqual(visible, [(timer.BLOCK_DISPATCH,1), ('AIV_SHARED_SWIGLU_TILE',0)])
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 6
        raw.data[offset], raw.data[offset+1] = 1200, 1300
        visible = [e[3:5] for e in timer.decode(raw) if e[4] >= 0]
        self.assertEqual(visible, [('AIV_DISPATCH_ISSUE',0), ('AIV_DISPATCH_ISSUE',1), ('AIV_SHARED_SWIGLU_ISSUE',0)])

    def test_wait_only_capture_has_no_slices_or_detail_tracks(self):
        raw = Raw()
        for family in timer.FIXED_NAMES:
            if family.endswith('_WAIT'):
                lane = 0 if family.startswith('AIC_') else 2
                slot = lane * timer.COUNTERS_PER_CORE + 2 * timer.FIXED_NAMES.index(family)
                raw.data[slot], raw.data[slot + 1] = 1200, 1600
        for family in timer.DYNAMIC_NAMES:
            if family.endswith('_WAIT'):
                raw.event(0 if family.startswith('AIC_') else 2, family, 1500, 1600)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            stem = Path(directory) / 'rank0000_timer'
            result = json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertTrue(all(e['ph'] == 'M' for e in result['traceEvents']))
            lanes = [e['args']['name'] for e in result['traceEvents'] if e['name'] == 'thread_name']
            self.assertEqual(lanes, list(timer.LANES) * 32)
            with stem.with_suffix('.csv').open(newline='') as f:
                families = {row['family'] for row in csv.DictReader(f)}
            self.assertEqual(families, {'KERNEL_TIMING'} | {f for f in timer.FIXED_NAMES + timer.DYNAMIC_NAMES
                                                            if f.endswith('_WAIT')})

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, timer.BLOCK_DISPATCH, 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, timer.BLOCK_DISPATCH, 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, timer.BLOCK_DISPATCH, 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
