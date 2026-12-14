"""Exercise the offline controller, including v11 trace selection, without torch."""
import csv
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ep64_first_wave as runner


def trace(mode):
    rows = []

    def add(core, family, start, block='', tile='', shared='', idx=0):
        rows.append(dict(family=family, core=str(core), start_cycle=str(start), end_cycle=str(start + 100),
                         m_block=str(block), routed_tile=str(tile), shared=str(shared), local_index=str(idx)))

    add(0, 'KERNEL_TIMING', 1000)
    for core in range(32):
        add(core, 'AIV0_DISPATCH_D1' if mode & 1 else 'AIV_DISPATCH_SYNC', 1200, tile=1)
        add(core, 'AIC_GMM1_WAIT', 1500)
        add(core, 'AIV_GMM1_PROLOGUE_ISSUE', 1300)
        for i in range(3 + (core >= 20)):
            add(core, 'AIC_GMM1_ISSUE', 2000 + i * 1000, idx=i)
        if core < 20:
            add(core, 'AIC_GMM2_WAIT', 3500 if mode & 2 else 4500, block=0, shared=False)
            add(core, 'AIC_GMM2_ISSUE', 3800 if mode & 2 else 4800)
            add(core, 'AIC_GMM2_WAIT', 6000, block=0, shared=True, idx=1)
    return rows


class FirstWaveTests(unittest.TestCase):
    def test_independent_switches(self):
        for mode in range(4):
            result = runner.trace_metrics(trace(mode), mode, True)
            self.assertEqual(result['assisted_cores'], 32 if mode & 1 else 0)
            self.assertEqual(result['early_b0_tiles'], 20 if mode & 2 else 0)
            self.assertAlmostEqual(result['first_weight_lead_us'], 0.7)
            self.assertEqual(result['b0_last_issue_us'], 2.9 if mode & 2 else 3.9)
            with self.assertRaises(ValueError):
                runner.trace_metrics(trace(mode), mode ^ 1, True)
            with self.assertRaises(ValueError):
                runner.trace_metrics(trace(mode), mode ^ 2, True)

    def test_abbreviated_or_duplicate_d1_rejected(self):
        rows = trace(1)
        with self.assertRaises(ValueError):
            runner.trace_metrics(rows + [trace(0)[1]], 1, False)
        del rows[1]
        with self.assertRaises(ValueError):
            runner.trace_metrics(rows, 1, False)

    def test_collect_and_summarize(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for node in range(8):
                stream = io.BytesIO()
                with tarfile.open(mode='w:gz', fileobj=stream) as archive:
                    for rank in range(node * 8, node * 8 + 8):
                        for mode in (0, 3):
                            for name in ('timer', 'msprof'):
                                data = (trace(mode) if name == 'timer' else [
                                    dict(iteration=i, duration_us=80 - mode + (rank == i))
                                    for i in range(1, 31)])
                                buf = io.StringIO()
                                writer = csv.DictWriter(buf, fieldnames=data[0])
                                writer.writeheader()
                                writer.writerows(data)
                                payload = buf.getvalue().encode()
                                entry = tarfile.TarInfo(f'bs32/{mode}/rank{rank:04d}_{name}.csv')
                                entry.size = len(payload)
                                archive.addfile(entry, io.BytesIO(payload))
                stream.seek(0)
                runner.collect(stream, out / f'node{node}')
            args = SimpleNamespace(bs=[32], modes=[0, 3], routing='balanced')
            runner.summarize(out, args)
            with (out / 'summary.csv').open(newline='') as f:
                base, both = csv.DictReader(f)
            self.assertEqual(float(base['p50_us']), 81)
            self.assertEqual(float(both['delta_us']), -3)
            self.assertEqual(int(both['b0_ranks']), 64)


if __name__ == '__main__':
    unittest.main()
