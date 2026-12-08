"""Check the host-only ABBA report, including iteration-wise slowest-rank sampling."""
import contextlib
import io
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


class TransportReportTests(unittest.TestCase):
    def test_abba_wire_accounting_and_percentiles(self):
        script = Path(__file__).resolve().parents[1] / 'run_ep64_fp8_combine.sh'
        worker, report = re.findall("<<'PY'\n(.*?)\nPY\n", script.read_text(encoding='utf8'), re.S)
        compile(worker, 'worker', 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ('urma_a', 'split_a', 'split_b', 'urma_b'):
                folder = root / mode
                folder.mkdir()
                (folder / 'rank_max_percentiles.csv').write_text('tokens_per_rank,p50_us,p95_us\n256,100,100\n')
                for rank in range(64):
                    case = folder / f'node{rank//8:02d}/case001_bs256_shared1'
                    case.mkdir(parents=True, exist_ok=True)
                    times = [100 + (5 if mode.startswith('urma') else 0) + int(rank == i%64) for i in range(1,31)]
                    (case / f'rank{rank:04d}_msprof.csv').write_text(
                        'iteration,duration_us\n' + ''.join(f'{i},{v}\n' for i,v in enumerate(times,1)))
            log = root/'urma_a/node0_fixture.log'
            log.write_text('BS256 combine backend=v0\n'
                           'BS256 split=0 staged=1 verified rows=10 URMA_payload=52800 peer_MTE_tail=0\n'
                           'BS256 split=1 staged=1 verified rows=10 URMA_payload=40960 peer_MTE_tail=11840\n')
            runner = ModuleType('run_megamoe_ep64')
            runner.verify = lambda *args: None
            with patch.dict(sys.modules, run_megamoe_ep64=runner), patch.object(sys, 'argv', ['report', tmp, '0', '256']):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as done:
                    exec(compile(report, 'report', 'exec'), {})
                self.assertEqual(done.exception.code,0)
                self.assertIn('pure P50/P95=106.000/106.000; split=101.000/101.000',out.getvalue())
                self.assertIn('split-minus-pure=-5.000',out.getvalue())
                self.assertIn('lower observed P50: split', out.getvalue())
                log.write_text(log.read_text().replace('11840','1184'))
                with contextlib.redirect_stdout(out), self.assertRaisesRegex(ValueError,'Missing verified'):
                    exec(compile(report,'report','exec'), {})
