import csv
import io
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import report_ep64_send_ab as ab


HEADER = 'rank,core,lane,family,local_index,start_cycle,end_cycle,category,pool_m_block\n'


def records(rank):
    for core, block in product(range(32), range(6)):
        start = 10_000_000 * rank + 1000 + 10_000 * block + 100 * core
        yield f'{rank},{core},AIV1,AIV_COMBINE_BLOCK,{block},{start},{start + 1000 + core},block_send_completion,{block}\n'


class SendABReportTests(unittest.TestCase):
    def test_predicted_local_rank_matches_all_eight_rows(self):
        for core in range(32):
            for offset in (0, 16):
                owner = (core + offset) % 32
                peers = {((row * 5) % 256) // 4 for row in range(owner, 256, 32)}
                local_rank = ab.predicted_peer_local_rank(core, offset)
                self.assertEqual(peers, {8 * node + local_rank for node in range(8)})
            self.assertEqual(ab.predicted_peer_local_rank(core, 16), ab.predicted_peer_local_rank(core, 0) ^ 4)

    def test_ambiguous_or_incomplete_capture_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'node0/timer/case001_bs256_shared1/rank0000_timer.csv'
            path.parent.mkdir(parents=True)
            rows = list(records(0))
            path.write_text(HEADER.replace(',pool_m_block', ''))
            with self.assertRaisesRegex(ValueError, 'v6 CSV header'):
                ab.read_blocks(path, 0)
            for data, error in [
                (rows[:-1], 'missing block'),
                (rows + rows[:1], 'duplicate core'),
                ([rows[0].replace('1000,2000', '1000,13000'), *rows[1:]], 'overlapping'),
                ([rows[0].replace('AIV1', 'AIV0'), *rows[1:]], 'invalid AIV_COMBINE_BLOCK'),
                ([rows[0].replace('0,0,AIV1', '1,0,AIV1'), *rows[1:]], 'expected 0'),
            ]:
                with self.subTest(error=error):
                    path.write_text(HEADER + ''.join(data))
                    with self.assertRaisesRegex(ValueError, error):
                        ab.read_blocks(path, 0)
            with self.assertRaisesRegex(ValueError, 'missing timer CSVs'):
                ab.rank_files(root)
            path.with_name('rank0000_timer_duplicate.csv').touch()
            with self.assertRaisesRegex(ValueError, 'Duplicate rank'):
                ab.rank_files(root)

    def test_complete_matrix_reports_per_core_sum_and_rank_local_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rank in range(64):
                trace = HEADER + ''.join(records(rank))
                for mode, kind, offset in product(('bf16', 'mxfp8'), ('real', 'replay'), (0, 16)):
                    folder = root / f'{mode}_{kind}_offset{offset}' / f'node{rank // 8}' / 'timer/case001_bs256_shared1'
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f'rank{rank:04d}_timer.csv').write_text(trace)
            with redirect_stdout(io.StringIO()) as output:
                ab.report(root)
            self.assertIn('4-7/0-3', output.getvalue())
            with (root / 'per_core.csv').open(newline='') as result:
                reader = csv.DictReader(result)
                for index, row in enumerate(reader, 1):
                    self.assertEqual(row['rank_span_us'], '54.131')
                    if int(row['core']) == 0:
                        self.assertEqual(row['sum_us'], '6.000')
                        self.assertEqual(row['first_start_us_from_rank_send'], '0.000')
                        self.assertEqual(row['last_finish_us_from_rank_send'], '51.000')
            self.assertEqual(index, 8 * 64 * 32)


if __name__ == '__main__':
    unittest.main()
