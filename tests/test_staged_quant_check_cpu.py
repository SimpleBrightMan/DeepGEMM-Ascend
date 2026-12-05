import unittest

import numpy as np

from staged_quant_check import Snapshot, differences, failure_detail, reduce_snapshot


class QuantReportTest(unittest.TestCase):
    def setUp(self):
        wire = np.zeros((2, 2, 33), np.uint8)
        wire[:, 0, :32], wire[:, 1, :32] = 0x38, 0xb8   # +1, -1
        wire[:, 0, 32], wire[:, 1, 32] = 128, 127       # scales 2, 1
        self.valid = np.array([[True, True], [True, False]])
        self.snap = Snapshot(wire, np.full((2, 32), 0x3f80, np.uint16),  # shared = 1
                             np.repeat(np.array([[0x4000], [0x4040]], np.uint16), 32, axis=1))

    def test_replay_and_output_only_failure(self):
        np.testing.assert_array_equal(reduce_snapshot(self.snap, self.valid), self.snap.output)
        bad = self.snap._replace(output=self.snap.output.copy())
        bad.output[1, 7] = 0
        self.assertEqual(differences(self.snap, bad), [0, 0, 1, 0, 0, 0])
        msg = '\n'.join(failure_detail(self.snap, bad, self.valid, False))
        self.assertIn('first_token=1 channel=7', msg)
        self.assertIn('staged cpu_reduce_bits=0x4040 finite_bit_mismatches=1', msg)

    def test_identical_nonfinite_and_changed_shared(self):
        self.snap.output[1, 0] = 0x7fc0
        self.assertEqual(differences(self.snap, self.snap), [0, 0, 0, 1, 1, 0])
        s = self.snap._replace(shared=self.snap.shared.copy())
        s.shared[1, 0] = 0x7f80
        self.assertEqual(differences(self.snap, s)[-1], 1)
        self.assertEqual(reduce_snapshot(s, self.valid)[1, 0], 0x7f80)

    def test_fp8_edge_codes_and_scale_zero(self):
        wire = np.zeros((1, 1, 33), np.uint8)
        wire[0, 0, :6] = [0x01, 0x7e, 0xfe, 0x7f, 0xff, 0x38]
        s = Snapshot(wire, None, np.empty((1, 32), np.uint32))
        val = reduce_snapshot(s, np.ones((1, 1), bool)).view(np.float32)
        np.testing.assert_array_equal(val[0, :6], np.array(
            [2.**-136, 448 * 2.**-127, -448 * 2.**-127, np.nan, np.nan, 2.**-127], dtype=np.float32))
        wire[0, 0, 32] = 255
        self.assertTrue(np.isnan(reduce_snapshot(s, np.ones((1, 1), bool)).view(np.float32)).all())

    def test_bf16_ties_and_invalid_route(self):
        s = self.snap
        s.wire[0, 0, :32] = [0x38, 0x44] * 16         # +1 or +3
        s.wire[0, 0, 32] = 119                         # 2**-8
        s.wire[0, 1, 32] = 255
        self.valid[0, 1] = False
        np.testing.assert_array_equal(reduce_snapshot(s, self.valid)[0, :2], [0x3f80, 0x3f82])


if __name__ == '__main__':
    unittest.main()
