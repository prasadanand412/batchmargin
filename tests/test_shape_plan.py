import unittest
from unittest.mock import patch

from batchmargin import Recommendation, ReplayConfig, plan_variable_batches


class ShapePlannerTests(unittest.TestCase):
    def test_uses_independent_probes_and_records_unverified_shapes(self):
        seen = []

        def finder(probe, *, cap, headroom, device):
            probe(2)
            verified = 8 if len(seen) == 1 else None
            return Recommendation(device, verified, verified, 0, (), 0.0)

        with patch("batchmargin.shape_plan.find_batch_size", side_effect=finder):
            report = plan_variable_batches(seen.append, [(1, 256), (1, 512)], cap=8, precision="bf16")

        self.assertEqual(seen, [ReplayConfig((2, 1, 256), "bf16"), ReplayConfig((2, 1, 512), "bf16")])
        self.assertEqual(report.batch_for((1, 256)), 8)
        self.assertIsNone(report.batch_for((1, 512)))
        with self.assertRaises(KeyError):
            report.batch_for((1, 1024))

    def test_validates_every_shape_before_running_any_probe(self):
        with patch("batchmargin.shape_plan.find_batch_size") as finder:
            with self.assertRaises(ValueError):
                plan_variable_batches(lambda config: None, [(1, 256), (1, 0)], cap=8)
        finder.assert_not_called()
