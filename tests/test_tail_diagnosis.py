import unittest
from contextlib import nullcontext
from unittest.mock import patch

from batchmargin import (
    Recommendation, ShapeRecommendation, TailBatchTrace, TailMemoryStep, TailPaddingDecision,
    VariableBatchPlan, VerifiedTailPadding, diagnose_tail_padding,
)
from batchmargin.tail_padding import _TailVerificationFailed


SHAPE = (3, 4, 4)
PLAN = VariableBatchPlan("fp32", (
    ShapeRecommendation(SHAPE, Recommendation("cuda:0", 6, 6, 0, (), 0.)),
))
MIB = 2**20
BUDGET = 300 * MIB
PADDING = VerifiedTailPadding(PLAN, (TailPaddingDecision(SHAPE, 2, 3, 90 * MIB, 150 * MIB),))


def step(index, rows, real_rows, before, peak, *, oom=False):
    return TailMemoryStep(index, (rows, *SHAPE), real_rows, before * MIB, peak * MIB, 80 * MIB, oom)


class TailPaddingDiagnosisTests(unittest.TestCase):
    def setUp(self):
        def mock(*args, **kwargs):
            patcher = patch(*args, **kwargs)
            value = patcher.start()
            self.addCleanup(patcher.stop)
            return value

        self.tracer = mock("batchmargin.tail_diagnosis._trace_batches")
        self.verify = mock("batchmargin.tail_diagnosis.verify_tail_padding", return_value=PADDING)
        mock("torch.cuda.is_available", return_value=True)
        mock("torch.cuda.device", return_value=nullcontext())
        self.make_trial = lambda: None
        self.workload = lambda *_: None
        self.head = step(1, 6, 6, 0, 160)
        self.tail = step(2, 2, 2, 160, 350)
        self.padded = step(2, 3, 2, 160, 160)

    def diagnose(self):
        return diagnose_tail_padding(PLAN, self.make_trial, self.workload, budget_bytes=BUDGET)

    def test_finds_first_spike_and_replays_the_verified_replacement(self):
        later = step(3, 6, 6, 350, 350)
        replay_later = step(3, 6, 6, 160, 180)
        self.tracer.side_effect = [
            TailBatchTrace(40 * MIB, (self.head, self.tail, later)),
            TailBatchTrace(40 * MIB, (self.head, self.padded, replay_later)),
        ]
        report = self.diagnose()
        self.assertEqual(report.first_spike, self.tail)
        self.assertEqual(report.replacement, self.padded)
        self.assertTrue(report.padding_passed)
        self.assertEqual(report.replacement.dummy_rows, 1)
        self.assertIn("Batch 2", report.summary())
        self.assertIn("1 masked", report.summary())
        self.verify.assert_called_once_with(
            PLAN, self.workload, [(SHAPE, 2)], device="cuda:0",
            budget_bytes=BUDGET, repeats=2, require_padding=True,
        )
        self.assertIs(self.tracer.call_args.args[2], PADDING)

    def test_under_budget_and_full_batch_failure_skip_the_padding_probe(self):
        for original, failure in ((self.head, False), (step(1, 6, 6, 0, 350), True)):
            with self.subTest(failure=failure):
                self.tracer.return_value = TailBatchTrace(40 * MIB, (original,))
                report = self.diagnose()
                self.assertFalse(report.padding_passed)
                self.assertEqual(report.first_spike, original if failure else None)
                self.assertIsNone(report.replay)
        self.verify.assert_not_called()

    def test_oom_at_short_tail_can_pass_with_a_longer_replay(self):
        oom = step(2, 2, 2, 160, 180, oom=True)
        self.tracer.side_effect = [
            TailBatchTrace(40 * MIB, (self.head, oom)),
            TailBatchTrace(40 * MIB, (self.head, self.padded, step(3, 6, 6, 160, 180))),
        ]
        report = self.diagnose()
        self.assertTrue(report.first_spike.oom)
        self.assertTrue(report.padding_passed)
        self.assertIsNone(report.issue)

    def test_isolated_pass_is_not_a_replay_pass(self):
        self.tracer.side_effect = [
            TailBatchTrace(40 * MIB, (self.head, self.tail)),
            TailBatchTrace(40 * MIB, (self.head, step(2, 3, 2, 160, 320))),
        ]
        report = self.diagnose()
        self.assertFalse(report.padding_passed)
        self.assertIs(report.verified_padding, PADDING)
        self.assertIn("still failed", report.issue)

    def test_no_verified_candidate_returns_the_original_diagnosis(self):
        self.tracer.return_value = TailBatchTrace(40 * MIB, (self.head, self.tail))
        self.verify.side_effect = _TailVerificationFailed("No tail size fit.")
        report = self.diagnose()
        self.assertEqual(report.first_spike, self.tail)
        self.assertEqual(report.issue, "No tail size fit.")
        self.assertIsNone(report.replacement)

    def test_reordered_replay_raises(self):
        self.tracer.side_effect = [
            TailBatchTrace(40 * MIB, (self.head, self.tail)),
            TailBatchTrace(40 * MIB, (self.padded, self.head)),
        ]
        with self.assertRaisesRegex(ValueError, "in order"):
            self.diagnose()

