import unittest

from batchmargin import OOMReplayReport, ReplayAttempt, ReplayConfig, explain_oom


class ExplainOOMTests(unittest.TestCase):
    def test_explanation_parses_pytorch_values_and_reports_only_successful_replay(self):
        original = ReplayConfig((64, 3, 128, 128))
        failed = ReplayConfig((32, 3, 128, 128))
        passed = ReplayConfig((16, 3, 128, 128))
        message = "CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 8 GiB of which 320.00 MiB is free."
        replay = OOMReplayReport(
            "cuda:0", ReplayAttempt(original, "oom", 500, 0, .1, message),
            (ReplayAttempt(failed, "oom", 500, 0, .1), ReplayAttempt(passed, "ok", 500, 0, .1)),
        )
        result = explain_oom(replay)
        self.assertEqual(result.requested_bytes, 1610612736)
        self.assertEqual(result.free_bytes, 335544320)
        self.assertEqual(result.verified_alternatives, (passed,))
        self.assertIn("Completed replay: shape (16, 3, 128, 128), fp32.", result.summary())

    def test_unknown_message_and_successful_original_stay_distinct(self):
        result = explain_oom(RuntimeError("HIP out of memory"))
        self.assertIsNone(result.free_bytes)
        self.assertIsNone(result.requested_bytes)
        self.assertIn("did not include", result.summary())
        ok = ReplayAttempt(ReplayConfig((4,)), "ok", 500, 32, .1)
        self.assertIn("completed during replay", explain_oom(OOMReplayReport("cuda:0", ok, ())).summary())
