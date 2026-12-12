import unittest
from unittest.mock import patch

import torch

from batchmargin import OneBatchRun, precision_settings, tune_precision
from batchmargin.precision import _compare_quality
from batchmargin.throughput import ThroughputTrial


class PrecisionTests(unittest.TestCase):
    def test_restores_backend_flags_on_error(self):
        backends = (torch.backends.cuda.matmul, torch.backends.cudnn)
        for mode in ("fp32", "tf32"):
            before = [backend.allow_tf32 for backend in backends]
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with precision_settings(mode):
                    raise RuntimeError("sentinel")
            self.assertEqual([backend.allow_tf32 for backend in backends], before)

    def test_quality_interval_requires_paired_scores_inside_margin(self):
        seeds = (1, 2, 3, 4, 5)
        within = _compare_quality(lambda mode, seed: .5 if mode == "fp32" else .495, "bf16", seeds, .01)
        self.assertEqual(within.status, "within_margin")
        self.assertEqual(len(within.seed_scores), 5)
        inconclusive = _compare_quality(
            lambda mode, seed: .5 if mode == "fp32" else .5 + (-1)**seed * .02, "bf16", seeds, .01,
        )
        self.assertEqual(inconclusive.status, "inconclusive")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_tuner_defaults_to_short_test_without_quality_claim(self):
        inputs = torch.ones(8, 4, device="cuda")

        def factory():
            model = torch.nn.Linear(4, 2, device="cuda")
            return OneBatchRun(model, torch.optim.SGD(model.parameters(), lr=.001),
                               lambda: model(inputs).float().square().mean())

        flags = [torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32]
        settings = dict(batch_size=8, budget_bytes=512 * 2**20, warmup_steps=1, measured_steps=2, repeats=2)
        report = tune_precision(factory, **settings)
        self.assertIsNotNone(report.fastest)
        self.assertIs(report.fastest, report.recommended)
        self.assertIsNone(report.quality)
        self.assertIn("not evaluated", report.summary())
        self.assertEqual(flags, [torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32])
        self.assertTrue(report.results[0].fits_budget)
        self.assertEqual(report.results[0].worst_relative_gradient_error, 0.)


    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    def test_faster_mode_is_recommended_only_if_optional_quality_check_passes(self):
        inputs = torch.ones(8, 4, device="cuda")

        def factory():
            model = torch.nn.Linear(4, 2, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            return OneBatchRun(model, optimizer, lambda: model(inputs).float().square().mean())

        def benchmark(make_step, modes, batch_for, **settings):
            trials = {}
            for mode in modes:
                make_step(mode)()
                rate = 200. if mode == "bf16" else 100.
                trials[mode] = [ThroughputTrial(batch_for(mode), 1, "ok", 1., rate, 0)]
            return settings["device"], trials

        settings = dict(batch_size=8, budget_bytes=512 * 2**20, warmup_steps=0, measured_steps=1, repeats=1)
        for candidate_score, expected in ((.499, "bf16"), (.47, "fp32")):
            with self.subTest(score=candidate_score), patch(
                "batchmargin.precision._benchmark_trials", side_effect=benchmark,
            ):
                report = tune_precision(
                    factory, **settings,
                    evaluate_quality=lambda mode, seed: .5 if mode == "fp32" else candidate_score,
                )
                self.assertEqual(report.fastest.mode, "bf16")
                self.assertEqual(report.recommended.mode, expected)
                self.assertEqual(report.quality.status, "within_margin" if expected == "bf16" else "outside_margin")
