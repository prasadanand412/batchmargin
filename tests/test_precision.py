import random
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

    def test_validates_gradient_limits(self):
        for parameter, value in (("min_gradient_cosine", 1.1), ("min_gradient_cosine", float("nan")),
                                 ("max_relative_gradient_error", -.1)):
            with self.subTest(parameter=parameter, value=value):
                with self.assertRaisesRegex(ValueError, parameter):
                    tune_precision(None, batch_size=1, budget_bytes=1, **{parameter: value})

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    def test_gradient_limits_reject_fast_candidate_with_reversed_gradients(self):
        inputs = torch.ones(8, 4, device="cuda")

        def factory():
            model = torch.nn.Linear(4, 2, device="cuda")

            def loss():
                value = model(inputs).float().square().mean()
                if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
                    return -value
                return value

            return OneBatchRun(model, torch.optim.SGD(model.parameters(), lr=.001), loss)

        def benchmark(make_step, modes, batch_for, **settings):
            rates = {"fp32": 120., "tf32": 100., "bf16": 200., "fp16": 110.}
            trials = {}
            for mode in modes:
                make_step(mode)()
                trials[mode] = [ThroughputTrial(batch_for(mode), 1, "ok", 1., rates[mode], 0)]
            return settings["device"], trials

        settings = dict(batch_size=8, budget_bytes=512 * 2**20, warmup_steps=0, measured_steps=1, repeats=1)
        with patch("batchmargin.precision._benchmark_trials", side_effect=benchmark):
            for limits, rejection in (({"min_gradient_cosine": .995}, "cosine below"),
                                      ({"max_relative_gradient_error": .05}, "relative L2 exceeds")):
                with self.subTest(limits=limits):
                    report = tune_precision(factory, **settings, **limits)
                    self.assertEqual(report.performance_winner.mode, "bf16")
                    rejected = report.performance_winner
                    self.assertFalse(rejected.gradient_check_passed)
                    self.assertIn(rejection, rejected.audit_status)
                    self.assertLess(rejected.min_gradient_cosine, -.99)
                    self.assertEqual(report.recommended.mode, "fp32")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp16_overflow_restores_batchnorm_buffers_and_rng_in_timing_and_audit(self):
        inputs = torch.arange(8, device="cuda", dtype=torch.float32).reshape(-1, 1)
        fp16_runs = []

        def factory():
            norm = torch.nn.BatchNorm1d(1, device="cuda")
            linear = torch.nn.Linear(1, 1, device="cuda")
            model = torch.nn.Sequential(norm, linear)
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            attempts = []

            def loss():
                if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16:
                    if not attempts:
                        fp16_runs.append(attempts)
                    attempts.append((norm.num_batches_tracked.item(), norm.running_mean.item(),
                                     torch.rand(()).item(), torch.rand((), device="cuda").item(),
                                     random.random()))
                # This stays finite in forward, but scaled FP16 backward overflows.
                return model(inputs).float().mean() * 16

            return OneBatchRun(model, optimizer, loss)

        report = tune_precision(factory, batch_size=8, budget_bytes=512 * 2**20,
                                warmup_steps=0, measured_steps=2, repeats=1)
        fp16 = next(row for row in report.results if row.mode == "fp16")
        self.assertEqual(fp16.trials[0].status, "ok")
        skipped = fp16.trials[0].skipped_updates
        self.assertGreater(skipped, 0)
        timed, audit = fp16_runs
        self.assertEqual(len(timed), skipped + 2)
        self.assertEqual([trial[0] for trial in timed], [0] * (skipped + 1) + [1])
        self.assertTrue(all(attempt == timed[0] for attempt in timed[:skipped + 1]))
        self.assertNotEqual(timed[0][2:], timed[-1][2:])
        self.assertGreater(len(audit), 1)
        self.assertTrue(all(attempt == audit[0] for attempt in audit))
        self.assertTrue(fp16.gradient_check_passed, fp16.audit_status)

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
