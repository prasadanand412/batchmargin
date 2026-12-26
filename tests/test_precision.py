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

    def test_noninferiority_accepts_clear_improvement_and_equivalence_does_not(self):
        scores = lambda mode, seed: .5 if mode == "fp32" else .54 + seed * .005
        args = (scores, "bf16", (0, 1, 2, 3, 4), .01)
        better = _compare_quality(*args)
        self.assertEqual(better.status, "better")
        self.assertTrue(better.passed)
        self.assertGreater(better.lower_bound, .01)
        equivalent = _compare_quality(*args, rule="equivalence")
        self.assertEqual(equivalent.status, "outside_margin")
        self.assertFalse(equivalent.passed)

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
                with settings["trial_context"](mode):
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
        fp32_calls = 0

        def factory():
            model = torch.nn.Linear(4, 2, device="cuda")

            def loss():
                nonlocal fp32_calls
                matmul = torch.backends.cuda.matmul
                strict = matmul.fp32_precision == "ieee" if hasattr(matmul, "fp32_precision") else not matmul.allow_tf32
                if not torch.is_autocast_enabled("cuda") and strict:
                    fp32_calls += 1
                return model(inputs).float().square().mean()

            return OneBatchRun(model, torch.optim.SGD(model.parameters(), lr=.001), loss)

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
        self.assertEqual(fp32_calls, 2 * (1 + 2) + 1)  # Timed runs plus one reference audit.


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
                with settings["trial_context"](mode):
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


    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    def test_quality_gate_tries_next_faster_mode_and_reuses_fp32_scores(self):
        inputs = torch.ones(8, 4, device="cuda")
        evaluated = []

        def factory():
            model = torch.nn.Linear(4, 2, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            return OneBatchRun(model, optimizer, lambda: model(inputs).float().square().mean())

        def benchmark(make_step, modes, batch_for, **settings):
            rates = {"fp32": 100., "tf32": 150., "bf16": 200., "fp16": 90.}
            trials = {}
            for mode in modes:
                with settings["trial_context"](mode):
                    make_step(mode)()
                trials[mode] = [ThroughputTrial(batch_for(mode), 1, "ok", 1., rates[mode], 0)]
            return settings["device"], trials

        def evaluate(mode, seed):
            evaluated.append((mode, seed))
            return {"fp32": .5, "bf16": .47, "tf32": .55}[mode]

        seeds = (10, 11, 12)
        with patch("batchmargin.precision._benchmark_trials", side_effect=benchmark):
            report = tune_precision(factory, batch_size=8, budget_bytes=512 * 2**20,
                                    warmup_steps=0, measured_steps=1, repeats=1,
                                    evaluate_quality=evaluate, quality_seeds=seeds)
        self.assertEqual(report.fastest.mode, "bf16")
        self.assertEqual(report.recommended.mode, "tf32")
        self.assertEqual([(q.mode, q.status) for q in report.quality_checks],
                         [("bf16", "outside_margin"), ("tf32", "better")])
        self.assertEqual([seed for mode, seed in evaluated if mode == "fp32"], list(seeds))
        self.assertIn("Held-out quality (bf16)", report.summary())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_flags_restore_before_cleanup_when_trial_sync_ooms(self):
        backends = (torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn,
                    getattr(torch.backends.cudnn, "conv", None))
        settings = (
            [(backend, "fp32_precision") for backend in backends]
            if all(hasattr(backend, "fp32_precision") for backend in backends)
            else [(torch.backends.cuda.matmul, "allow_tf32"), (torch.backends.cudnn, "allow_tf32")]
        )

        def flags():
            return tuple(getattr(backend, attr) for backend, attr in settings)

        inputs = torch.ones(4, 2, device="cuda")
        sync = torch.cuda.synchronize
        observed = []

        def sync_once(*args, **kwargs):
            observed.append(flags())
            # Initial cleanup is call one. Call two is the post-warmup sync.
            if len(observed) == 2:
                raise torch.cuda.OutOfMemoryError("forced post-warmup OOM")
            return sync(*args, **kwargs)

        def factory():
            model = torch.nn.Linear(2, 2, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            return OneBatchRun(model, optimizer, lambda: model(inputs).float().square().mean())

        with precision_settings("tf32"):
            before = flags()
            with patch("torch.cuda.synchronize", side_effect=sync_once):
                report = tune_precision(factory, batch_size=4, budget_bytes=512 * 2**20,
                                        warmup_steps=1, measured_steps=2, repeats=1)
            self.assertEqual(flags(), before)
        self.assertNotEqual(observed[1], before)
        self.assertEqual(observed[2], before)
        self.assertEqual(report.results[0].trials[0].status, "oom")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_budget_includes_live_allocator_reservations(self):
        inputs = torch.ones(4, 2, device="cuda")
        original_reservation = torch.empty(16 * 2**20, dtype=torch.uint8, device="cuda")

        def factory():
            model = torch.nn.Linear(2, 2, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            return OneBatchRun(model, optimizer, lambda: model(inputs).float().square().mean())

        report = tune_precision(factory, batch_size=4, budget_bytes=12 * 2**20,
                                warmup_steps=0, measured_steps=1, repeats=1)
        self.assertTrue(all(row.peak_reserved_bytes >= original_reservation.nbytes
                            for row in report.results if row.trials))
        self.assertFalse(any(row.fits_budget for row in report.results))
        self.assertIsNone(report.recommended)
