import unittest
from unittest.mock import patch

import torch

from batchmargin import tune_adamw8bit
from batchmargin._hybrid_adamw import HybridAdamW
from batchmargin.throughput import ThroughputTrial


class FakeAdamW8bit(torch.optim.Optimizer):
    def __init__(self, params, *, is_paged, lr=.001, **kwargs):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=-.001)
                    self.state[parameter]["state1"] = torch.zeros_like(parameter, dtype=torch.uint8)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AdamW8bitTests(unittest.TestCase):
    def make_step(self, make_optimizer):
        model = torch.nn.Sequential(*(torch.nn.Linear(64, 64, device="cuda") for _ in range(12)))
        optimizer = make_optimizer(model.parameters())
        inputs = torch.ones((4, 64), device="cuda")

        def step():
            optimizer.zero_grad(set_to_none=True)
            model(inputs).square().mean().backward()
            optimizer.step()

        self.is_eight_bit = isinstance(optimizer, (FakeAdamW8bit, HybridAdamW))
        self.is_hybrid = isinstance(optimizer, HybridAdamW)
        return step

    def run_case(self, fused_peaks, *, bit_peak=120, score_offset=0., evaluate=True, unequal=False, hybrid=False, hybrid_offset=0.):
        self.quality_calls = []
        self.hybrid_calls = 0

        def quality(make_optimizer, seed):
            run = self.make_step(make_optimizer)
            run()
            if unequal and self.is_eight_bit:
                run()
            self.quality_calls.append((seed, self.is_eight_bit))
            self.hybrid_calls += self.is_hybrid
            if self.is_hybrid:
                return 0.55 + hybrid_offset
            return 0.55 + (score_offset if self.is_eight_bit else 0.)

        def benchmark(factory, candidates, batch_for, **settings):
            rows = {name: [] for name in candidates}
            for index, fused_peak in enumerate(fused_peaks, 1):
                for name in candidates:
                    reserved = fused_peak if name == "fused" else bit_peak
                    with (
                        patch("torch.cuda.max_memory_allocated", return_value=reserved - 1),
                        patch("torch.cuda.max_memory_reserved", return_value=reserved),
                    ):
                        step = factory(name)
                        step()
                        step()
                    rows[name].append(ThroughputTrial(batch_for(name), index, "ok", 1., 4., reserved))
            return settings["device"], rows

        with (
            patch("batchmargin.adamw8bit._load_adamw8bit", return_value=FakeAdamW8bit),
            patch("batchmargin.adamw8bit._benchmark_trials", side_effect=benchmark),
        ):
            return tune_adamw8bit(
                self.make_step, batch_size=4, budget_bytes=200, repeats=len(fused_peaks),
                warmup_steps=1, measured_steps=1, evaluate_ap=quality if evaluate else None, hybrid=hybrid,
            )

    def test_recommends_only_with_measured_memory_win_and_paired_ap_pass(self):
        report = self.run_case([300, 310], score_offset=-0.004)
        self.assertEqual(report.recommended.variant, "8bit")
        self.assertEqual(report.quality.status, "within_margin")
        self.assertEqual(report.quality.updates_per_seed, (1,) * 5)
        self.assertEqual(len(self.quality_calls), 10)
        self.assertGreater(report.recommended.optimizer_state_bytes, 0)

    def test_skips_quality_gate_if_fused_ever_fits_or_eight_bit_does_not(self):
        for peaks, bit_peak in (([300, 200], 120), ([300, 310], 210)):
            with self.subTest(peaks=peaks, bit_peak=bit_peak):
                report = self.run_case(peaks, bit_peak=bit_peak)
                self.assertIsNone(report.recommended)
                self.assertEqual(self.quality_calls, [])

    def test_withholds_recommendation_on_missing_or_failing_ap(self):
        absent = self.run_case([300, 310], evaluate=False)
        self.assertIsNone(absent.recommended)
        self.assertIn("required", absent.reason)
        failed = self.run_case([300, 310], score_offset=-0.03)
        self.assertIsNone(failed.recommended)
        self.assertEqual(failed.quality.status, "outside_margin")

    def test_quality_callback_must_use_equal_number_of_optimizer_updates(self):
        with self.assertRaisesRegex(ValueError, "same optimizer update count"):
            self.run_case([300, 310], unequal=True)

    def test_hybrid_first_and_full_8bit_fallback_on_ap_failure(self):
        passing = self.run_case([300, 310], hybrid=True)
        self.assertEqual(passing.recommended.variant, "hybrid-12")
        self.assertEqual(self.hybrid_calls, 5)
        self.assertEqual(passing.quality.variant, "hybrid-12")

        fallback = self.run_case([300, 310], hybrid=True, hybrid_offset=-.04)
        self.assertEqual(fallback.recommended.variant, "8bit")
        self.assertEqual([(q.variant, q.status) for q in fallback.quality_checks],
                         [("hybrid-12", "outside_margin"), ("8bit", "within_margin")])

    def test_apply_report_with_scheduler_and_restore_optimizer_state(self):
        report = self.run_case([300, 310], hybrid=True)
        model = torch.nn.Sequential(*(torch.nn.Linear(64, 64, device="cuda") for _ in range(12)))
        with patch("batchmargin.adamw8bit._load_adamw8bit", return_value=FakeAdamW8bit):
            optimizer = report.recommended.make_optimizer(model.parameters())
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.5)
            model(torch.ones(1, 64, device="cuda")).sum().backward()
            optimizer.step()
            scheduler.step()
            restored = report.recommended.make_optimizer(model.parameters())
            restored.load_state_dict(optimizer.state_dict())
        self.assertEqual(len(restored.state), 24)
        self.assertEqual(restored.param_groups[0]["lr"], .0005)
        self.assertEqual(len(restored.param_groups), 2)
