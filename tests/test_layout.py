import unittest
from unittest.mock import patch

import torch

from batchmargin import OneBatchRun, tune_layout
from batchmargin.throughput import ThroughputTrial


class LayoutTunerTests(unittest.TestCase):
    def test_rejects_invalid_budget_before_running_factory(self):
        with self.assertRaisesRegex(ValueError, "budget_bytes"):
            tune_layout(lambda _: self.fail("factory was called"), batch_size=2, budget_bytes=0)

    def tuner_report(self, reservations, *, mismatch=False):
        inputs = torch.ones((2, 3, 8, 8), device="cuda")
        audited_formats = []

        def factory(fmt, audit=False):
            model = torch.nn.Conv2d(3, 5, 3).to(device="cuda", memory_format=fmt)
            self.assertTrue(model.weight.is_contiguous(memory_format=fmt))
            optimizer = torch.optim.AdamW(model.parameters())
            if audit:
                audited_formats.append(fmt)
            multiplier = 2 if mismatch and fmt == torch.channels_last else 1

            def loss():
                return model(inputs.contiguous(memory_format=fmt)).square().mean() * multiplier

            return OneBatchRun(model, optimizer, loss)

        def measure(make_step, names, batch_for, **settings):
            self.assertTrue(settings["counterbalance"])
            trials = {}
            for name in names:
                trials[name] = []
                for repeat, reserved in enumerate(reservations[name], 1):
                    with patch("torch.cuda.max_memory_reserved", return_value=reserved):
                        step = make_step(name)
                        if reserved is not None:
                            step()
                        del step
                    rate = 150. if name == "channels_last" else 100.
                    status = "oom" if reserved is None else "ok"
                    trials[name].append(ThroughputTrial(
                        batch_for(name), repeat, status, 1. if reserved is not None else None,
                        rate if reserved is not None else None, reserved,
                    ))
            return settings["device"], trials

        rng = torch.random.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state().clone()
        with patch("batchmargin.layout._benchmark_trials", side_effect=measure):
            report = tune_layout(
                factory, batch_size=2, budget_bytes=200, warmup_steps=0, measured_steps=1, repeats=2,
                make_audit_run=lambda fmt: factory(fmt, audit=True),
            )
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        return report, audited_formats

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_channels_last_can_use_over_budget_contiguous_as_audit_reference(self):
        report, audit_formats = self.tuner_report({"contiguous": [250, 250], "channels_last": [180, 200]})
        baseline, candidate = report.results
        self.assertFalse(baseline.fits_budget)
        self.assertIs(report.recommended, candidate)
        self.assertTrue(candidate.gradients_match)
        self.assertEqual(candidate.memory_format, torch.channels_last)
        self.assertEqual(candidate.peak_reserved_bytes, 200)
        self.assertEqual(audit_formats, [torch.contiguous_format, torch.channels_last])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fast_layout_with_different_gradients_is_rejected(self):
        report, _ = self.tuner_report({"contiguous": [190, 190], "channels_last": [180, 180]}, mismatch=True)
        baseline, candidate = report.results
        self.assertIs(report.recommended, baseline)
        self.assertTrue(candidate.fits_budget)
        self.assertFalse(candidate.gradients_match)
        self.assertEqual(candidate.verification_issue, "gradient audit failed")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_does_not_recommend_oom_or_over_budget_layout(self):
        report, audit_formats = self.tuner_report({"contiguous": [190, 201], "channels_last": [180, None]})
        self.assertIsNone(report.recommended)
        self.assertIn("timing trial ran out", report.results[1].verification_issue)
        self.assertEqual(audit_formats, [])

