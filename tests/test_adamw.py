import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from batchmargin import AdamWResult, OneBatchRun, tune_adamw
from batchmargin.adamw import _paired_speed, _recommend
from batchmargin.throughput import ThroughputTrial


class AdamWTunerTests(unittest.TestCase):
    def test_recommendation_accepts_one_slow_pair_when_updates_match(self):
        def result(variant, speeds, matches):
            trials = tuple(
                ThroughputTrial(8, index, "ok", 1., rate, 128)
                for index, rate in enumerate(speeds, 1)
            )
            return AdamWResult(variant, trials, 64, 128, matches)

        plain = result("plain", [100] * 6, True)
        foreach = result("foreach", [103] * 6, True)
        fused_mismatch = result("fused", [90, 122, 120, 118, 123, 120], False)
        foreach = replace(foreach, paired_speed=_paired_speed(plain.trials, foreach.trials, .05))
        fused_mismatch = replace(fused_mismatch, paired_speed=_paired_speed(plain.trials, fused_mismatch.trials, .05))
        self.assertFalse(foreach.paired_speed.passed)
        self.assertEqual(fused_mismatch.paired_speed.wins, 5)
        self.assertIsNone(_recommend((plain, foreach, fused_mismatch), "plain"))
        fused_match = replace(
            fused_mismatch, updates_match=True, training_path_warning="independent updates differ",
        )
        self.assertIs(_recommend((plain, foreach, fused_match), "plain"), fused_match)

    def test_pairing_uses_repeat_ids_and_requires_complete_consistent_trials(self):
        def row(repeat, rate, status="ok"):
            return ThroughputTrial(8, repeat, status, 1., rate, 128)

        baseline = (row(1, 100.), row(2, 120.), row(3, 110.))
        candidate = (row(3, 105.), row(2, 130.), row(1, 109.))
        paired = _paired_speed(baseline, candidate, .05)
        self.assertEqual(paired.ratios, (1.09, 130 / 120, 105 / 110))
        self.assertTrue(paired.passed)
        self.assertIsNone(_paired_speed(baseline, candidate[1:], .05))
        self.assertIsNone(_paired_speed(baseline, (*candidate[:2], row(1, None, "oom")), .05))
        inconsistent = (row(3, 105.), row(2, 120.), row(1, 105.))
        self.assertFalse(_paired_speed(baseline, inconsistent, .05).passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rejects_non_finite_training_path_despite_replay_and_speed_pass(self):
        import weakref

        model_weights = []

        def make_run():
            model = torch.nn.Linear(1, 1, bias=False, device="cuda")
            model_weights.append(weakref.ref(model.weight))
            optimizer = torch.optim.AdamW(model.parameters())
            return OneBatchRun(model, optimizer, lambda: model.weight.sum())

        original_step = torch.optim.AdamW.step

        def changed_step(optimizer):
            result = original_step(optimizer)
            group = optimizer.param_groups[0]
            weight = group["params"][0]
            state = optimizer.state[weight]
            if group["fused"] and any(ref() is weight for ref in model_weights):
                # Keep optimizer-only replay intact. A real model first drifts,
                # then produces non-finite optimizer state on the later check.
                if state["step"].item() == 1:
                    with torch.no_grad():
                        weight.add_(.1)
                else:
                    state["exp_avg"].fill_(float("nan"))
            return result

        def measured_trials(factory, variants, batch_for, **settings):
            rows = {}
            for variant in variants:
                rate = 150. if variant == "fused" else 100.
                rows[variant] = []
                for repeat in (1, 2):
                    factory(variant)()
                    rows[variant].append(ThroughputTrial(batch_for(variant), repeat, "ok", 1., rate, 128))
            return settings["device"], rows

        with (
            patch.object(torch.optim.AdamW, "step", changed_step),
            patch("batchmargin.adamw._benchmark_trials", side_effect=measured_trials),
        ):
            report = tune_adamw(make_run, batch_size=1, warmup_steps=0, measured_steps=1,
                                repeats=2, verify_steps=2)
        fused = next(row for row in report.results if row.variant == "fused")
        self.assertTrue(fused.updates_match)
        self.assertTrue(fused.paired_speed.passed)
        self.assertTrue(fused.training_path_non_finite)
        self.assertIn("Training-path failure: non-finite", report.summary())
        self.assertIsNone(report.recommended)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_tunes_all_modes_and_reports_speed_and_vram(self):
        live = torch.nn.Linear(16, 4, device="cuda")
        original = live.weight.detach().clone()
        features = torch.linspace(-1, 1, 128, device="cuda").reshape(8, 16)
        labels = torch.linspace(-1, 1, 32, device="cuda").reshape(8, 4)

        def make_run():
            model = torch.nn.Linear(16, 4, device="cuda")
            model.load_state_dict(live.state_dict())
            optimizer = torch.optim.AdamW([
                {"params": [model.weight], "lr": .002, "amsgrad": True},
                {"params": [model.bias], "lr": .001, "weight_decay": 0.},
            ])
            return OneBatchRun(model, optimizer, lambda: (model(features) - labels).square().mean())

        report = tune_adamw(make_run, batch_size=8, warmup_steps=1, measured_steps=2, repeats=2)
        self.assertEqual([row.variant for row in report.results], ["plain", "foreach", "fused"])
        for row in report.results:
            with self.subTest(variant=row.variant):
                self.assertTrue(row.updates_match, row.verification_issue)
                self.assertGreater(row.median_samples_per_second, 0)
                self.assertGreater(row.peak_allocated_bytes, 0)
                self.assertGreaterEqual(row.peak_reserved_bytes, row.peak_allocated_bytes)
        torch.testing.assert_close(live.weight, original, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_flags_a_changed_fused_update(self):
        batch = torch.ones((2, 3), device="cuda")

        def make_run():
            model = torch.nn.Linear(3, 1, device="cuda")
            optimizer = torch.optim.AdamW(model.parameters())
            return OneBatchRun(model, optimizer, lambda: model(batch).square().mean())

        original_update = torch.optim.AdamW.step

        def changed_update(optimizer):
            result = original_update(optimizer)
            group = optimizer.param_groups[0]
            if group["fused"]:
                with torch.no_grad():
                    group["params"][0].add_(0.1)
            return result

        with patch.object(torch.optim.AdamW, "step", changed_update):
            report = tune_adamw(
                make_run, batch_size=2, warmup_steps=0, measured_steps=1, repeats=2, verify_steps=1,
            )
        fused = next(row for row in report.results if row.variant == "fused")
        self.assertFalse(fused.updates_match)
        self.assertIn("differs for weight", fused.verification_issue)
        self.assertGreater(fused.median_samples_per_second, 0)
        self.assertNotEqual(report.recommended, fused)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_training_warning_can_coexist_with_matching_optimizer_replay(self):
        def make_run():
            model = torch.nn.Linear(1, 1, bias=False, device="cuda")
            torch.nn.init.zeros_(model.weight)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)

            def loss():
                weight = model.weight.reshape(())
                return torch.where(weight < -.0009998, -weight, weight)

            return OneBatchRun(model, optimizer, loss)

        original_update = torch.optim.AdamW.step

        def changed_update(optimizer):
            result = original_update(optimizer)
            group = optimizer.param_groups[0]
            if group["fused"]:
                with torch.no_grad():
                    group["params"][0].add_(4e-7)
            return result

        with patch.object(torch.optim.AdamW, "step", changed_update):
            report = tune_adamw(
                make_run, batch_size=1, warmup_steps=0, measured_steps=1, repeats=2, verify_steps=2,
            )
        fused = next(row for row in report.results if row.variant == "fused")
        self.assertTrue(fused.updates_match, fused.verification_issue)
        self.assertIn("after 2 step(s)", fused.training_path_warning)
        self.assertIn("Training-path warning:", report.summary())
