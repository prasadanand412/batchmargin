import unittest
from unittest.mock import patch

import torch

from batchmargin import audit_gradients, plan_accumulation
from batchmargin.throughput import ThroughputTrial, _ReservedBudgetExceeded


class AccumulationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_verified_fit_can_fall_back_to_cpu_gradient_comparison(self):
        def make_state():
            model = torch.nn.Linear(1, 1, device="cuda")
            return model, torch.optim.SGD(model.parameters(), lr=.01)

        def loss_sum(model, start, stop):
            return model(torch.ones(stop - start, 1, device="cuda")).square().sum()

        with (
            patch("batchmargin.accumulation._compare_cuda_gradients", side_effect=torch.cuda.OutOfMemoryError),
            patch("batchmargin.accumulation.audit_gradients", wraps=audit_gradients) as fallback,
        ):
            plan = plan_accumulation(make_state, loss_sum, effective_batch_size=4, microbatch_sizes=(2,),
                                     budget_bytes=512 * 2**20, mode="verified_fit")
        fallback.assert_called_once()
        self.assertTrue(plan.recommended.gradient_audit.passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fast_gradient_audit_rejects_an_incorrect_split(self):
        def make_state():
            model = torch.nn.Linear(1, 1, bias=False, device="cuda")
            torch.nn.init.ones_(model.weight)
            return model, torch.optim.SGD(model.parameters(), lr=.01)

        def loss_sum(model, start, stop):
            count = stop - start
            loss = model(torch.ones(count, 1, device="cuda")).square().sum()
            return 2 * loss if count == 3 else loss

        with patch("batchmargin.accumulation.audit_gradients") as fallback:
            plan = plan_accumulation(make_state, loss_sum, effective_batch_size=4, microbatch_sizes=(3, 2),
                                     budget_bytes=512 * 2**20, mode="verified_fit")
        fallback.assert_not_called()
        failed, matched = plan.results
        self.assertEqual(failed.audit_status, "gradients differ")
        self.assertEqual(failed.gradient_audit.parameters[0].mismatched_elements, 1)
        self.assertEqual(plan.recommended, matched)
        self.assertTrue(matched.gradient_audit.passed)

    def test_rejects_invalid_sizes_and_normalization(self):
        for sizes, weight in (((0,), None), ((5,), None), ((2, 2), None), ((2,), 0.)):
            with self.subTest(sizes=sizes, weight=weight):
                with self.assertRaises(ValueError):
                    plan_accumulation(None, None, effective_batch_size=4, microbatch_sizes=sizes,
                                      budget_bytes=1, normalization_weight=weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_selects_fastest_fitting_audited_split_and_handles_weighted_tail(self):
        x = torch.arange(1., 6., device="cuda").reshape(-1, 1)
        weights = torch.tensor([1., 2., 3., 4., 5.], device="cuda").reshape(-1, 1)
        optimizer_steps = []
        slices = []
        measuring = False

        def make_state():
            model = torch.nn.Linear(1, 1, bias=False, device="cuda")
            torch.nn.init.ones_(model.weight)
            opt = torch.optim.SGD(model.parameters(), lr=.01)
            opt.register_step_post_hook(lambda *_: optimizer_steps.append(model.weight.item()))
            return model, opt

        def loss_sum(model, start, stop):
            slices.append((measuring, start, stop))
            loss = (model(x[start:stop]).square() * weights[start:stop]).sum()
            # A faster path that changes the objective must not be recommended.
            return loss * 2 if stop - start == 4 else loss

        def benchmark(factory, sizes, batch_for, **settings):
            nonlocal measuring
            result = {}
            measuring = True
            try:
                for size in sizes:
                    self.assertEqual(batch_for(size), 5)
                    memory = 300 if size == 5 else 150
                    previous_steps = len(optimizer_steps)
                    with patch("torch.cuda.max_memory_reserved",
                               side_effect=lambda *_: memory if len(optimizer_steps) > previous_steps else 150):
                        try:
                            factory(size)()
                        except _ReservedBudgetExceeded as exc:
                            result[size] = [ThroughputTrial(5, 1, "over_budget", None, None, exc.reserved_bytes)]
                        else:
                            result[size] = [ThroughputTrial(5, 1, "ok", 1., float(size), memory)]
            finally:
                measuring = False
            return settings["device"], result

        with patch("batchmargin.accumulation._benchmark_trials", side_effect=benchmark):
            plan = plan_accumulation(
                make_state, loss_sum, effective_batch_size=5, microbatch_sizes=(2, 4, 3, 5),
                normalization_weight=15., budget_bytes=200, warmup_steps=0, measured_steps=1, repeats=1,
            )
        by_size = {row.microbatch_size: row for row in plan.results}
        self.assertEqual(len(optimizer_steps), 4)
        self.assertAlmostEqual(optimizer_steps[2], 1 - .01 * 2 * sum(i**3 for i in range(1, 6)) / 15, places=6)
        self.assertEqual(by_size[5].audit_status, "over budget")
        self.assertEqual(by_size[4].audit_status, "gradients differ")
        self.assertEqual(by_size[2].audit_status, "not audited")
        self.assertEqual(plan.recommended.microbatch_sizes, (3, 2))
        self.assertTrue(plan.recommended.gradient_audit.passed)
        self.assertEqual([row[1:] for row in slices if not row[0]], [(0, 5), (0, 4), (4, 5),
                                                                    (0, 5), (0, 3), (3, 5)])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_does_not_recommend_when_full_batch_reference_runs_out_of_memory(self):
        def make_state():
            model = torch.nn.Linear(1, 1, device="cuda")
            return model, torch.optim.SGD(model.parameters(), lr=.01)

        def loss_sum(model, start, stop):
            if stop - start == 5:
                raise torch.cuda.OutOfMemoryError("simulated full reference OOM")
            return model(torch.ones(stop - start, 1, device="cuda")).square().sum()

        plan = plan_accumulation(make_state, loss_sum, effective_batch_size=5, microbatch_sizes=(3,),
                                 budget_bytes=512 * 2**20, warmup_steps=0, measured_steps=2, repeats=1)
        self.assertTrue(plan.results[0].fits_budget)
        self.assertEqual(plan.results[0].audit_status, "full-batch reference OOM")
        self.assertIsNone(plan.recommended)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_stops_before_first_forward_if_setup_exceeds_budget(self):
        def make_state():
            model = torch.nn.Linear(1, 1, device="cuda")
            return model, torch.optim.SGD(model.parameters(), lr=.01)

        def loss_sum(*_):
            self.fail("An over-budget setup must not run a forward pass.")

        with patch("torch.cuda.max_memory_reserved", return_value=101):
            plan = plan_accumulation(make_state, loss_sum, effective_batch_size=4, microbatch_sizes=(4,),
                                     budget_bytes=100, warmup_steps=2, measured_steps=5, repeats=1)
        row, = plan.results
        self.assertEqual(row.audit_status, "over budget")
        self.assertEqual(row.trials[0].status, "over_budget")
        self.assertEqual(row.peak_reserved_bytes, 101)
        self.assertIsNone(row.median_samples_per_second)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_verified_fit_aborts_over_budget_mid_update_then_audits_half_size(self):
        slices = []
        optimizer_steps = []
        last_slice = None

        def make_state():
            nonlocal last_slice
            last_slice = None
            model = torch.nn.Linear(1, 1, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.001)
            optimizer.register_step_post_hook(lambda *_: optimizer_steps.append(last_slice))
            return model, optimizer

        def loss_sum(model, start, stop):
            nonlocal last_slice
            last_slice = stop - start
            slices.append(last_slice)
            return model(torch.ones(last_slice, 1, device="cuda")).square().sum()

        with patch("torch.cuda.max_memory_reserved", side_effect=lambda *_: 150 if last_slice == 4 else 100):
            plan = plan_accumulation(make_state, loss_sum, effective_batch_size=8, microbatch_sizes=(1, 3, 2, 4),
                                     budget_bytes=100, mode="verified_fit")
        self.assertEqual([row.microbatch_size for row in plan.results], [4, 2])
        self.assertEqual(slices, [4, 2, 2, 2, 2, 8, 2, 2, 2, 2])
        self.assertEqual(optimizer_steps, [2])
        self.assertEqual(plan.recommended.microbatch_sizes, (2, 2, 2, 2))
        self.assertTrue(plan.recommended.gradient_audit.passed)
        self.assertIsNone(plan.recommended.median_samples_per_second)
        self.assertIn("Verified fit", plan.summary())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_matching_gradients_do_not_hide_mutated_registered_buffers(self):
        def make_state():
            model = torch.nn.Linear(1, 1, device="cuda")
            model.register_buffer("forwards", torch.zeros((), device="cuda"))
            return model, torch.optim.SGD(model.parameters(), lr=.01)

        def loss_sum(model, start, stop):
            model.forwards.add_(1)
            return model(torch.ones(stop - start, 1, device="cuda")).square().sum()

        plan = plan_accumulation(make_state, loss_sum, effective_batch_size=5, microbatch_sizes=(3,),
                                 budget_bytes=512 * 2**20, warmup_steps=0, measured_steps=1, repeats=1)
        row = plan.results[0]
        self.assertTrue(row.gradient_audit.passed)
        self.assertEqual(row.audit_status, "registered buffers differ")
        self.assertIsNone(plan.recommended)
