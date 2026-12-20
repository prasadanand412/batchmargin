import time
import unittest

import torch

from batchmargin import (
    LossAccumulationConfig,
    LossAccumulationRun,
    accumulated_cross_entropy_step,
    chunked_linear_cross_entropy,
    tune_loss_accumulation,
)


class LossAccumulationTests(unittest.TestCase):
    def test_masked_rows_and_uneven_tail_match_full_update(self):
        x = torch.linspace(-1, 1, 30).reshape(5, 2, 3)
        y = torch.tensor([[0, -100], [1, 3], [-100, -100], [-100, -100], [2, 1]])
        initial = torch.nn.Linear(3, 4, bias=False).state_dict()
        slices = []

        def make_run():
            model = torch.nn.Linear(3, 4, bias=False)
            model.load_state_dict(initial)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)

            def loss(rows, chunk):
                slices.append(rows)
                return chunked_linear_cross_entropy(x[rows], model.weight, y[rows], chunk_size=chunk)

            return LossAccumulationRun(
                model, optimizer, y, loss, linear_head=lambda rows: (x[rows], model.weight),
            )

        expected, actual, skipped = make_run(), make_run(), make_run()
        expected_loss = accumulated_cross_entropy_step(expected, LossAccumulationConfig(5))
        actual_loss = accumulated_cross_entropy_step(actual, LossAccumulationConfig(2, 3))
        skipped_loss = accumulated_cross_entropy_step(
            skipped, LossAccumulationConfig(2, 3, skip_ignored=True),
        )
        self.assertEqual(slices, [slice(0, 5), slice(0, 2), slice(4, 5)])
        torch.testing.assert_close(actual_loss, expected_loss)
        torch.testing.assert_close(actual.model.weight.grad, expected.model.weight.grad)
        torch.testing.assert_close(actual.model.weight, expected.model.weight)
        torch.testing.assert_close(skipped_loss, expected_loss)
        torch.testing.assert_close(skipped.model.weight.grad, expected.model.weight.grad)
        torch.testing.assert_close(skipped.model.weight, expected.model.weight)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native",
                         "Native CUDA allocator required")
    def test_selects_fastest_fit_with_matching_gradients_and_updates(self):
        x = torch.linspace(-1, 1, 48, device="cuda").reshape(12, 4)
        y = torch.arange(12, device="cuda") % 3
        y[::2] = -100

        def make_run():
            model = torch.nn.Linear(4, 3, bias=False, device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)

            def loss(rows, chunk):
                if chunk == 6:
                    torch.empty(384 * 2**20, dtype=torch.uint8, device="cuda")
                if chunk in (None, 2, 4):
                    time.sleep(.035)
                value = chunked_linear_cross_entropy(x[rows], model.weight, y[rows], chunk_size=chunk)
                if chunk == 3:
                    return value + value - value.detach()
                return value

            return LossAccumulationRun(
                model, optimizer, y, loss, linear_head=lambda rows: (x[rows], model.weight),
            )

        reference = LossAccumulationConfig(4)
        configs = tuple(LossAccumulationConfig(6, chunk) for chunk in (2, 3, 4, 6))
        configs += (LossAccumulationConfig(6, 4, skip_ignored=True),)
        budget = 256 * 2**20
        before = torch.cuda.get_per_process_memory_fraction()
        report = tune_loss_accumulation(
            make_run, configs, reference=reference, tokens=12, budget_bytes=budget,
            repeats=2, warmup_steps=1, measured_steps=2,
        )
        baseline, slow, wrong, regular, over, fast = report.results
        self.assertEqual(report.recommended, fast.config, report.summary())
        for row in (baseline, slow, regular, fast):
            self.assertTrue(row.fits and row.audit.passed)
        self.assertLess(wrong.audit.loss_error, .001)
        self.assertGreater(wrong.audit.relative_gradient_error, .01)
        self.assertGreater(wrong.audit.relative_update_error, .01)
        self.assertFalse(wrong.audit.passed)
        self.assertIn("skip ignored", report.summary())
        self.assertFalse(over.fits)
        self.assertIsNone(over.audit)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), before)
