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

    def test_precompute_weights_uneven_microbatches_before_bf16_rounding(self):
        x = torch.linspace(-1, 1, 30).reshape(5, 2, 3)
        y = torch.tensor([[0, -7], [1, 3], [-7, -7], [-7, -7], [2, 1]])
        model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 4, bias=False))

        def make_run():
            current = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 4, bias=False))
            current.load_state_dict(model.state_dict())
            optimizer = torch.optim.AdamW(current.parameters(), lr=.001)

            def linear_head(rows):
                return current[0](x[rows]).bfloat16(), current[1].weight.bfloat16()

            def loss(rows, chunk):
                features, weight = linear_head(rows)
                return chunked_linear_cross_entropy(features, weight, y[rows], chunk_size=chunk, ignore_index=-7)

            return LossAccumulationRun(current, optimizer, y, loss, -7, linear_head=linear_head)

        for skip in (False, True):
            with self.subTest(skip_ignored=skip):
                reference, candidate = make_run(), make_run()
                recompute = LossAccumulationConfig(2, 3, skip_ignored=skip)
                precompute = LossAccumulationConfig(2, 3, skip_ignored=skip, precompute_gradients=True)
                for _ in range(2):
                    expected = accumulated_cross_entropy_step(reference, recompute)
                    actual = accumulated_cross_entropy_step(candidate, precompute)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    for param, ref in zip(candidate.model.parameters(), reference.model.parameters(), strict=True):
                        torch.testing.assert_close(param.grad, ref.grad, atol=0, rtol=0)
                        torch.testing.assert_close(param, ref, atol=0, rtol=0)
                        torch.testing.assert_close(candidate.optimizer.state[param], reference.optimizer.state[ref],
                                                   atol=0, rtol=0)

    def test_precompute_requires_chunk_size_and_linear_head(self):
        with self.assertRaisesRegex(ValueError, "requires a chunk size"):
            LossAccumulationConfig(2, precompute_gradients=True)
        model = torch.nn.Linear(3, 4, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        run = LossAccumulationRun(model, optimizer, torch.zeros(2, dtype=torch.long), lambda rows, chunk: None)
        with self.assertRaisesRegex(ValueError, "require LossAccumulationRun.linear_head"):
            accumulated_cross_entropy_step(run, LossAccumulationConfig(2, 2, precompute_gradients=True))

    def test_final_block_preserves_context_and_local_indices(self):
        x = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3) / 30
        y = torch.tensor([[-7, 1], [2, -7], [-7, -7], [-7, -7], [0, 1]])
        initial = torch.nn.Linear(3, 3, bias=False).state_dict()
        calls = []

        def make_run():
            model = torch.nn.Linear(3, 3, bias=False)
            model.load_state_dict(initial)
            opt = torch.optim.AdamW(model.parameters())

            def head(rows):
                return x[rows].cumsum(dim=1), model.weight

            def selected(rows, keep):
                calls.append((rows, keep.tolist()))
                features, weight = head(rows)
                return features.flatten(0, 1).index_select(0, keep), weight

            def loss(rows, chunk):
                return chunked_linear_cross_entropy(*head(rows), y[rows], chunk_size=chunk, ignore_index=-7)

            return LossAccumulationRun(model, opt, y, loss, -7, linear_head=head, final_block_head=selected)

        for precompute in (False, True):
            calls.clear()
            ref, candidate = make_run(), make_run()
            options = dict(skip_ignored=True, precompute_gradients=precompute)
            expected = accumulated_cross_entropy_step(ref, LossAccumulationConfig(2, 2, **options))
            actual = accumulated_cross_entropy_step(
                candidate, LossAccumulationConfig(2, 2, skip_final_block_rows=True, **options),
            )
            self.assertEqual(calls, [(slice(0, 2), [1, 2])])
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(candidate.model.weight.grad, ref.model.weight.grad)
            torch.testing.assert_close(candidate.model.weight, ref.model.weight)

    def test_final_block_requires_opt_in_and_callback(self):
        with self.assertRaisesRegex(ValueError, "skip_ignored"):
            LossAccumulationConfig(2, 2, skip_final_block_rows=True)
        model = torch.nn.Linear(3, 4, bias=False)
        run = LossAccumulationRun(model, torch.optim.SGD(model.parameters(), lr=.1),
                                  torch.tensor([0, -100]), lambda rows, chunk: None,
                                  linear_head=lambda rows: (torch.ones(2, 3), model.weight))
        with self.assertRaisesRegex(ValueError, "final_block_head"):
            accumulated_cross_entropy_step(run, LossAccumulationConfig(
                2, 2, skip_ignored=True, skip_final_block_rows=True,
            ))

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
                if chunk == 5:
                    return value + 1
                return value

            def linear_head(rows):
                size = rows.stop - rows.start
                if size == 7:
                    torch.empty(384 * 2**20, dtype=torch.uint8, device="cuda")
                if size in (5, 6):
                    time.sleep(.035)
                weight = model.weight
                if size == 5:
                    weight = weight + (weight - weight.detach())
                return x[rows], weight

            def selected(rows, keep):
                features, weight = linear_head(rows)
                return features.index_select(0, keep), weight

            return LossAccumulationRun(
                model, optimizer, y, loss, linear_head=linear_head, final_block_head=selected,
            )

        reference = LossAccumulationConfig(4)
        configs = tuple(LossAccumulationConfig(6, chunk) for chunk in (2, 3, 4, 5, 6))
        configs += (LossAccumulationConfig(6, 4, skip_ignored=True),)
        configs += tuple(
            LossAccumulationConfig(rows, 4, skip_ignored=True, precompute_gradients=True) for rows in (5, 7, 12)
        )
        configs += tuple(
            LossAccumulationConfig(rows, 4, skip_ignored=True, precompute_gradients=True,
                                   skip_final_block_rows=True) for rows in (5, 7, 12)
        )
        budget = 256 * 2**20
        before = torch.cuda.get_per_process_memory_fraction()
        report = tune_loss_accumulation(
            make_run, configs, reference=reference, tokens=12, budget_bytes=budget,
            repeats=2, warmup_steps=1, measured_steps=2,
        )
        (baseline, slow, wrong, regular, wrong_loss, over, skipped, wrong_precomputed, over_precomputed,
         fast, wrong_final, over_final, final) = report.results
        self.assertIn(report.recommended, (fast.config, final.config), report.summary())
        self.assertTrue(final.config.skip_final_block_rows)
        self.assertIn("skip final-block rows", report.summary())
        self.assertTrue(fast.config.precompute_gradients)
        for row in (baseline, slow, regular, skipped, fast, final):
            self.assertTrue(row.fits and row.audit.passed)
        for row in (wrong, wrong_precomputed, wrong_final):
            self.assertLess(row.audit.loss_error, .001)
            self.assertGreater(row.audit.relative_gradient_error, .01)
            self.assertGreater(row.audit.relative_update_error, .01)
            self.assertFalse(row.audit.passed)
        self.assertTrue(wrong_loss.fits)
        self.assertGreater(wrong_loss.audit.loss_error, .001)
        self.assertLess(wrong_loss.audit.relative_gradient_error, .01)
        self.assertLess(wrong_loss.audit.relative_update_error, .01)
        self.assertFalse(wrong_loss.audit.passed)
        self.assertIn("skip ignored", report.summary())
        self.assertIn("precomputed gradients", report.summary())
        for row in (over, over_precomputed, over_final):
            self.assertFalse(row.fits)
            self.assertIsNone(row.audit)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), before)
