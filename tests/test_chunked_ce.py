import time
import unittest

import torch

from batchmargin import OneBatchRun, chunked_linear_cross_entropy, tune_chunked_cross_entropy


class ChunkedCrossEntropyTests(unittest.TestCase):
    def test_chunked_loss_and_gradients_match_with_ignored_targets_and_short_tail(self):
        torch.manual_seed(12)
        inputs = torch.randn(2, 5, 7, requires_grad=True)
        weight = torch.randn(11, 7, requires_grad=True)
        targets = torch.tensor([[0, 1, -100, 3, 4], [5, 6, -100, 8, 9]])
        expected = chunked_linear_cross_entropy(inputs, weight, targets)
        expected_grads = torch.autograd.grad(expected, (inputs, weight))
        loss = chunked_linear_cross_entropy(inputs, weight, targets, chunk_size=3)
        actual_grads = torch.autograd.grad(loss, (inputs, weight))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(actual_grads, expected_grads)
        self.assertEqual(torch.count_nonzero(actual_grads[0][targets == -100]).item(), 0)

    def test_skip_ignored_custom_index_and_empty_projection(self):
        x = torch.randn(5, 3, requires_grad=True)
        w = torch.randn(4, 3, requires_grad=True)
        for y in (torch.tensor([0, -7, 3, -7, 1]), torch.full((5,), -7)):
            expected = chunked_linear_cross_entropy(x, w, y, ignore_index=-7)
            actual = chunked_linear_cross_entropy(x, w, y, chunk_size=2, ignore_index=-7, skip_ignored=True)
            torch.testing.assert_close(actual, expected, equal_nan=True)
            torch.testing.assert_close(torch.autograd.grad(actual, (x, w)),
                                       torch.autograd.grad(expected, (x, w)))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native",
                         "Native CUDA allocator required")
    def test_retains_standard_when_it_fits_and_chooses_fastest_passing_chunk_after_oom(self):
        x = torch.linspace(-1, 1, 48, device="cuda").reshape(12, 4)
        y = torch.arange(12, device="cuda") % 3
        calls = []

        def factory(oversize):
            def build(chunk):
                calls.append(chunk)
                model = torch.nn.Linear(4, 3, bias=False, device="cuda")
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)

                def loss():
                    if chunk is None and oversize:
                        torch.empty(384 * 2**20, dtype=torch.uint8, device="cuda")
                    if chunk == 2:
                        time.sleep(.025)
                    result = chunked_linear_cross_entropy(x, model.weight, y, chunk_size=chunk)
                    return result + 1 if chunk == 3 else result

                return OneBatchRun(model, optimizer, loss)
            return build

        opts = dict(tokens=12, budget_bytes=256 * 2**20, audit_budget_bytes=768 * 2**20,
                    repeats=2, warmup_steps=0, measured_steps=2)
        fraction = torch.cuda.get_per_process_memory_fraction()
        safe = tune_chunked_cross_entropy(factory(False), (2, 3, 4), **opts)
        self.assertIsNotNone(safe.recommended)
        self.assertIsNone(safe.recommended.chunk_size)
        self.assertEqual(calls, [None, None])
        report = tune_chunked_cross_entropy(factory(True), (2, 3, 4), **opts)
        self.assertEqual(report.recommended.chunk_size, 4, report.summary())
        self.assertFalse(report.results[2].audit.passed)
        self.assertTrue(report.results[1].audit.passed)
        self.assertTrue(report.results[3].audit.passed)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), fraction)

        opts["audit_budget_bytes"] = 256 * 2**20
        unavailable = tune_chunked_cross_entropy(factory(True), (2, 3, 4), **opts)
        self.assertIsNone(unavailable.recommended)
        self.assertIn("full-logit audit", unavailable.issue)
