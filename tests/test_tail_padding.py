import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from batchmargin import (
    Recommendation, ShapeRecommendation, VariableBatchPlan, verify_tail_padding,
)


SHAPE = (3, 4, 4)
PLAN = VariableBatchPlan("fp32", (
    ShapeRecommendation(SHAPE, Recommendation("cuda:0", 6, 6, 0, (), 0.)),
))


class VerifiedTailPaddingTests(unittest.TestCase):
    def test_picks_smallest_measured_size_within_both_memory_limits(self):
        def measure(workload, config, real_rows, *, device, repeats, budget_bytes):
            self.assertEqual(repeats, 2)
            self.assertEqual(config.shape[1:], SHAPE)
            self.assertEqual(real_rows, 6 if config.shape[0] == 6 else 2)
            self.assertEqual(budget_bytes, None if config.shape[0] == 6 else 200)
            return {2: (120, 180), 3: (90, 210), 4: (80, 170), 6: (100, 300)}[config.shape[0]]

        with patch("batchmargin.tail_padding._measure", side_effect=measure):
            padding = verify_tail_padding(PLAN, lambda *_: None, [(SHAPE, 2)], budget_bytes=200)
        self.assertEqual(padding.batch_size_for(SHAPE, 2), 4)
        self.assertEqual(padding.batch_size_for(SHAPE, 6), 6)
        with self.assertRaisesRegex(ValueError, "No verified tail"):
            padding.batch_size_for(SHAPE, 3)

        x, y = torch.ones((2, *SHAPE)), torch.tensor([1, 0])
        padded_x, padded_y = padding.pad_batch(x, y)
        self.assertEqual(padded_y.tolist(), [1, 0, -100, -100])
        torch.testing.assert_close(padded_x[:2], x)
        self.assertEqual(torch.count_nonzero(padded_x[2:]).item(), 0)

        logits = torch.tensor([[.2, .5], [.1, .7]], requires_grad=True)
        padded_logits = torch.cat((logits.detach(), torch.ones(2, 2))).requires_grad_()
        real_loss = F.cross_entropy(logits, y)
        masked_loss = padding.cross_entropy(padded_logits, padded_y)
        torch.testing.assert_close(real_loss, masked_loss)
        real_loss.backward()
        masked_loss.backward()
        torch.testing.assert_close(logits.grad, padded_logits.grad[:2])
        self.assertEqual(torch.count_nonzero(padded_logits.grad[2:]).item(), 0)

    def test_require_padding_starts_after_the_original_tail(self):
        with patch("batchmargin.tail_padding._measure", side_effect=[(100, 200), (90, 150)]) as measure:
            padding = verify_tail_padding(PLAN, lambda *_: None, [(SHAPE, 2)], require_padding=True)
        self.assertEqual([call.args[1].shape[0] for call in measure.call_args_list], [6, 3])
        self.assertEqual(padding.batch_size_for(SHAPE, 2), 3)

    def test_fails_when_no_tail_fits(self):
        with patch("batchmargin.tail_padding._measure", side_effect=[(100, 200), *([None] * 5)]):
            with self.assertRaisesRegex(RuntimeError, "No tail size"):
                verify_tail_padding(PLAN, lambda *_: None, [(SHAPE, 2)])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_verifies_training_with_ignored_rows(self):
        seen = []

        def workload(config, real_rows):
            seen.append((config.shape[0], real_rows))
            model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 3)).cuda()
            optimizer = torch.optim.AdamW(model.parameters())
            data = torch.ones(config.shape, device="cuda")
            targets = torch.full((config.shape[0],), -100, device="cuda", dtype=torch.long)
            targets[:real_rows] = 0
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(data), targets, ignore_index=-100).backward()
                optimizer.step()

        result = verify_tail_padding(PLAN, workload, [(SHAPE, 2)])
        self.assertEqual(result.batch_size_for(SHAPE, 2), 2)
        self.assertEqual(seen, [(6, 6), (6, 6), (2, 2), (2, 2)])
        self.assertGreater(result.decisions[0].peak_added_reserved_bytes, 0)
