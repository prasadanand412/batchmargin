import unittest

import torch

from batchmargin import CausalTokenBatch, LengthMicrobatchConfig, length_microbatch_step


class LengthMicrobatchTests(unittest.TestCase):
    def test_grouping_keeps_prompt_and_supervised_weighting_with_a_short_tail(self):
        lengths = torch.tensor([5, 2, 4, 3, 1])
        tokens = torch.tensor([[1, 2, 3, 4, 1], [2, 3, 0, 0, 0], [4, 2, 1, 3, 0],
                               [3, 2, 4, 0, 0], [2, 0, 0, 0, 0]])
        labels = torch.tensor([[-100, 3, 4, 1, 2], [-100, 1, -100, -100, -100], [-100, -100, 2, 4, -100],
                               [-100, 0, 2, -100, -100], [4, -100, -100, -100, -100]])
        batch = CausalTokenBatch(tokens, labels, lengths)
        ref, grouped = torch.nn.Embedding(5, 5), torch.nn.Embedding(5, 5)
        grouped.load_state_dict(ref.state_dict())
        widths = []

        def loss(model, inputs, targets):
            widths.append(tuple(inputs.shape))
            hidden = model(inputs).cumsum(dim=1)
            return torch.nn.functional.cross_entropy(hidden.flatten(0, 1), targets.flatten())

        expected = length_microbatch_step(
            ref, torch.optim.SGD(ref.parameters(), lr=.05), batch, loss,
            config=LengthMicrobatchConfig(), microbatch_size=2, device="cpu",
        )
        widths.clear()
        actual = length_microbatch_step(
            grouped, torch.optim.SGD(grouped.parameters(), lr=.05), batch, loss,
            config=LengthMicrobatchConfig(True, 4), microbatch_size=2, device="cpu",
        )
        self.assertEqual(widths, [(2, 4), (2, 4), (1, 8)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(grouped.weight.grad, ref.weight.grad)
        torch.testing.assert_close(grouped.weight, ref.weight)

    def test_rejects_supervised_targets_past_length(self):
        batch = CausalTokenBatch(torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long),
                                 torch.tensor([3]))
        with self.assertRaisesRegex(ValueError, "past each sequence length"):
            length_microbatch_step(None, None, batch, None, config=LengthMicrobatchConfig(),
                                   microbatch_size=1, device="cpu")
