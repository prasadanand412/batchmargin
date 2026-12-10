from collections import namedtuple
import unittest

import torch

from batchmargin import prefetch_to_device


class PrefetchTests(unittest.TestCase):
    def test_cpu_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            next(prefetch_to_device([], "cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_nested_batches_keep_order_on_a_nondefault_consumer_stream(self):
        Pair = namedtuple("Pair", "input label")
        batches = [
            {"pair": Pair([torch.full((32,), index, pin_memory=True)], "example"), "index": index}
            for index in range(6)
        ]
        consumer = torch.cuda.Stream()
        with torch.cuda.stream(consumer):
            results = []
            for item in prefetch_to_device(batches):
                self.assertIsInstance(item["pair"], Pair)
                self.assertEqual(item["pair"].label, "example")
                self.assertTrue(item["pair"].input[0].is_cuda)
                results.append(item["pair"].input[0] * 2 + item["index"])
            self.assertEqual(list(prefetch_to_device([])), [])
        consumer.synchronize()
        for index, result in enumerate(results):
            torch.testing.assert_close(result.cpu(), torch.full((32,), 3 * index))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rejects_pageable_input(self):
        with self.assertRaisesRegex(ValueError, "pinned CPU memory"):
            next(prefetch_to_device([torch.ones(2)]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_training_updates_match_nonblocking_transfers(self):
        batches = [
            (torch.full((4, 2), index / 8, pin_memory=True), torch.ones(4, 1, pin_memory=True))
            for index in range(8)
        ]
        baseline = torch.nn.Linear(2, 1, device="cuda")
        candidate = torch.nn.Linear(2, 1, device="cuda")
        candidate.load_state_dict(baseline.state_dict())

        def train(model, source):
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            for inputs, targets in source:
                optimizer.zero_grad(set_to_none=True)
                (model(inputs) - targets).square().mean().backward()
                optimizer.step()

        direct = (tuple(value.to("cuda", non_blocking=True) for value in batch) for batch in batches)
        train(baseline, direct)
        train(candidate, prefetch_to_device(batches, "cuda"))
        for expected, actual in zip(baseline.parameters(), candidate.parameters(), strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
