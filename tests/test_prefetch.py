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
        initial = {name: value.clone() for name, value in baseline.state_dict().items()}

        def train(model, source):
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            for inputs, targets in source:
                optimizer.zero_grad(set_to_none=True)
                (model(inputs) - targets).square().mean().backward()
                optimizer.step()

        direct = (tuple(value.to("cuda", non_blocking=True) for value in batch) for batch in batches)
        train(baseline, direct)
        for reuse in (False, True):
            with self.subTest(reuse_buffers=reuse):
                candidate = torch.nn.Linear(2, 1, device="cuda")
                candidate.load_state_dict(initial)
                train(candidate, prefetch_to_device(batches, "cuda", reuse_buffers=reuse))
                for expected, actual in zip(baseline.parameters(), candidate.parameters(), strict=True):
                    torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_reuses_two_slots_and_handles_a_short_batch_and_early_close(self):
        batches = [
            {"pixels": torch.full((size,), index, pin_memory=True)}
            for index, size in enumerate((8, 8, 8, 8, 3, 3))
        ]
        consumer = torch.cuda.Stream()
        pointers, copies = [], []
        with torch.cuda.stream(consumer):
            iterator = prefetch_to_device(batches, reuse_buffers=True)
            for _ in range(5):
                tensor = next(iterator)["pixels"]
                pointers.append(tensor.data_ptr())
                copies.append(tensor.clone())
            iterator.close()
        consumer.synchronize()
        self.assertNotEqual(pointers[0], pointers[1])
        self.assertEqual(pointers[:2], pointers[2:4])
        self.assertNotEqual(pointers[4], pointers[2])
        for index, (actual, batch) in enumerate(zip(copies, batches)):
            torch.testing.assert_close(actual.cpu(), torch.full_like(batch["pixels"], index))
