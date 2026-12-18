import unittest

import torch
from torch import nn

from batchmargin import cache_frozen_features


class FrozenFeatureCacheTests(unittest.TestCase):
    def exercise_cache(self, device, *, pin_memory=False):
        backbone = nn.Linear(3, 2).to(device).requires_grad_(False).eval()
        x = torch.arange(15, dtype=torch.float32, device=device).reshape(5, 3)
        y = torch.tensor([0, 1, 1, 0, 1])
        payload = 5 * (2 * x.element_size() + y.element_size())
        calls = []

        def encode(model, batch):
            calls.append(len(batch))
            self.assertFalse(torch.is_grad_enabled())
            return model(batch)

        options = dict(num_samples=5, max_bytes=payload, pin_memory=pin_memory)
        if device != "cpu":
            options["device"] = device

        with torch.inference_mode():
            cache = cache_frozen_features(backbone, zip(x.split(3), y.split(3)), encode, **options)
        self.assertEqual(len(cache), 5)
        self.assertEqual(cache.device.type, device.split(":")[0])
        self.assertEqual(cache.storage_bytes, payload)

        order = torch.tensor([4, 1, 0, 4, 2])
        expected = torch.cat([backbone(batch) for batch in x.split(3)])
        head = nn.Linear(2, 2).to(device)
        online_head = nn.Linear(2, 2).to(device)
        online_head.load_state_dict(head.state_dict())
        optimizer = torch.optim.SGD(head.parameters(), lr=.01)
        online_optimizer = torch.optim.SGD(online_head.parameters(), lr=.01)
        for begin, (features, targets) in enumerate(cache.epoch(order, 2)):
            index = order[begin*2:begin*2+2]
            torch.testing.assert_close(features, expected[index], rtol=0, atol=0)
            torch.testing.assert_close(targets.cpu(), y[index])
            for model, opt, batch in ((head, optimizer, features), (online_head, online_optimizer, expected[index])):
                opt.zero_grad()
                model(batch).square().mean().backward()
                opt.step()
            features.zero_()
        torch.testing.assert_close(head.state_dict(), online_head.state_dict(), rtol=0, atol=0)
        features, _ = next(cache.epoch(torch.tensor([4]), 1))
        torch.testing.assert_close(features, expected[4:5])
        self.assertEqual(calls, [3, 2])
        with self.assertRaises(MemoryError):
            cache_frozen_features(backbone, [(x, y)], encode, **(options | {"max_bytes": payload - 1}))

    def test_cpu_cache_and_head_updates(self):
        self.exercise_cache("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_storage_and_pinned_cpu_storage(self):
        self.exercise_cache("cuda:0")
        backbone = nn.Identity().eval()
        cache = cache_frozen_features(backbone, [(torch.ones(2, 3, device="cuda"), torch.arange(2))],
                                      lambda model, data: model(data), num_samples=2,
                                      max_bytes=40, pin_memory=True)
        self.assertTrue(cache._features.is_pinned())
        torch.testing.assert_close(next(cache.epoch(torch.tensor([0, 1]), 2))[0], torch.ones(2, 3))

    def test_rejects_unfrozen_or_incomplete_input(self):
        model = nn.Linear(3, 3).eval()
        rows = (torch.ones(2, 3), torch.zeros(2))

        def encode(backbone, x):
            return backbone(x)

        with self.assertRaisesRegex(ValueError, "frozen"):
            cache_frozen_features(model, [rows], encode, num_samples=2, max_bytes=100)
        model.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "received 2"):
            cache_frozen_features(model, [rows], encode, num_samples=3, max_bytes=100)
        with self.assertRaisesRegex(ValueError, "stay fixed"):
            cache_frozen_features(model, [rows, (rows[0], rows[1].long())], encode,
                                  num_samples=4, max_bytes=100)
