from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from batchmargin import benchmark_throughput


class ThroughputTests(unittest.TestCase):
    def test_rotates_sizes_and_excludes_an_intermittent_oom(self):
        order = []
        calls = {}
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device=lambda target: nullcontext(),
            empty_cache=lambda: None,
            synchronize=lambda target: None,
            memory_reserved=lambda target: 100,
            reset_peak_memory_stats=lambda target: None,
            max_memory_reserved=lambda target: 500,
            OutOfMemoryError=MemoryError,
        )
        fake_torch = SimpleNamespace(cuda=cuda, device=lambda device: SimpleNamespace(type="cuda"))

        def make_step(size):
            order.append(size)
            trial = len(order)
            if trial == 3:
                raise MemoryError("Simulated OOM")
            calls[trial] = 0

            def step():
                calls[trial] += 1

            return step

        with patch.dict(sys.modules, {"torch": fake_torch}):
            with patch("batchmargin.throughput.perf_counter", side_effect=[0, 2, 3, 4, 5, 7]):
                report = benchmark_throughput(make_step, [8, 16], warmup_steps=2, measured_steps=4, repeats=2)

        self.assertEqual(order, [8, 16, 16, 8])
        self.assertEqual(calls, {1: 6, 2: 6, 4: 6})
        self.assertEqual(report.best_batch, 8)
        self.assertEqual(report.batches[0].median_samples_per_second, 16)
        self.assertEqual(report.batches[0].trials[0].peak_reserved_bytes, 400)
        self.assertEqual(report.batches[1].trials[-1].status, "oom")

    def test_invalid_sizes_are_rejected(self):
        for sizes in ([], [8, 8], [0], [3.5]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                benchmark_throughput(lambda _: None, sizes)
