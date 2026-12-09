from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from batchmargin import find_batch_size


class WarmupTests(unittest.TestCase):
    def test_cold_reading_is_reported_but_excluded_from_fit(self):
        batches = []
        target = SimpleNamespace(type="cuda")
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device=lambda device: nullcontext(),
            empty_cache=Mock(),
            synchronize=lambda device: None,
            mem_get_info=lambda device: (10_000, 10_000),
            memory_reserved=lambda device: 0,
            memory_allocated=lambda device: 50,
            reset_peak_memory_stats=lambda device: None,
            max_memory_reserved=lambda device: 9000 if len(batches) == 1 else batches[-1] * 100,
            max_memory_allocated=lambda device: 50 + batches[-1] * 40,
            OutOfMemoryError=MemoryError,
        )
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda, device=lambda name: target)}):
            report = find_batch_size(batches.append, cap=128, headroom=0.1)

        self.assertEqual(report.verified_batch, 90)
        self.assertEqual(report.readings[-1].result.allocated_bytes, 3600)
        self.assertEqual(report.readings[-1].result.reserved_bytes, 9000)
        self.assertEqual(cuda.empty_cache.call_count, len(batches) + 1)
        self.assertEqual(batches, [8, 8, 16, 24, 32, 90, 90])
        self.assertEqual(report.readings[0].phase, "warmup")
        self.assertEqual(report.readings[0].result.reserved_bytes, 9000)
        self.assertEqual(report.readings[1].phase, "calibration")
        self.assertEqual(report.readings[-1].phase, "verification")

    def test_failed_final_candidate_reverifies_a_smaller_known_fit(self):
        batches = []
        target = SimpleNamespace(type="cuda")
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device=lambda device: nullcontext(),
            empty_cache=lambda: None,
            synchronize=lambda device: None,
            mem_get_info=lambda device: (10_000, 10_000),
            memory_reserved=lambda device: 0,
            reset_peak_memory_stats=lambda device: None,
            max_memory_reserved=lambda device: batches[-1] * 100,
            memory_allocated=lambda device: 0,
            max_memory_allocated=lambda device: batches[-1] * 40,
            OutOfMemoryError=MemoryError,
        )

        def workload(batch):
            batches.append(batch)
            if batch == 90 and batches.count(90) > 1:
                raise MemoryError("Simulated verification OOM")

        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda, device=lambda name: target)}):
            report = find_batch_size(workload, cap=128, headroom=0.1)

        self.assertEqual(report.candidate, 90)
        self.assertEqual(report.verified_batch, 32)
        self.assertIsNone(report.readings[-2].result.allocated_bytes)
        self.assertEqual(
            [(item.batch, item.result.status) for item in report.readings if item.phase == "verification"],
            [(90, "oom"), (32, "ok")],
        )
