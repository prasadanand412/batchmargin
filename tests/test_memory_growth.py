from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from batchmargin import check_memory_growth


class MemoryGrowthTests(unittest.TestCase):
    def measure(self, allocated, reserved, oom_at=None):
        index = -1

        def step():
            nonlocal index
            index += 1
            if index == oom_at:
                raise MemoryError("Simulated OOM")

        cuda = SimpleNamespace(
            is_available=lambda: True,
            device=lambda target: nullcontext(),
            synchronize=lambda target: None,
            memory_allocated=lambda target: allocated[index],
            memory_reserved=lambda target: reserved[index],
            empty_cache=lambda: None,
            OutOfMemoryError=MemoryError,
        )
        torch = SimpleNamespace(cuda=cuda, device=lambda name: SimpleNamespace(type="cuda"))
        with patch.dict(sys.modules, {"torch": torch}):
            return check_memory_growth(lambda: step, warmup_steps=1, measured_steps=9, min_growth_bytes=8)

    def test_live_growth_is_flagged(self):
        report = self.measure([100 + 4 * step for step in range(10)], [200] * 10)
        self.assertEqual(report.status, "sustained_growth")
        self.assertEqual(report.allocated_growth_bytes, 36)
        self.assertEqual(report.samples[0].step, 0)
        self.assertEqual(report.samples[-1].step, 9)

    def test_reserved_growth_alone_is_ignored(self):
        report = self.measure([100] * 10, [200 + 10 * step for step in range(10)])
        self.assertEqual(report.status, "no_sustained_growth")
        self.assertEqual(report.reserved_growth_bytes, 90)

    def test_a_single_allocation_jump_is_ignored(self):
        report = self.measure([100] * 5 + [140] * 5, [200] * 10)
        self.assertEqual(report.status, "no_sustained_growth")

    def test_oom_preserves_completed_readings(self):
        report = self.measure([100] * 10, [200] * 10, oom_at=5)
        self.assertEqual(report.status, "oom")
        self.assertEqual(len(report.samples), 5)
