from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from batchmargin import ReplayConfig, replay_oom


class ReplayTests(unittest.TestCase):
    def setUp(self):
        target = SimpleNamespace(type="cuda")
        cuda = SimpleNamespace(
            is_available=lambda: True,
            device=lambda device: nullcontext(),
            empty_cache=lambda: None,
            synchronize=lambda device: None,
            mem_get_info=lambda device: (1000, 2000),
            memory_reserved=lambda device: 50,
            max_memory_reserved=lambda device: 150,
            reset_peak_memory_stats=lambda device: None,
            OutOfMemoryError=MemoryError,
        )
        patcher = patch.dict(sys.modules, {"torch": SimpleNamespace(device=lambda name: target, cuda=cuda)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_replays_halved_shapes_and_records_only_completed_alternatives(self):
        original = ReplayConfig((8, 1, 256))
        def workload(config):
            if config.shape[0] > 2:
                raise MemoryError

        report = replay_oom(workload, original, max_replays=3)
        self.assertEqual(report.original.status, "oom")
        self.assertEqual([item.config.shape[0] for item in report.replays], [4, 2, 1])
        self.assertEqual(tuple(item.shape[0] for item in report.fitted_alternatives), (2, 1))
        self.assertEqual(report.replays[1].peak_reserved_bytes, 100)

    def test_workload_that_fits_is_not_replayed(self):
        original = ReplayConfig((8, 1, 256))
        seen = []
        report = replay_oom(seen.append, original)
        self.assertEqual(seen, [original])
        self.assertEqual(report.replays, ())

    def test_explicit_precision_is_forwarded(self):
        original = ReplayConfig((8, 1, 256))
        reduced = ReplayConfig(original.shape, "bf16")
        def workload(config):
            if config == original:
                raise MemoryError

        report = replay_oom(workload, original, alternatives=[reduced])
        self.assertEqual(report.fitted_alternatives, (reduced,))

    def test_unrelated_errors_propagate(self):
        def workload(config):
            raise ValueError("bad input")

        with self.assertRaisesRegex(ValueError, "bad input"):
            replay_oom(workload, ReplayConfig((8, 1, 256)))
