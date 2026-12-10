from contextlib import nullcontext
from itertools import count
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from batchmargin import LoaderConfig, LoaderReport, LoaderResult, LoaderTrial, benchmark_dataloader
from batchmargin.throughput import ThroughputTrial


class LoaderDiagnosisTests(unittest.TestCase):
    def result(self, workers, rates, waits):
        trials = tuple(
            LoaderTrial(ThroughputTrial(16, repeat, "ok", 1.0, rate, 100), wait)
            for repeat, (rate, wait) in enumerate(zip(rates, waits), start=1)
        )
        return LoaderResult(LoaderConfig(workers), trials)

    def test_separated_rates_and_waits_show_loader_improvement(self):
        slow = self.result(0, [90, 100, 110], [.08, .09, .10])
        faster = self.result(2, [180, 200, 220], [.02, .03, .04])
        diagnosis = LoaderReport((slow, faster)).diagnosis
        self.assertEqual(diagnosis.status, "loader_improvement")
        self.assertEqual(diagnosis.throughput_gain_fraction, 1.0)
        self.assertEqual(diagnosis.compared_config, faster.config)

    def test_small_wait_with_overlapping_throughput_is_inconclusive(self):
        baseline = self.result(0, [90, 100, 110], [.001, .001, .002])
        alternative = self.result(2, [95, 104, 115], [.001, .001, .001])
        diagnosis = LoaderReport((baseline, alternative)).diagnosis
        self.assertEqual(diagnosis.status, "inconclusive")
        self.assertIsNone(diagnosis.throughput_gain_fraction)


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.cuda = SimpleNamespace(
            is_available=lambda: True,
            device=Mock(return_value=nullcontext()),
            empty_cache=Mock(),
            synchronize=lambda device: None,
            mem_get_info=lambda device: (2000, 3000),
            memory_reserved=lambda device: 100,
            reset_peak_memory_stats=lambda device: None,
            max_memory_reserved=Mock(return_value=500),
            OutOfMemoryError=MemoryError,
        )
        torch = SimpleNamespace(cuda=self.cuda, device=lambda device: SimpleNamespace(type="cuda"))
        for fixture in (
            patch.dict(sys.modules, {"torch": torch}),
            patch("batchmargin.throughput.perf_counter", side_effect=count()),
        ):
            fixture.start()
            self.addCleanup(fixture.stop)

    def test_rotates_fresh_trials_and_reuses_cleanup_between_them(self):
        order, seen = [], []
        a, b = LoaderConfig(0), LoaderConfig(2, True)

        def loader(config):
            order.append(config)
            return iter(range(3))

        with patch("batchmargin.dataloader.perf_counter", side_effect=[1, 3, 4, 7] * 4) as timer:
            report = benchmark_dataloader(
                loader, lambda: seen.append, [a, b],
                batch_size=4, warmup_steps=1, measured_steps=2, repeats=2,
            )
        self.assertEqual(order, [a, b, b, a])
        self.assertEqual(seen, [0, 1, 2] * 4)
        self.assertEqual(timer.call_count, 16)
        self.assertEqual(self.cuda.empty_cache.call_count, 5)
        self.cuda.device.assert_called_once()
        self.assertEqual(report.configurations[0].median_batch_wait_seconds, 2.5)
        self.assertEqual([item.throughput.repeat for item in report.configurations[0].trials], [1, 2])

    def test_over_budget_loader_is_ineligible_even_with_a_measured_rate(self):
        self.cuda.max_memory_reserved.return_value = 1000
        report = benchmark_dataloader(
            lambda _: [0], lambda: lambda batch: None, [LoaderConfig(0)], batch_size=4,
            warmup_steps=0, measured_steps=1, repeats=1, budget_bytes=850, headroom_bytes=150,
        )

        self.assertIsNone(report.best_config)
        result = report.configurations[0]
        self.assertEqual(result.median_samples_per_second, 4)
        self.assertIsNotNone(result.median_batch_wait_seconds)
        self.assertEqual(result.trials[0].throughput.budget_bytes, 850)
        self.assertEqual(result.trials[0].throughput.status, "over_budget")

    def test_loader_setup_oom_keeps_next_trials_and_waits_aligned(self):
        a, b = LoaderConfig(0), LoaderConfig(2)

        def loader(config):
            if config == a:
                raise MemoryError("simulated OOM")
            return iter([0])

        report = benchmark_dataloader(
            loader, lambda: lambda batch: None, [a, b], batch_size=4,
            warmup_steps=0, measured_steps=1, repeats=2,
        )

        for trial in report.configurations[0].trials:
            self.assertEqual(trial.throughput.status, "oom")
            self.assertIsNone(trial.mean_batch_wait_seconds)
        self.assertEqual(report.best_config, b)
        self.assertEqual(self.cuda.empty_cache.call_count, 5)

    def test_short_loader_errors(self):
        with self.assertRaisesRegex(ValueError, "enough full batches"):
            benchmark_dataloader(
                lambda config: [0], lambda: lambda batch: None, [LoaderConfig(0)],
                batch_size=4, warmup_steps=1, measured_steps=2,
            )
        self.assertEqual(self.cuda.empty_cache.call_count, 2)
