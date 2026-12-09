import unittest
from unittest.mock import patch

from batchmargin import LoaderConfig, benchmark_dataloader
from batchmargin.throughput import BatchThroughput, ThroughputReport, ThroughputTrial


def fake_throughput(factory, sizes, *, warmup_steps, measured_steps, **kwargs):
    step = factory(sizes[0])
    for _ in range(warmup_steps + measured_steps):
        step()
    trial = ThroughputTrial(sizes[0], 1, "ok", 1.0, 12.0, 10)
    return ThroughputReport("cuda:0", (BatchThroughput(sizes[0], (trial,)),))


class DataLoaderTests(unittest.TestCase):
    def test_counts_wait_only_during_measured_steps_and_rotates(self):
        order, seen = [], []
        a, b = LoaderConfig(0), LoaderConfig(2, True)

        def loader(config):
            order.append(config)
            return iter(range(3))

        with patch("batchmargin.dataloader.benchmark_throughput", side_effect=fake_throughput):
            with patch("batchmargin.dataloader.perf_counter", side_effect=[0, 1, 3, 4, 7] * 4):
                report = benchmark_dataloader(
                    loader, lambda: seen.append, [a, b],
                    batch_size=4, warmup_steps=1, measured_steps=2, repeats=2,
                )
        self.assertEqual(order, [a, b, b, a])
        self.assertEqual(seen, [0, 1, 2] * 4)
        self.assertEqual(report.configurations[0].median_batch_wait_seconds, 2.5)
        self.assertEqual([item.throughput.repeat for item in report.configurations[0].trials], [1, 2])

    def test_over_budget_loader_is_ineligible_even_with_a_measured_rate(self):
        config = LoaderConfig(0)

        def over_budget(factory, sizes, **kwargs):
            self.assertEqual(kwargs["budget_bytes"], 850)
            self.assertEqual(kwargs["headroom_bytes"], 150)
            factory(sizes[0])()
            trial = ThroughputTrial(sizes[0], 1, "over_budget", 1.0, 12.0, 900, 850)
            return ThroughputReport("cuda:0", (BatchThroughput(sizes[0], (trial,)),))

        with patch("batchmargin.dataloader.benchmark_throughput", side_effect=over_budget):
            report = benchmark_dataloader(
                lambda _: [0], lambda: lambda batch: None, [config], batch_size=4,
                warmup_steps=0, measured_steps=1, repeats=1, budget_bytes=850, headroom_bytes=150,
            )

        self.assertIsNone(report.best_config)
        self.assertEqual(report.configurations[0].median_samples_per_second, 12)
        self.assertIsNotNone(report.configurations[0].median_batch_wait_seconds)

    def test_short_loader_errors(self):
        with patch("batchmargin.dataloader.benchmark_throughput", side_effect=fake_throughput):
            with self.assertRaisesRegex(ValueError, "enough full batches"):
                benchmark_dataloader(
                    lambda config: [0], lambda: lambda batch: None, [LoaderConfig(0)],
                    batch_size=4, warmup_steps=1, measured_steps=2,
                )
