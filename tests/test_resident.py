import time
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from batchmargin import ResidentBatchReport, ResidentBatchTrial, resident_batches, tune_resident_batches


class ResidentBatchesTests(unittest.TestCase):
    def test_requires_complete_consistent_speed_wins_and_matching_updates(self):
        row = ResidentBatchTrial("pinned", "ok", 100., 1, 2, 0., 1.)
        results = (row,) * 3
        for ratios, audit, expected in [
            ((1.2, 1.05, .9), True, True),
            ((1.3, 1.04, 1.01), True, False),
            ((1.3, 1.3), True, False),
            ((1.3, 1.3, 1.3), False, False),
        ]:
            with self.subTest(ratios=ratios, audit=audit):
                report = ResidentBatchReport(10, .05, results, results, ratios, (), audit)
                self.assertEqual(report.recommends_resident, expected)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native", "CUDA native required")
    def test_shuffled_batches_keep_dtype_and_short_tail_and_restore_cap(self):
        x = torch.arange(30, dtype=torch.uint8).view(5, 6)
        y = torch.arange(5)
        order = torch.tensor([3, 2, 4, 0, 1])
        baseline_fraction = torch.cuda.get_per_process_memory_fraction()
        torch.cuda.empty_cache()
        with resident_batches(x, y, budget_bytes=256 * 2**20) as resident:
            self.assertLessEqual(torch.cuda.get_per_process_memory_fraction(), baseline_fraction)
            batches = list(resident.epoch(order, batch_size=2))
            self.assertEqual([len(host) for host, _ in batches], [2, 2, 1])
            torch.testing.assert_close(torch.cat([a.cpu() for a, _ in batches]), x[order], rtol=0, atol=0)
            torch.testing.assert_close(torch.cat([b.cpu() for _, b in batches]), y[order], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                resident.epoch(torch.tensor([-1]), batch_size=2)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), baseline_fraction)
        with self.assertRaisesRegex(RuntimeError, "inside"):
            resident.epoch(order, batch_size=2)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native", "CUDA native required")
    def test_failed_upload_restores_cap(self):
        native = torch.cuda.get_per_process_memory_fraction()
        torch.cuda.empty_cache()
        with self.assertRaisesRegex(RuntimeError, "budget"):
            with resident_batches(torch.zeros(2 * 2**20, dtype=torch.uint8), budget_bytes=2**20):
                self.fail("The payload should not fit")
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), native)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native", "CUDA native required")
    def test_tuner_checks_data_and_updates_then_recommends_a_clear_win(self):
        x = torch.arange(48).reshape(12, 4).float().div(48)
        y = torch.arange(12).remainder(3)
        def make_state():
            model = torch.nn.Linear(4, 3, device="cuda")
            return model, torch.optim.SGD(model.parameters(), lr=.001)
        def loader(inputs):
            def make_loader(batches):
                yield from DataLoader(TensorDataset(inputs, y), batch_sampler=batches, pin_memory=True)
            return make_loader
        def train(model, optimizer, batch):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(batch[0]), batch[1]).backward()
            optimizer.step()

        # Delay repeated CPU input delivery so the paired gate is portable across GPUs.
        def slow_loader(inputs):
            def make_loader(batches):
                for batch in loader(inputs)(batches):
                    time.sleep(.012)
                    yield batch
            return make_loader

        options = dict(batch_size=4, budget_bytes=512*2**20, epochs=1, repeats=3)
        good = tune_resident_batches((x, y), slow_loader(x), make_state, train, **options)
        self.assertTrue(good.updates_match, good.summary())
        self.assertTrue(good.recommends_resident, good.summary())
        mismatch = tune_resident_batches((x, y), slow_loader(x + 1), make_state, train, **options)
        self.assertFalse(mismatch.updates_match)
        self.assertFalse(mismatch.recommends_resident)
        self.assertIn("batch values", mismatch.audit_issue)
