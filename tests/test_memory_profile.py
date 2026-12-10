from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch
from torch import nn

from batchmargin import OneBatchRun, profile_training_memory
from batchmargin.memory_profile import _known_storage


class TrainingMemoryTests(unittest.TestCase):
    def test_storage_counts_shared_parameter_storage_only_once(self):
        model = nn.Linear(2, 2, bias=False)
        model.register_buffer("alias", model.weight.detach().view(-1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        run = OneBatchRun(model, optimizer, lambda: None)
        stats = _known_storage(run, torch, torch.device("cpu"))
        self.assertEqual(stats.parameters_bytes, 16)
        self.assertEqual(stats.buffers_bytes, 0)
        self.assertEqual(stats.gradients_bytes, 16)
        self.assertEqual(stats.optimizer_bytes, 16)

    def test_setup_oom_preserves_partial_phase_and_message(self):
        def make_run():
            raise torch.cuda.OutOfMemoryError("Tried to allocate 1.00 GiB.")

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.memory_allocated", return_value=100),
            patch("torch.cuda.max_memory_allocated", return_value=110),
            patch("torch.cuda.max_memory_reserved", return_value=200),
        ):
            profile = profile_training_memory(make_run)
        self.assertEqual(len(profile.phases), 1)
        self.assertEqual(profile.peak_phase.name, "setup")
        self.assertTrue(profile.peak_phase.oom)
        self.assertIsNone(profile.peak_phase.storage_after)
        self.assertEqual(profile.oom_message, "Tried to allocate 1.00 GiB.")
