import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from batchmargin import LoaderConfig, tune


class TuneTests(unittest.TestCase):
    def test_reuses_existing_preflight_with_disposable_state(self):
        caller = nn.Linear(1, 1)
        original = caller.weight.detach().clone()
        created = []

        def make_state():
            model = nn.Linear(1, 1)
            model.load_state_dict(caller.state_dict())
            created.append(model)
            return model, torch.optim.SGD(model.parameters(), lr=0.1)

        dataset = TensorDataset(torch.ones(24, 1), torch.zeros(24, 1))
        config = LoaderConfig(0)

        def preflight(workload, sizes, configs, **kwargs):
            self.assertEqual((sizes, tuple(configs), kwargs["cap"], kwargs["device"]), ((4, 8), (config,), 8, "cpu"))
            run = workload.make_one_batch_run()
            self.assertEqual(run.loss().ndim, 0)
            workload.make_step(8)()
            self.assertEqual(len(created), 2)
            self.assertIsNot(run.model, created[1])
            self.assertEqual([len(x) for x, _ in workload.make_loader(8, config)], [8, 8, 8])
            self.assertTrue(torch.equal(caller.weight, original))
            return "report"

        with patch("batchmargin.tuning.run_preflight", side_effect=preflight):
            self.assertEqual(tune(
                make_state, dataset, nn.functional.mse_loss, batch_sizes=[4, 8], loader_configs=[config],
                device="cpu", check_batch_size=4, warmup_steps=1, measured_steps=2,
            ), "report")

    def test_rejects_caps_larger_than_dataset(self):
        dataset = TensorDataset(torch.ones(4, 1), torch.zeros(4, 1))
        with self.assertRaisesRegex(ValueError, "enough examples"):
            tune(lambda: None, dataset, nn.functional.mse_loss, batch_sizes=[8], check_batch_size=2)
