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

    def test_custom_collate_and_train_step_share_the_same_batch_layout(self):
        dataset = [torch.ones(1) for _ in range(12)]
        observed = []

        def collate(examples):
            return {"inputs": torch.stack(examples)}

        def make_state():
            model = nn.Linear(1, 1)
            return model, torch.optim.SGD(model.parameters(), lr=.1)

        def loss(model, batch):
            return model(batch["inputs"]).square().mean()

        def update(model, optimizer, batch):
            observed.append(batch["inputs"].shape)

        def preflight(workload, *args, **kwargs):
            self.assertEqual(workload.make_one_batch_run().loss().ndim, 0)
            workload.make_step(4)()
            batch = next(iter(workload.make_loader(4, LoaderConfig(0))))
            workload.make_loader_step(4)(batch)
            self.assertEqual(observed, [(4, 1), (4, 1)])

        with patch("batchmargin.tuning.run_preflight", side_effect=preflight):
            tune(
                make_state, dataset, collate_fn=collate, batch_loss=loss, train_step=update,
                device="cpu", batch_sizes=[4], check_batch_size=4, warmup_steps=1, measured_steps=2,
            )

    def test_rejects_caps_larger_than_dataset(self):
        dataset = TensorDataset(torch.ones(4, 1), torch.zeros(4, 1))
        with self.assertRaisesRegex(ValueError, "enough examples"):
            tune(lambda: None, dataset, nn.functional.mse_loss, batch_sizes=[8], check_batch_size=2)

    def test_rejects_short_loader_before_starting_preflight(self):
        dataset = TensorDataset(torch.ones(23, 1), torch.zeros(23, 1))
        with patch("batchmargin.tuning.run_preflight") as preflight:
            with self.assertRaisesRegex(ValueError, "needs 24 for full DataLoader trials"):
                tune(lambda: None, dataset, nn.functional.mse_loss, batch_sizes=[8], check_batch_size=2,
                     warmup_steps=1, measured_steps=2)
        preflight.assert_not_called()
