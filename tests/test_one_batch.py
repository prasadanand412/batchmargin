import unittest
from weakref import ref

from batchmargin import OneBatchRun, check_one_batch

try:
    import torch
    from torch import nn
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class OneBatchTests(unittest.TestCase):
    def make_run(self, omit_first=False, non_finite=False):
        model = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.5)
        optimizer = torch.optim.SGD(model[1].parameters() if omit_first else model.parameters(), lr=0.1)
        batch = torch.ones(4, 1)
        target = torch.ones(4, 1)

        def loss():
            value = nn.functional.mse_loss(model(batch), target)
            return value * float("nan") if non_finite else value

        return OneBatchRun(model, optimizer, loss)

    def test_working_run_learns_and_updates_both_layers(self):
        report = check_one_batch(self.make_run, steps=12)
        self.assertEqual(report.steps_completed, 12)
        self.assertLess(report.losses[-1], report.losses[0])
        self.assertEqual(report.missing_from_optimizer, ())
        self.assertTrue(all(item.changed for item in report.parameters))
        self.assertAlmostEqual(report.observed_loss_change, report.losses[-1] - report.losses[0])
        self.assertEqual(report.trainable_without_gradients, ())

    def test_flat_loss_and_unused_trainable_branch_are_reported(self):
        model = nn.ModuleDict({
            "active": nn.Linear(1, 1),
            "unused": nn.Linear(1, 1),
            "frozen": nn.Linear(1, 1).requires_grad_(False),
        })
        batch = torch.ones(4, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        report = check_one_batch(
            lambda: OneBatchRun(model, optimizer, lambda: model["active"](batch).square().mean()),
            steps=3,
        )
        self.assertEqual(report.stop_reason, "completed")
        self.assertEqual(report.observed_loss_change, 0.0)
        self.assertEqual(report.trainable_without_gradients, ("unused.weight", "unused.bias"))
        self.assertEqual(report.missing_from_optimizer, ())

    def test_one_observation_has_no_loss_change(self):
        report = check_one_batch(self.make_run, steps=1)
        self.assertIsNone(report.observed_loss_change)

    def test_diagnostic_does_not_hold_previous_gradient_into_next_forward(self):
        run = self.make_run()
        parameter = run.model[0].weight
        gradient_refs = []
        run.optimizer.register_step_post_hook(lambda *_: gradient_refs.append(ref(parameter.grad)))

        def loss():
            self.assertIsNone(parameter.grad)
            if gradient_refs:
                self.assertIsNone(gradient_refs[-1]())
            return run.loss()

        report = check_one_batch(lambda: OneBatchRun(run.model, run.optimizer, loss), steps=3)
        self.assertEqual(report.steps_completed, 3)

    def test_omitted_parameter_is_found_even_when_model_learns(self):
        report = check_one_batch(lambda: self.make_run(omit_first=True), steps=12)
        self.assertLess(report.losses[-1], report.losses[0])
        self.assertEqual(report.missing_from_optimizer, ("0.weight",))
        self.assertTrue(report.parameters[0].received_gradient)
        self.assertFalse(report.parameters[0].changed)
        self.assertTrue(report.parameters[1].changed)

    def test_detached_loss_is_reported_without_updating_weights(self):
        run = self.make_run()
        report = check_one_batch(lambda: OneBatchRun(run.model, run.optimizer, lambda: run.loss().detach()))
        self.assertEqual(report.stop_reason, "detached_loss")
        self.assertEqual(report.steps_completed, 0)
        self.assertFalse(any(item.changed for item in report.parameters))

    def test_connected_loss_without_model_gradients_is_reported(self):
        run = self.make_run()
        independent_loss = torch.tensor(1.0, requires_grad=True)
        report = check_one_batch(lambda: OneBatchRun(run.model, run.optimizer, lambda: independent_loss))
        self.assertEqual(report.stop_reason, "no_parameter_gradients")
        self.assertEqual(report.steps_completed, 0)
        self.assertIsNone(report.observed_loss_change)
        self.assertEqual(report.trainable_without_gradients, ())

    def test_non_finite_gradient_is_reported_before_update(self):
        run = self.make_run()
        with torch.no_grad():
            run.model[0].weight.zero_()
        loss = lambda: run.model[0].weight.sqrt().sum()
        report = check_one_batch(lambda: OneBatchRun(run.model, run.optimizer, loss))
        self.assertEqual(report.stop_reason, "non_finite_gradients")
        self.assertEqual(report.non_finite_parameters, ("0.weight",))
        self.assertEqual(report.steps_completed, 0)
        self.assertFalse(any(item.changed for item in report.parameters))

    def test_non_finite_loss_stops_before_update(self):
        report = check_one_batch(lambda: self.make_run(non_finite=True), steps=12)
        self.assertEqual(report.stop_reason, "non_finite_loss")
        self.assertEqual(report.steps_completed, 0)
        self.assertFalse(any(item.changed for item in report.parameters))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is required")
    def test_reports_dense_and_sparse_non_finite_cuda_gradients_in_parameter_order(self):
        model = nn.ModuleDict({
            "invalid": nn.Embedding(4, 2, sparse=True, device="cuda"),
            "valid": nn.Linear(2, 1, bias=False, device="cuda"),
            "also_invalid": nn.Linear(2, 1, bias=False, device="cuda"),
        })
        with torch.no_grad():
            model["invalid"].weight.zero_()
            model["also_invalid"].weight.zero_()
        indices = torch.tensor([0, 0, 1], device="cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        def loss():
            return (model["invalid"](indices).sqrt().sum()
                    + model["valid"].weight.square().sum()
                    + model["also_invalid"].weight.sqrt().sum())

        report = check_one_batch(lambda: OneBatchRun(model, optimizer, loss))
        self.assertEqual(report.stop_reason, "non_finite_gradients")
        self.assertEqual(report.non_finite_parameters, ("invalid.weight", "also_invalid.weight"))
        self.assertEqual(report.steps_completed, 0)
        self.assertFalse(any(item.changed for item in report.parameters))
