import unittest

import torch
from torch import nn

from batchmargin import audit_gradients


class GradientAuditTests(unittest.TestCase):
    def test_detects_equal_weighting_of_uneven_microbatches(self):
        examples = torch.arange(1.0, 6.0).reshape(-1, 1)
        targets = torch.zeros_like(examples)

        def make_model():
            model = nn.Linear(1, 1, bias=False)
            nn.init.ones_(model.weight)
            return model

        def reference(model):
            nn.functional.mse_loss(model(examples), targets).backward()

        def accumulate(model, weighted):
            for x, y in zip(examples.split(3), targets.split(3)):
                loss = nn.functional.mse_loss(model(x), y)
                (loss * (len(x) / len(examples) if weighted else 0.5)).backward()

        broken = audit_gradients(make_model, reference, lambda model: accumulate(model, False))
        fixed = audit_gradients(make_model, reference, lambda model: accumulate(model, True))

        self.assertTrue(fixed.passed)
        self.assertFalse(broken.passed)
        self.assertEqual(broken.parameters[0].status, "mismatch")
        self.assertAlmostEqual(broken.parameters[0].max_abs_error, 3.1666667, places=5)

    def test_restores_initial_parameters_and_buffers_between_paths(self):
        initial_values = iter([2.0, 4.0])

        def make_model():
            model = nn.Linear(1, 1, bias=False)
            value = next(initial_values)
            nn.init.constant_(model.weight, value)
            model.register_buffer("scale", torch.tensor(value))
            return model

        def backward(model):
            (model(torch.ones(1, 1)) * model.scale).square().sum().backward()
            model.scale.zero_()

        self.assertTrue(audit_gradients(make_model, backward, backward).passed)

    def test_reports_missing_non_finite_and_empty_gradients(self):
        def make_model():
            return nn.Linear(1, 1)

        def reference(model):
            model(torch.ones(1, 1)).sum().backward()

        def candidate(model):
            (model.weight * float("inf")).sum().backward()

        report = audit_gradients(make_model, reference, candidate)
        self.assertFalse(report.passed)
        self.assertIn("weight: non_finite", report.summary())
        self.assertIn("bias: missing_candidate", report.summary())

        reverse = audit_gradients(make_model, candidate, reference)
        self.assertIn("bias: missing_reference", reverse.summary())

        empty = audit_gradients(make_model, lambda _: None, lambda _: None)
        self.assertFalse(empty.passed)
        self.assertIn("neither path", empty.summary())


if __name__ == "__main__":
    unittest.main()
