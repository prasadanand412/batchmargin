from copy import deepcopy
import gc
import unittest
from unittest.mock import patch

import torch

from batchmargin import OneBatchRun, checkpoint_blocks, tune_checkpointing
from batchmargin.throughput import ThroughputTrial


class KeywordBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *, inputs):
        self.calls += 1
        return inputs.sin()


class StatefulBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.zeros(()))

    def forward(self, inputs):
        self.counter.add_(1)
        return inputs.sin()


class CheckpointingTests(unittest.TestCase):
    def test_copy_uses_its_own_parameters_and_survives_original_deletion(self):
        original = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            original[0].weight.fill_(2.)
        checkpoint_blocks(original, ("0",))
        copied = deepcopy(original)
        with torch.no_grad():
            copied[0].weight.fill_(5.)

        inputs = torch.ones(1, 1, requires_grad=True)
        output = copied(inputs)
        self.assertEqual(output.item(), 5.)
        output.sum().backward()
        self.assertIsNone(original[0].weight.grad)
        self.assertEqual(copied[0].weight.grad.item(), 1.)
        self.assertEqual(inputs.grad.item(), 5.)

        del original
        gc.collect()
        self.assertEqual(copied(inputs).item(), 5.)
        with self.assertRaisesRegex(ValueError, "already has"):
            checkpoint_blocks(copied, ("0",))

    def test_checkpoint_recomputes_keyword_inputs_and_preserves_gradients(self):
        reference = torch.nn.Module()
        reference.block = KeywordBlock()
        candidate = deepcopy(reference)
        checkpoint_blocks(candidate, ("block",))
        original = torch.tensor([.2, .8], requires_grad=True)
        replay = original.detach().clone().requires_grad_()
        reference.block(inputs=original).sum().backward()
        candidate.block(inputs=replay).sum().backward()
        self.assertEqual(reference.block.calls, 1)
        self.assertEqual(candidate.block.calls, 2)
        torch.testing.assert_close(original.grad, replay.grad, rtol=0, atol=0)

    def test_checkpoint_rejects_overlapping_blocks_before_mutating_them(self):
        model = torch.nn.Sequential(torch.nn.Sequential(torch.nn.ReLU()))
        original = model[0].forward
        with self.assertRaisesRegex(ValueError, "overlap"):
            checkpoint_blocks(model, ("0", "0.0"))
        self.assertEqual(model[0].forward, original)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_separate_small_audit_avoids_full_batch_reference_oom(self):
        observed = []
        measuring = False

        def run(batch_size):
            model = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Tanh()).cuda()
            inputs = torch.ones((batch_size, 6), device="cuda")
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)

            def loss():
                observed.append((measuring, len(inputs)))
                if not measuring and len(inputs) == 8:
                    raise torch.cuda.OutOfMemoryError("simulated full-batch reference OOM")
                return model(inputs).square().mean()

            return OneBatchRun(model, optimizer, loss)

        def benchmark(factory, setups, batch_for, **settings):
            nonlocal measuring
            measuring = True
            try:
                trials = {}
                for name in setups:
                    reserved = 300 if name == "off" else 150
                    with patch("torch.cuda.max_memory_reserved", return_value=reserved):
                        factory(name)()
                    trials[name] = [ThroughputTrial(batch_for(name), 1, "ok", 1., 100., reserved)]
                return settings["device"], trials
            finally:
                measuring = False

        config = dict(batch_size=8, budget_bytes=200, warmup_steps=0, measured_steps=1, repeats=1,
                      audit_warmup_steps=0)
        with patch("batchmargin.checkpointing._benchmark_trials", side_effect=benchmark):
            same = tune_checkpointing(lambda: run(8), {"blocks": ("0",)}, **config)
            self.assertIsNone(same.recommended)
            self.assertIn("out of CUDA memory", same.results[1].verification_issue)
            observed.clear()
            smaller = tune_checkpointing(lambda: run(8), {"blocks": ("0",)}, make_audit_run=lambda: run(2), **config)
        self.assertEqual(observed, [(True, 8), (True, 8), (False, 2), (False, 2)])
        self.assertEqual(smaller.recommended.name, "blocks")
        self.assertTrue(smaller.recommended.gradients_match)
        self.assertIn("separate audit workload", smaller.summary())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_selects_fastest_setup_that_fits_and_passes_verification(self):
        inputs = torch.ones((4, 6), device="cuda")
        def make_run():
            model = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Tanh(), StatefulBlock()).cuda()
            optimizer = torch.optim.AdamW(model.parameters())
            return OneBatchRun(model, optimizer, lambda: model(inputs).square().mean())

        def measured_trials(factory, setups, batch_for, **settings):
            measurements = {"off": (300, 160), "safe": (150, 100), "stateful": (180, 120), "slow": (160, 90)}
            result = {}
            for name in setups:
                reserved, rate = measurements[name]
                with patch("torch.cuda.max_memory_reserved", return_value=reserved):
                    factory(name)()
                result[name] = [ThroughputTrial(batch_for(name), 1, "ok", 1., rate, reserved)]
            return settings["device"], result

        with patch("batchmargin.checkpointing._benchmark_trials", side_effect=measured_trials):
            report = tune_checkpointing(
                make_run, {"safe": ("0",), "stateful": ("2",), "slow": ("1",)},
                batch_size=4, budget_bytes=200, warmup_steps=0, measured_steps=1, repeats=1,
            )
        rows = {row.name: row for row in report.results}
        self.assertEqual(report.recommended.name, "safe")
        self.assertFalse(rows["off"].fits_budget)
        self.assertIsNone(rows["off"].gradient_audit)
        self.assertTrue(rows["safe"].gradients_match)
        self.assertTrue(rows["slow"].gradients_match)
        self.assertTrue(rows["stateful"].gradient_audit.passed)
        self.assertIn("buffers differ", rows["stateful"].verification_issue)
