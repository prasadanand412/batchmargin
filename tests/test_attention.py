import time
import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from batchmargin import AttentionBackendRun, attention_backend, tune_attention_backend


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                     and torch.cuda.get_allocator_backend() == "native",
                     "Native BF16 CUDA required")
class AttentionBackendTests(unittest.TestCase):
    def test_gates_and_audit_warning(self):
        q = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        try:
            with attention_backend("cudnn"):
                torch.autograd.grad(scaled_dot_product_attention(q, q, q).float().mean(), q)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            if "No available kernel" in str(exc) or "No viable backend" in str(exc):
                self.skipTest("cuDNN SDPA unavailable on this device")
            raise
        del q

        def factory(*, slower=False, over_budget=False, use_attention=True):
            def make_run(mode, seed):
                model = torch.nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
                model.variant = mode
                opt = torch.optim.SGD(model.parameters(), lr=.1 if mode == "default" else .2)
                data = torch.ones(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16)

                def step():
                    if mode == ("cudnn" if slower else "default"):
                        time.sleep(.04)
                    if over_budget and mode == "cudnn":
                        torch.empty(768 * 2**20, dtype=torch.uint8, device="cuda")
                    opt.zero_grad(set_to_none=True)
                    q = model(data)
                    value = scaled_dot_product_attention(q, q, q) if use_attention else q
                    loss = value.float().square().mean()
                    loss.backward()
                    opt.step()
                    return loss

                return AttentionBackendRun(model, opt, step)
            return make_run

        evaluations = []

        def evaluate(model, seed):
            evaluations.append((model.variant, seed))
            return .6

        settings = dict(samples_per_update=1, budget_bytes=512 * 2**20,
                        quality_seeds=(1, 2), quality_updates=2, warmup_steps=1, measured_steps=1, repeats=3)
        previous = torch.cuda.get_per_process_memory_fraction()
        flags = (torch.backends.cuda.cudnn_sdp_enabled(), torch.backends.cuda.math_sdp_enabled())
        passed = tune_attention_backend(factory(), evaluate_ap=evaluate, **settings)
        self.assertEqual(passed.recommended, "cudnn", passed.summary())
        self.assertEqual(passed.quality.status, "within_margin")
        self.assertEqual(len(evaluations), 4)
        self.assertTrue(passed.audit.update_mismatches)
        self.assertIn("Audit warning", passed.summary())

        failed = tune_attention_backend(factory(), evaluate_ap=lambda m, seed: .52 if m.variant == "cudnn" else .6,
                                         **settings)
        self.assertEqual(failed.recommended, "default")
        self.assertEqual(failed.quality.status, "outside_margin")

        for workload in (factory(slower=True), factory(over_budget=True), factory(use_attention=False)):
            result = tune_attention_backend(workload, evaluate_ap=evaluate, **settings)
            self.assertEqual(result.recommended, "default", result.summary())
            self.assertIsNone(result.quality)
        self.assertEqual(len(evaluations), 4)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), previous)
        self.assertEqual((torch.backends.cuda.cudnn_sdp_enabled(), torch.backends.cuda.math_sdp_enabled()), flags)
