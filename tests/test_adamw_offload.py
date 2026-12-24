import unittest

import torch

from batchmargin import AdamWOffloadRun, offloaded_adamw, tune_adamw_state_offload


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native",
                     "Native CUDA allocator required")
class AdamWOffloadTests(unittest.TestCase):
    def test_exact_updates_and_resumed_pinned_state(self):
        expected = torch.nn.Linear(16, 8, device="cuda")
        actual = torch.nn.Linear(16, 8, device="cuda")
        actual.load_state_dict(expected.state_dict())
        reference = torch.optim.AdamW(expected.parameters(), fused=True)
        candidate = offloaded_adamw(actual.parameters(), offload_tensors=1)
        for step in range(3):
            if step == 1:
                candidate = offloaded_adamw(actual.parameters(), offload_tensors=1)
                candidate.load_state_dict(reference.state_dict())
            for left, right in zip(expected.parameters(), actual.parameters(), strict=True):
                left.grad = torch.arange(left.numel(), device="cuda").reshape_as(left).float().add_(step)
                right.grad = left.grad.clone()
            reference.step()
            candidate.step()
            candidate.state_dict()
            self.assertTrue(candidate.state[actual.weight]["exp_avg"].is_pinned())
            for left, right in zip(expected.parameters(), actual.parameters(), strict=True):
                self.assertTrue(torch.equal(left, right))
                for key, value in reference.state[left].items():
                    self.assertTrue(torch.equal(value.cpu(), candidate.state[right][key].cpu()))

    def test_recommends_only_after_measured_fused_overage_and_exact_replay(self):
        mib = 2**20

        def build(factory, *, overage=True, change_candidate=False):
            model = torch.nn.Linear(8, 4, device="cuda")
            opt = factory(model.parameters())
            is_candidate = hasattr(opt, "pinned_state_bytes")
            if change_candidate and is_candidate:
                with torch.no_grad():
                    model.weight.add_(1.)

            def backward():
                if overage and not is_candidate:
                    torch.empty(288 * mib, dtype=torch.uint8, device="cuda")
                loss = model(torch.ones(2, 8, device="cuda")).square().mean()
                loss.backward()
                return loss

            return AdamWOffloadRun(model, backward)

        opts = dict(batch_size=2, budget_bytes=192*mib, audit_budget_bytes=512*mib, offload_tensors=1,
                    repeats=2, warmup_steps=0, measured_steps=1, verify_steps=2)
        cap = torch.cuda.get_per_process_memory_fraction()
        passed = tune_adamw_state_offload(build, **opts)
        self.assertEqual(passed.recommended, 1, passed.summary())
        self.assertTrue(passed.replay_exact)
        self.assertGreater(passed.fused_reference_reserved_bytes, opts["budget_bytes"])
        fails = tune_adamw_state_offload(lambda factory: build(factory, change_candidate=True), **opts)
        self.assertFalse(fails.replay_exact)
        self.assertIsNone(fails.recommended)
        fits = tune_adamw_state_offload(lambda factory: build(factory, overage=False), **opts)
        self.assertIsNone(fits.recommended)
        self.assertTrue(all(row.status == "ok" for row in fits.fused))
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), cap)
