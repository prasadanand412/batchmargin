import unittest

import torch

from batchmargin import CUDAGraphReport, CUDAGraphTrial, cuda_graph_step, tune_cuda_graph

MIB = 2**20
CUDA = torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native"


class CUDAGraphTests(unittest.TestCase):
    def test_recommendation_requires_complete_clear_paired_wins_and_matching_state(self):
        trial = CUDAGraphTrial("ok", 1., 1, 2, 0., 1., 0)
        for ratios, matched, expected in [
            ((1.2, 1.1, 1.0), True, True),
            ((1.2, 1.01, 1.0), True, False),
            ((1.2, 1.1), True, False),
            ((1.2, 1.1, 1.0), False, False),
        ]:
            with self.subTest(ratios=ratios, matched=matched):
                report = CUDAGraphReport((trial,) * 3, (trial,) * 3, 3, .05, ratios, (), matched)
                self.assertEqual(report.recommends_graph, expected)

    @unittest.skipUnless(CUDA, "Native CUDA allocator required")
    def test_capture_matches_eager_with_short_tail_in_the_middle_and_restores_cap(self):
        torch.cuda.empty_cache()
        previous = torch.cuda.get_per_process_memory_fraction()
        full = (torch.ones(4, 3, device="cuda"), torch.ones(4, 1, device="cuda"))
        tail = tuple(x[:2] for x in full)

        def make_step():
            torch.manual_seed(42)
            model = torch.nn.Linear(3, 1, device="cuda")
            optimizer = torch.optim.AdamW(model.parameters(), capturable=True, foreach=True)
            def update(batch):
                optimizer.zero_grad(set_to_none=False)
                (model(batch[0]) - batch[1]).square().mean().backward()
                optimizer.step()
            return model, optimizer, update

        eager, eager_opt, eager_step = make_step()
        graph, graph_opt, graph_step = make_step()
        for batch in (full, full, full, tail, full):
            eager_step(batch)
        with cuda_graph_step(graph_step, full, (full, full), budget_bytes=1024 * MIB) as run:
            for batch in (full, tail, full):
                run(batch)
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), previous)
        with self.assertRaisesRegex(RuntimeError, "inside"):
            run(full)
        torch.testing.assert_close(graph.state_dict(), eager.state_dict())
        torch.testing.assert_close(graph_opt.state_dict(), eager_opt.state_dict())

    @unittest.skipUnless(CUDA, "Native CUDA allocator required")
    def test_tuner_records_pairs_and_rejects_over_budget_setup(self):
        def batches():
            batch = (torch.ones(4, 3, device="cuda"), torch.ones(4, 1, device="cuda"))
            return iter((batch, batch, batch, tuple(x[:2] for x in batch), batch))

        def state():
            model = torch.nn.Linear(3, 1, device="cuda")
            return model, torch.optim.AdamW(model.parameters(), capturable=True, foreach=True)

        def update(model, optimizer, batch):
            optimizer.zero_grad(set_to_none=False)
            (model(batch[0]) - batch[1]).square().mean().backward()
            optimizer.step()

        opts = dict(warmup_steps=2, measured_steps=3, repeats=3)
        report = tune_cuda_graph(state, batches, update, budget_bytes=1024 * MIB, **opts)
        self.assertTrue(report.updates_match, report.summary())
        self.assertEqual(len(report.ratios), 3)
        self.assertTrue(all(row.short_batches == 1 for row in report.graph))
        before = torch.cuda.get_per_process_memory_fraction()
        def oversized():
            torch.empty(16 * MIB, device="cuda", dtype=torch.uint8)
            return state()
        constrained = tune_cuda_graph(oversized, batches, update, budget_bytes=2 * MIB, **opts)
        self.assertFalse(constrained.recommends_graph)
        self.assertTrue(all(row.status in ("oom", "over_budget") for row in (*constrained.eager, *constrained.graph)))
        self.assertEqual(torch.cuda.get_per_process_memory_fraction(), before)
