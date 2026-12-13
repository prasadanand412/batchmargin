import unittest
from unittest.mock import Mock, patch

from batchmargin import LoaderConfig, OneBatchReport, ParameterCheck, PreflightWorkload, Recommendation, run_preflight
from batchmargin.cuda import Reading
from batchmargin.dataloader import LoaderReport, LoaderResult, LoaderTrial
from batchmargin.memory_growth import MemoryGrowthReport
from batchmargin.search import Probe
from batchmargin.throughput import BatchThroughput, ThroughputReport, ThroughputTrial


class PreflightTests(unittest.TestCase):
    def test_adapter_reuses_batch_with_fresh_state_in_each_phase(self):
        states = [(Mock(), Mock()) for _ in range(3)]
        make_state = Mock(side_effect=states)
        make_batch = Mock(side_effect=lambda size: size)
        loss = Mock()
        workload = PreflightWorkload.from_training(
            make_state=make_state, make_batch=make_batch, loss=loss,
            make_loader=Mock(), check_batch_size=8,
        )
        workload.make_one_batch_run().loss()
        step = workload.make_step(32)
        step()
        step()
        workload.make_loader_step(32)("from loader")
        self.assertEqual(make_state.call_count, 3)
        self.assertEqual([call.args for call in make_batch.call_args_list], [(8,), (32,)])
        self.assertEqual([c.args[1] for c in loss.call_args_list], [8, 32, 32, "from loader"])
        self.assertEqual(states[1][1].step.call_count, 2)
        states[2][1].step.assert_called_once()

    def test_custom_step_overrides_benchmark_update_only(self):
        state = Mock(), Mock()
        update, loss = Mock(), Mock()
        workload = PreflightWorkload.from_training(
            make_state=lambda: state, make_batch=lambda size: size, loss=loss,
            make_loader=Mock(), train_step=update,
        )
        workload.make_one_batch_run().loss()
        workload.make_step(16)()
        workload.make_loader_step(16)("loaded")
        loss.assert_called_once_with(state[0], 16)
        self.assertEqual([call.args[2] for call in update.call_args_list], [16, "loaded"])
        state[1].step.assert_not_called()

    def test_prefers_lower_memory_near_tie_and_passes_batch_to_loader(self):
        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        config = LoaderConfig(0)
        check = OneBatchReport((1.0, 0.1), 2, (), "completed")
        verification = Reading(64, "verification", Probe("ok", 2048, 2300), 0.0)
        memory = Recommendation("cuda:0", 64, 64, 400, (verification,), 0.0)
        lower = BatchThroughput(16, (
            ThroughputTrial(16, 1, "ok", 1.0, 97.0, 512),
            ThroughputTrial(16, 2, "ok", 1.0, 99.0, 512),
            ThroughputTrial(16, 3, "ok", 1.0, 101.0, 512),
        ))
        faster = BatchThroughput(64, (ThroughputTrial(64, 1, "ok", 1.0, 100.0, 2048),))
        throughput = ThroughputReport("cuda:0", (lower, faster))

        def loader(make_loader, make_step, configs, *, batch_size, **kwargs):
            self.assertEqual(batch_size, 16)
            self.assertEqual(kwargs["budget_bytes"], 2300)
            self.assertEqual(kwargs["headroom_bytes"], 400)
            make_loader(config)
            make_step()
            trial = ThroughputTrial(16, 1, "ok", 1., 99., 512)
            return LoaderReport((LoaderResult(config, (LoaderTrial(trial, .01),)),))

        with patch("batchmargin.preflight.check_one_batch", return_value=check):
            with patch("batchmargin.preflight.find_batch_size", return_value=memory):
                with patch("batchmargin.preflight.benchmark_throughput", return_value=throughput) as timer:
                    with patch("batchmargin.preflight.benchmark_dataloader", side_effect=loader):
                        report = run_preflight(workload, [16, 64, 128], [config], cap=128)
        self.assertEqual(timer.call_args.args[1], (16, 64))
        self.assertEqual(timer.call_args.kwargs["budget_bytes"], 2300)
        self.assertEqual(timer.call_args.kwargs["headroom_bytes"], 400)
        self.assertEqual(report.recommended_batch, 16)
        self.assertTrue(report.passed)
        self.assertEqual(report.throughput.best_batch, 64)
        workload.make_loader.assert_called_once_with(16, config)
        workload.make_loader_step.assert_called_once_with(16)
        self.assertIn("99.0 samples/s median (range 97.0–101.0)", report.summary())

    def test_loader_failure_withdraws_batch_recommendation_and_matches_cli(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from batchmargin.cli import _show_preflight_report

        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        config = LoaderConfig(0)
        check = OneBatchReport((1., .5), 2, (), "completed")
        reading = Reading(4, "verification", Probe("ok", 700, 850), 0.)
        memory = Recommendation("cuda:0", 4, 4, 150, (reading,), 0.)
        timed = ThroughputTrial(4, 1, "ok", 1., 100., 700)
        throughput = ThroughputReport("cuda:0", (BatchThroughput(4, (timed,)),))
        failed = ThroughputTrial(4, 1, "oom", None, None, None)
        loader = LoaderReport((LoaderResult(config, (LoaderTrial(failed, None),)),))
        with (
            patch("batchmargin.preflight.check_one_batch", return_value=check),
            patch("batchmargin.preflight.find_batch_size", return_value=memory),
            patch("batchmargin.preflight.benchmark_throughput", return_value=throughput),
            patch("batchmargin.preflight.benchmark_dataloader", return_value=loader),
            patch("batchmargin.preflight.check_memory_growth") as verify,
        ):
            report = run_preflight(workload, [4], [config], cap=4, verify_steps=6)
        verify.assert_not_called()
        self.assertIs(report.loader, loader)
        self.assertIs(report.throughput, throughput)
        self.assertIsNone(report.recommended_batch)
        self.assertFalse(report.passed)
        self.assertIn("No loader configuration completed", report.stop_reason)
        output = StringIO()
        with redirect_stdout(output):
            code = _show_preflight_report(report, "cuda:0", json_output=True)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["error"], report.stop_reason)

    def test_skips_loader_when_only_timed_batch_exceeds_vram_budget(self):
        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        check = OneBatchReport((1.0, 0.1), 2, (), "completed")
        verification = Reading(32, "verification", Probe("ok", 700, 850), 0.0)
        memory = Recommendation("cuda:0", 32, 32, 150, (verification,), 0.0)
        trial = ThroughputTrial(32, 1, "over_budget", 1.0, 32.0, 900, 850)
        throughput = ThroughputReport("cuda:0", (BatchThroughput(32, (trial,)),))

        with patch("batchmargin.preflight.check_one_batch", return_value=check):
            with patch("batchmargin.preflight.find_batch_size", return_value=memory):
                with patch("batchmargin.preflight.benchmark_throughput", return_value=throughput):
                    with patch("batchmargin.preflight.benchmark_dataloader") as loader:
                        report = run_preflight(workload, [32], [LoaderConfig(0)], cap=32)

        self.assertIsNone(report.recommended_batch)
        self.assertIn("1 over budget", report.summary())
        self.assertIn("within the VRAM budget", report.stop_reason)
        loader.assert_not_called()

    def test_optional_verification_can_withdraw_a_recommendation_after_oom(self):
        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        config = LoaderConfig(0)
        check = OneBatchReport((1.0, 0.1), 2, (), "completed")
        reading = Reading(16, "verification", Probe("ok", 700, 850), 0.0)
        memory = Recommendation("cuda:0", 16, 16, 150, (reading,), 0.0)
        trial = ThroughputTrial(16, 1, "ok", 1.0, 100.0, 700, 850)
        throughput = ThroughputReport("cuda:0", (BatchThroughput(16, (trial,)),))
        loader = LoaderReport((LoaderResult(config, (LoaderTrial(trial, .01),)),))
        with (
            patch("batchmargin.preflight.check_one_batch", return_value=check),
            patch("batchmargin.preflight.find_batch_size", return_value=memory),
            patch("batchmargin.preflight.benchmark_throughput", return_value=throughput),
            patch("batchmargin.preflight.benchmark_dataloader", return_value=loader),
            patch("batchmargin.preflight.check_memory_growth") as monitor,
        ):
            self.assertIsNone(run_preflight(workload, [16], [config], cap=16).verification)
            monitor.assert_not_called()
            for status, expected in (("sustained_growth", 16), ("oom", None)):
                with self.subTest(status=status):
                    monitor.return_value = MemoryGrowthReport("cuda:0", (), status)
                    report = run_preflight(workload, [16], [config], cap=16, verify_steps=6)
                    self.assertEqual(report.verification.status, status)
                    self.assertEqual(report.recommended_batch, expected)
                    if status == "oom":
                        self.assertIn("OOM at batch 16", report.stop_reason)

    def test_skips_benchmarks_when_gradient_check_fails(self):
        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        check = OneBatchReport((1.0,), 0, (), "non_finite_gradients", ("layer.weight",))
        with patch("batchmargin.preflight.check_one_batch", return_value=check):
            with patch("batchmargin.preflight.find_batch_size") as finder:
                report = run_preflight(workload, [16], [LoaderConfig(0)], cap=16)
        finder.assert_not_called()
        self.assertIn("Non-finite gradients: layer.weight", report.summary())

    def test_skips_benchmarks_for_parameters_missing_from_optimizer(self):
        workload = PreflightWorkload(Mock(), Mock(), Mock(), Mock())
        omitted = ParameterCheck("layer.weight", True, False, True, False)
        check = OneBatchReport((1.0,), 1, (omitted,), "completed")
        with patch("batchmargin.preflight.check_one_batch", return_value=check):
            with patch("batchmargin.preflight.find_batch_size") as finder:
                report = run_preflight(workload, [16], [LoaderConfig(0)], cap=16)
        finder.assert_not_called()
        self.assertIn("layer.weight", report.summary())
        self.assertIsNone(report.recommended_batch)
