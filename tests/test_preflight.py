import unittest
from unittest.mock import Mock, patch

from batchmargin import LoaderConfig, OneBatchReport, ParameterCheck, PreflightWorkload, Recommendation, run_preflight
from batchmargin.dataloader import LoaderReport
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
        memory = Recommendation("cuda:0", 64, 64, 0, (), 0.0)
        lower = BatchThroughput(16, (ThroughputTrial(16, 1, "ok", 1.0, 99.0, 512),))
        faster = BatchThroughput(64, (ThroughputTrial(64, 1, "ok", 1.0, 100.0, 2048),))
        throughput = ThroughputReport("cuda:0", (lower, faster))

        def loader(make_loader, make_step, configs, *, batch_size, **kwargs):
            self.assertEqual(batch_size, 16)
            make_loader(config)
            make_step()
            return LoaderReport(())

        with patch("batchmargin.preflight.check_one_batch", return_value=check):
            with patch("batchmargin.preflight.find_batch_size", return_value=memory):
                with patch("batchmargin.preflight.benchmark_throughput", return_value=throughput) as timer:
                    with patch("batchmargin.preflight.benchmark_dataloader", side_effect=loader):
                        report = run_preflight(workload, [16, 64, 128], [config], cap=128)
        self.assertEqual(timer.call_args.args[1], (16, 64))
        self.assertEqual(report.recommended_batch, 16)
        self.assertEqual(report.throughput.best_batch, 64)
        workload.make_loader.assert_called_once_with(16, config)
        workload.make_loader_step.assert_called_once_with(16)
        self.assertIn("99.0 samples/s", report.summary())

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
