import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from batchmargin import LoaderConfig, LoaderReport, LoaderResult, LoaderTrial, ThroughputTrial, OneBatchReport, ParameterCheck, PreflightReport, Reading, Recommendation
from batchmargin.cli import main
from batchmargin.search import Probe


class CLITests(unittest.TestCase):
    def run_json(self, *args):
        output = io.StringIO()
        with patch("sys.argv", ["batchmargin", *args, "--json"]):
            with contextlib.redirect_stdout(output), patch("torch.cuda.get_device_name", return_value="Example GPU"):
                code = main()
        return code, json.loads(output.getvalue())

    def test_precision_cli_loads_workload_and_emits_versioned_json(self):
        from batchmargin.precision import PrecisionTuningReport

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "precision_example.py"
            path.write_text(
                "def factory(*, device, batch_size):\n"
                "    assert device == 'cuda:0' and batch_size == 8\n"
                "    print('loading workload')\n"
                "    return lambda: 'run', lambda mode, seed: .5\n",
                encoding="utf-8",
            )
            report = PrecisionTuningReport("cuda:0", 16 * 2**20, (), None, None, None)
            messages = io.StringIO()
            with patch("batchmargin.cli.tune_precision", return_value=report) as tune:
                with contextlib.redirect_stderr(messages):
                    code, document = self.run_json(
                        "precision", f"{path}:factory", "--batch-size", "8", "--budget-mib", "16",
                        "--quality-rule", "equivalence", "--quality-seeds", "3", "4", "5",
                    )

        self.assertEqual(code, 1)
        self.assertFalse(document["ok"])
        self.assertEqual(document["command"], "precision")
        self.assertEqual(document["schema_version"], 1)
        self.assertIn("loading workload", messages.getvalue())
        self.assertEqual(tune.call_args.args[0](), "run")
        self.assertEqual(tune.call_args.kwargs["evaluate_quality"]("fp32", 3), .5)
        self.assertEqual(tune.call_args.kwargs["quality_rule"], "equivalence")
        self.assertEqual(tune.call_args.kwargs["quality_seeds"], (3, 4, 5))
        self.assertEqual(tune.call_args.kwargs["budget_bytes"], 16 * 2**20)

    def test_compare_regression_exit_keeps_the_comparison_in_json(self):
        def document(rate):
            return {
                "schema_version": 1, "command": "preflight", "ok": True, "report": {
                    "benchmark_context": {
                        "workload_id": "ci", "precision": "fp32", "sample_shape": [4], "settings": {"repeats": 2},
                    },
                    "throughput": {"batches": [{
                        "batch_size": 8,
                        "trials": [{"status": "ok", "samples_per_second": rate + offset} for offset in (0, 1)],
                    }]},
                },
            }

        with tempfile.TemporaryDirectory() as folder:
            baseline, candidate = (Path(folder) / name for name in ("baseline.json", "candidate.json"))
            baseline.write_text(json.dumps(document(100)), encoding="utf-8")
            candidate.write_text(json.dumps(document(90)), encoding="utf-8")
            advisory, _ = self.run_json("compare", str(baseline), str(candidate))
            gated, failure = self.run_json("compare", str(baseline), str(candidate), "--max-regression", ".05")
        self.assertEqual((advisory, gated), (0, 1))
        self.assertFalse(failure["ok"])
        self.assertEqual(failure["report"]["regression_check"]["failures"][0]["batch_size"], 8)

    def test_demo_json_includes_raw_readings(self):
        reading = Reading(16, "verification", Probe("ok", 800, 900, 600), 0.1)
        report = Recommendation("cuda:0", 16, 16, 100, (reading,), 0.1)
        with patch("batchmargin.cli.find_batch_size", return_value=report):
            code, document = self.run_json("demo", "--cap", "16")

        self.assertEqual(code, 0)
        self.assertEqual(document["schema_version"], 1)
        self.assertTrue(document["ok"])
        self.assertEqual(document["report"]["verified_batch"], 16)
        self.assertEqual(document["report"]["readings"][0]["result"]["allocated_bytes"], 600)

    def test_demo_json_includes_failure_even_without_a_verified_batch(self):
        report = Recommendation("cuda:0", None, None, 100, (), 0.1)
        with patch("batchmargin.cli.find_batch_size", return_value=report):
            code, document = self.run_json("demo")

        self.assertEqual(code, 1)
        self.assertFalse(document["ok"])
        self.assertIsNone(document["report"]["verified_batch"])
        self.assertEqual(document["error"], "No batch verified.")

    def test_preflight_json_replaces_nonfinite_loss_with_null(self):
        check = OneBatchReport((0.8, float("nan")), 1, (), "non_finite_loss")
        report = PreflightReport(check, stop_reason="Fix the one-batch check before tuning.")
        with patch("torch.cuda.is_available", return_value=True):
            with patch("batchmargin.cli.run_preflight", return_value=report):
                code, document = self.run_json("preflight")

        self.assertEqual(code, 1)
        self.assertFalse(document["ok"])
        self.assertEqual(document["report"]["one_batch"]["losses"], [0.8, None])
        self.assertIsNone(document["report"]["one_batch"]["observed_loss_change"])
        self.assertEqual(document["report"]["one_batch"]["stop_reason"], "non_finite_loss")
        self.assertIsNone(document["report"]["best_loader"])

    def test_preflight_exposes_loss_and_unused_parameter_advisories(self):
        unused = ParameterCheck("aux.weight", True, True, False, False)
        check = OneBatchReport((0.8, 0.8), 2, (unused,), "completed")
        report = PreflightReport(check, stop_reason="No batch passed memory verification.")
        with patch("torch.cuda.is_available", return_value=True):
            with patch("batchmargin.cli.run_preflight", return_value=report):
                _, document = self.run_json("preflight")

        one_batch = document["report"]["one_batch"]
        self.assertEqual(one_batch["observed_loss_change"], 0.0)
        self.assertEqual(one_batch["trainable_without_gradients"], ["aux.weight"])
        self.assertIn("loss did not decrease", report.summary())
        self.assertIn("No gradient observed for trainable parameters: aux.weight", report.summary())

    def test_cli_loads_file_and_sends_workload_messages_to_stderr(self):
        check = OneBatchReport((1.0, 0.9), 2, (), "completed")
        report = PreflightReport(check, stop_reason="No batch passed memory verification.")

        def run(workload, sizes, configs, **options):
            self.assertEqual(workload.make_step.__module__, "custom_preflight")
            self.assertEqual(workload.make_step(4), "cuda:0")
            self.assertEqual(sizes, [4, 8])
            self.assertEqual(configs, [LoaderConfig(w, p) for w in (0, 2) for p in (False, True)])
            self.assertEqual(options["cap"], 12)
            self.assertEqual(options["headroom"], 0.2)
            self.assertEqual(options["measured_steps"], 2)
            self.assertEqual(options["repeats"], 1)
            print("benchmark progress")
            return report

        with tempfile.TemporaryDirectory(prefix="batchmargin workload ") as directory:
            workload = Path(directory) / "custom_preflight.py"
            workload.write_text(
                "from batchmargin import PreflightWorkload\n"
                "print('module loaded')\n"
                "def make_workload(*, device):\n"
                "    print(f'factory on {device}')\n"
                "    def step(size): return device\n"
                "    return PreflightWorkload(step, step, step, step)\n",
                encoding="utf-8",
            )
            stderr = io.StringIO()
            with patch("torch.cuda.is_available", return_value=True):
                with patch("batchmargin.cli.run_preflight", side_effect=run):
                    with contextlib.redirect_stderr(stderr):
                        code, document = self.run_json(
                            "preflight", f"{workload}:make_workload",
                            "--batch-sizes", "4", "8", "--cap", "12", "--headroom", "0.2",
                            "--loader-workers", "0", "2", "--measured-steps", "2", "--repeats", "1",
                            "--workload-id", "test-rev-1", "--precision", "bf16", "--sample-shape", "1", "252",
                        )
            self.assertNotIn("custom_preflight", sys.modules)
            self.assertNotIn(directory, sys.path)

        self.assertEqual(code, 1)
        self.assertEqual(document["error"], report.stop_reason)
        context = document["report"]["benchmark_context"]
        self.assertEqual(context["workload_id"], "test-rev-1")
        self.assertEqual(context["gpu"], "Example GPU")
        self.assertEqual(context["sample_shape"], [1, 252])
        self.assertEqual(context["precision"], "bf16")
        self.assertEqual(context["settings"]["cap"], 12)
        self.assertEqual(context["settings"]["loader_workers"], [0, 2])
        self.assertIn("module loaded", stderr.getvalue())
        self.assertIn("factory on cuda:0", stderr.getvalue())
        self.assertIn("benchmark progress", stderr.getvalue())

    def test_cli_checks_importable_factory_return_type(self):
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "batchmargin_cli_invalid_test.py"
            module.write_text("def factory(*, device): return 42\n", encoding="utf-8")
            with patch("sys.path", [directory, *sys.path]):
                with patch("torch.cuda.is_available", return_value=True):
                    code, document = self.run_json("preflight", f"{module.stem}:factory")
            sys.modules.pop(module.stem, None)

        self.assertEqual(code, 1)
        self.assertIn("must return a PreflightWorkload", document["error"])

    def test_cli_reports_missing_workload_file(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.py"
            with patch("torch.cuda.is_available", return_value=True):
                code, document = self.run_json("preflight", f"{missing}:factory")
        self.assertEqual(code, 1)
        self.assertIn("Workload file does not exist", document["error"])

    def test_min_throughput_preserves_report_and_checks_selected_loader_median(self):
        configs = (
            LoaderResult(LoaderConfig(0), (LoaderTrial(ThroughputTrial(16, 1, "ok", 1.0, 100.0, 100), .05),)),
            LoaderResult(LoaderConfig(1), (LoaderTrial(ThroughputTrial(16, 1, "ok", 1.0, 200.0, 100), .01),)),
        )
        report = PreflightReport(OneBatchReport((1.0, .5), 2, (), "completed"), loader=LoaderReport(configs))
        for limit, expected in ((200, 0), (201, 1)):
            with self.subTest(limit=limit):
                with patch("torch.cuda.is_available", return_value=True):
                    with patch("batchmargin.cli.run_preflight", return_value=report):
                        code, document = self.run_json("preflight", "--min-throughput", str(limit))
                self.assertEqual(code, expected)
                self.assertEqual(document["report"]["throughput_check"], {
                    "minimum_samples_per_second": float(limit),
                    "observed_samples_per_second": 200.0,
                    "passed": expected == 0,
                })

    def test_min_throughput_marks_missing_result_failed(self):
        report = PreflightReport(OneBatchReport((1.0,), 1, (), "completed"), loader=LoaderReport(()))
        with patch("torch.cuda.is_available", return_value=True):
            with patch("batchmargin.cli.run_preflight", return_value=report):
                code, document = self.run_json("preflight", "--min-throughput", "100")
        self.assertEqual(code, 1)
        check = document["report"]["throughput_check"]
        self.assertIsNone(check["observed_samples_per_second"])
        self.assertFalse(check["passed"])

    def test_min_throughput_requires_a_finite_positive_number(self):
        with patch("torch.cuda.is_available", return_value=True):
            code, document = self.run_json("preflight", "--min-throughput", "nan")
        self.assertEqual(code, 1)
        self.assertIn("finite positive number", document["error"])

    def test_markdown_keeps_early_failure_shareable(self):
        output = io.StringIO()
        with patch("sys.argv", ["batchmargin", "preflight", "--device", "cpu", "--markdown"]):
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(), 1)
        self.assertIn("# BatchMargin preflight", output.getvalue())
        self.assertIn("**Result:** Failed", output.getvalue())
        self.assertIn("requires an available CUDA device", output.getvalue())

    def test_advisory_warnings_preserve_report_and_can_fail_ci(self):
        from batchmargin import MemoryGrowthReport

        trial = ThroughputTrial(16, 1, "ok", 1.0, 100.0, 900)
        loader = LoaderReport((LoaderResult(LoaderConfig(0), (LoaderTrial(trial, .01),)),))
        param = ParameterCheck("aux.weight", True, True, False, False)
        check = OneBatchReport((1.0, .995), 2, (param,), "completed")
        growth = MemoryGrowthReport("cuda:0", (), "sustained_growth")
        report = PreflightReport(check, loader=loader, verification=growth)
        with patch("torch.cuda.is_available", return_value=True), patch("batchmargin.cli.run_preflight", return_value=report):
            default, document = self.run_json("preflight")
            strict, failed = self.run_json("preflight", "--fail-on-warning")
            _, relaxed = self.run_json("preflight", "--min-loss-drop", "0.001")

        self.assertEqual(default, 0)
        self.assertEqual(strict, 1)
        expected = ["loss_drop_below_threshold", "unused_trainable_parameters", "sustained_memory_growth"]
        self.assertEqual([w["code"] for w in document["report"]["warnings"]], expected)
        self.assertEqual(failed["report"]["warnings"], document["report"]["warnings"])
        self.assertEqual([w["code"] for w in relaxed["report"]["warnings"]], expected[1:])

    def test_preflight_unavailable_device_returns_json_error(self):
        code, document = self.run_json("preflight", "--device", "cpu")
        self.assertEqual(code, 1)
        self.assertFalse(document["ok"])
        self.assertIsNone(document["report"])
        self.assertIn("requires an available CUDA device", document["error"])
