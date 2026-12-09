import contextlib
import io
import json
import unittest
from unittest.mock import patch

from batchmargin import OneBatchReport, PreflightReport, Reading, Recommendation
from batchmargin.cli import main
from batchmargin.search import Probe


class CLITests(unittest.TestCase):
    def run_json(self, *args):
        output = io.StringIO()
        with patch("sys.argv", ["batchmargin", *args, "--json"]):
            with contextlib.redirect_stdout(output):
                code = main()
        return code, json.loads(output.getvalue())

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
        self.assertEqual(document["report"]["one_batch"]["stop_reason"], "non_finite_loss")
        self.assertIsNone(document["report"]["best_loader"])

    def test_preflight_unavailable_device_returns_json_error(self):
        code, document = self.run_json("preflight", "--device", "cpu")
        self.assertEqual(code, 1)
        self.assertFalse(document["ok"])
        self.assertIsNone(document["report"])
        self.assertIn("requires an available CUDA device", document["error"])
