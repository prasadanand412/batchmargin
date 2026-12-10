from copy import deepcopy
import unittest

from batchmargin import compare_preflight_reports, render_preflight_markdown


class MarkdownReportTests(unittest.TestCase):
    def test_formats_archived_report_with_ranges_and_peak_memory(self):
        trials = [
            {"samples_per_second": rate, "peak_reserved_bytes": peak, "status": status}
            for rate, peak, status in [
                (100.0, 1024**2, "ok"), (200.0, 2 * 1024**2, "over_budget"), (None, None, "oom"),
            ]
        ]
        document = {
            "schema_version": 1,
            "command": "preflight",
            "ok": False,
            "error": "Run <test> failed",
            "report": {
                "benchmark_context": {"workload_id": "ecg|v1", "gpu": "RTX 5060", "settings": {"repeats": 3}},
                "one_batch": {"stop_reason": "completed", "steps_completed": 2},
                "throughput": {"batches": [{"batch_size": 16, "trials": trials}]},
            },
        }
        markdown = render_preflight_markdown(document)
        self.assertIn(r"Run \<test\> failed", markdown)
        self.assertIn(r"ecg\|v1", markdown)
        self.assertIn("RTX 5060", markdown)
        self.assertIn("| 16 | 150.0 | 100.0–200.0 | 2.00 | 1/3 |", markdown)

    def test_rejects_another_report_type(self):
        with self.assertRaisesRegex(ValueError, "version 1"):
            render_preflight_markdown({"schema_version": 2, "command": "preflight"})


class CompareReportsTests(unittest.TestCase):
    def document(self, *rates):
        trials = [{"samples_per_second": rate, "status": "ok"} for rate in rates]
        return {
            "schema_version": 1, "command": "preflight", "ok": True,
            "report": {
                "benchmark_context": {
                    "workload_id": "same-model-v1", "precision": "fp32", "sample_shape": [16],
                    "settings": {"repeats": len(trials)},
                },
                "recommended_batch": 16,
                "throughput": {"batches": [{"batch_size": 16, "trials": trials}]},
                "loader": {"configurations": [{
                    "config": {"num_workers": 0, "pin_memory": False},
                    "trials": [{"throughput": trial.copy()} for trial in trials],
                }]},
            },
        }

    def test_comparison_matches_workload_and_loader_batch(self):
        before, after = self.document(100), self.document(125)
        after["report"]["benchmark_context"]["gpu"] = "Another GPU"
        result = compare_preflight_reports(before, after)
        self.assertEqual(result["batches"][0]["relative_change"], .25)
        self.assertEqual(result["loaders"][0]["relative_change"], .25)
        self.assertEqual(result["environment_differences"]["gpu"], {"baseline": None, "candidate": "Another GPU"})
        self.assertEqual(result["batches"][0]["signal"], "insufficient_repeats")
        self.assertFalse(compare_preflight_reports(before, after, max_regression=.05)["regression_check"]["passed"])
        after["report"]["recommended_batch"] = 32
        self.assertEqual(compare_preflight_reports(before, after)["loaders"], [])

    def test_rejects_different_precision_and_excludes_failed_trials(self):
        before = self.document(100)
        after = deepcopy(before)
        after["report"]["benchmark_context"]["precision"] = "bf16"
        with self.assertRaisesRegex(ValueError, "precision"):
            compare_preflight_reports(before, after)
        before["report"]["throughput"]["batches"][0]["trials"][0]["status"] = "oom"
        self.assertEqual(compare_preflight_reports(before, before)["batches"], [])
        before["report"]["loader"]["configurations"][0]["trials"][0]["throughput"]["status"] = "over_budget"
        with self.assertRaisesRegex(ValueError, "no matching"):
            compare_preflight_reports(before, before)

    def test_overlapping_ranges_do_not_fail_gate(self):
        result = compare_preflight_reports(self.document(98, 100, 102), self.document(95, 97, 99), max_regression=.02)
        self.assertTrue(result["regression_check"]["passed"])
        row = result["batches"][0]
        self.assertAlmostEqual(row["relative_change"], -.03)
        self.assertEqual(row["baseline_range"], [98, 102])
        self.assertEqual(row["candidate_range"], [95, 99])
        self.assertEqual(row["signal"], "overlapping_ranges")
        self.assertIsNone(row["minimum_relative_regression"])

    def test_regression_gate_uses_the_best_candidate_and_worst_baseline(self):
        before, after = self.document(100, 105), self.document(87, 90)
        passed = compare_preflight_reports(before, after, max_regression=.10)
        failed = compare_preflight_reports(before, after, max_regression=.09)
        self.assertTrue(passed["regression_check"]["passed"])
        self.assertFalse(failed["regression_check"]["passed"])
        self.assertEqual(failed["regression_check"]["failures"], [failed["batches"][0], failed["loaders"][0]])
        self.assertEqual(failed["batches"][0]["minimum_relative_regression"], .10)

    def test_rejects_invalid_regression_limit(self):
        report = self.document(100, 102)
        for limit in (-.1, 1.01, float("nan")):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "max_regression"):
                compare_preflight_reports(report, report, max_regression=limit)
