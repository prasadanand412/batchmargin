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
    def document(self, rate):
        trial = {"samples_per_second": rate, "status": "ok"}
        return {
            "schema_version": 1, "command": "preflight", "ok": True,
            "report": {
                "benchmark_context": {
                    "workload_id": "same-model-v1", "precision": "fp32", "sample_shape": [16],
                    "settings": {"repeats": 1},
                },
                "recommended_batch": 16,
                "throughput": {"batches": [{"batch_size": 16, "trials": [trial]}]},
                "loader": {"configurations": [{
                    "config": {"num_workers": 0, "pin_memory": False}, "trials": [{"throughput": trial}],
                }]},
            },
        }

    def test_comparison_matches_workload_and_loader_batch(self):
        before, after = self.document(100), self.document(125)
        after["report"]["benchmark_context"]["gpu"] = "Another GPU"
        result = compare_preflight_reports(before, after)
        self.assertEqual(result["batches"][0]["relative_change"], .25)
        self.assertEqual(result["loaders"][0]["relative_change"], .25)
        after["report"]["recommended_batch"] = 32
        self.assertEqual(compare_preflight_reports(before, after)["loaders"], [])

    def test_rejects_different_precision_and_excludes_failed_trials(self):
        before = self.document(100)
        after = deepcopy(before)
        after["report"]["benchmark_context"]["precision"] = "bf16"
        with self.assertRaisesRegex(ValueError, "precision"):
            compare_preflight_reports(before, after)
        before["report"]["throughput"]["batches"][0]["trials"][0]["status"] = "oom"
        with self.assertRaisesRegex(ValueError, "no matching"):
            compare_preflight_reports(before, before)
