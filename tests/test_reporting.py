import unittest

from batchmargin import render_preflight_markdown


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
