"""Synthetic report fixtures only; these values are not benchmark measurements."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from qwen_prompt_inputs import label_distributions
from summarize import summarize


class SummaryTests(unittest.TestCase):
    def fixture(self, directory, samples=2, repeats=1):
        manifest = {"backend": "synthetic_test_fixture", "shape": {"batch": 1, "input": 4, "output": 2, "group": 2}}
        (directory / "benchmark_manifest.json").write_text(json.dumps(manifest))
        unsafe = samples // 2
        (directory / "guard_metrics.json").write_text(json.dumps({"false_safe": unsafe, "actual_unsafe": unsafe,
            "false_fallback": 0, "actual_safe": samples - unsafe, "accepted": samples}))
        rows = []
        for sample in range(samples):
            for mode, latency in (("fp32", 30), ("static_bf16", 10), ("static_a8", 5), ("adaptive", 20), ("guard_disabled", 8)):
                row = {"sample": sample, "mode": mode, "total_us": latency * (sample + 1),
                    "selected": "w4_bf16", "cache_hit": 0, "cache_miss": 0, "invalidations": 0, "fallback": 0,
                    "resident_bytes": 1000, "peak_resident_bytes": 2000, "weight_bytes": 16,
                    "weight_capacity_bytes": 16, "metadata_bytes": 32, "regime": ("normal", "outliers")[sample % 2],
                    "actual_a8_safe": int(sample % 2 == 0), "guard_accept": 1}
                for metric in ("preparation_us", "kernel_us", "inspector_us", "validity_us", "decision_us", "dispatch_us", "error_w4", "error_fp32"):
                    row[metric] = 0
                rows.extend(dict(row, repeat=repeat) for repeat in range(repeats))
        path = directory / "benchmark.csv"
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_paired_report_writes_json_and_markdown_without_changing_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            csv_path = self.fixture(directory)
            original = csv_path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(csv_path)
            result = json.loads((directory / "summary.json").read_text())
            self.assertEqual(result["modes"]["static_bf16"]["mean_us"], 15)
            self.assertEqual(result["modes"]["adaptive"]["mean_us"], 30)
            self.assertEqual(result["adaptive_speedup_vs_static_bf16_paired_bootstrap_95_interval"], [.5, .5])
            markdown = (directory / "summary.md").read_text()
            self.assertIn("95% interval", markdown)
            self.assertIn("**0.500 to 0.500**", markdown)
            self.assertIn("| static_bf16 |", markdown)
            self.assertIn("| adaptive |", markdown)
            self.assertEqual(csv_path.read_bytes(), original)

    def test_single_input_reports_absent_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            csv_path = self.fixture(directory, samples=1)
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(csv_path)
            result = json.loads((directory / "summary.json").read_text())
            self.assertIsNone(result["adaptive_speedup_vs_static_bf16_paired_bootstrap_95_interval"])
            self.assertNotIn("95% interval", (directory / "summary.md").read_text())

    def test_report_strata_count_guard_errors_once_per_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            csv_path = self.fixture(directory, repeats=3)
            (directory / "calibration.csv").write_text("regime\nnormal\nnormal\nshifted\n")
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(csv_path)
            summary = json.loads((directory / "summary.json").read_text())
            groups = summary["strata"]["Synthetic distribution"]
            self.assertEqual(groups["normal"]["calibration_windows"], 2)
            self.assertEqual(groups["outliers"]["false_safe"], 1)
            self.assertEqual(groups["outliers"]["actual_unsafe"], 1)
            self.assertEqual(groups["outliers"]["adaptive_calls"], 3)
            self.assertEqual(groups["shifted"]["evaluation_windows"], 0)
            self.assertIsNone(groups["shifted"]["mean_adaptive_error_w4"])

    def test_distribution_labels_use_calibration_only(self):
        calibration = [{"rms": value, "peak_to_rms": value} for value in range(1, 11)]
        evaluation = [{"rms": 9, "peak_to_rms": 9}, {"rms": 11, "peak_to_rms": 4},
                      {"rms": 2, "peak_to_rms": 3}, {"rms": 5, "peak_to_rms": 5}]
        splits = {"calibration": {"windows": calibration}, "evaluation": {"windows": evaluation}}
        cutoffs = label_distributions(splits)
        self.assertEqual([window["distribution"] for window in evaluation],
                         ["outlier-dominated", "high-scale", "low-scale", "typical"])
        evaluation[0]["rms"] = 1e6
        self.assertEqual(label_distributions(splits), cutoffs)


if __name__ == "__main__":
    unittest.main()
