"""Standard-library checks for the bundled synthetic data and saved run artifacts."""
import csv
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_pipeline_telemetry.csv"
PREDICTIONS_PATH = ROOT / "outputs" / "test_predictions.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.json"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class SyntheticDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_csv(DATA_PATH)

    def test_rows_are_chronological_one_minute_samples(self):
        self.assertEqual(len(self.rows), 1440)
        timestamps = [datetime.fromisoformat(row["timestamp"]) for row in self.rows]
        self.assertEqual(timestamps[0], datetime(2026, 10, 1))
        self.assertEqual(timestamps[-1], datetime(2026, 10, 1, 23, 59))
        self.assertTrue(
            all(later - earlier == timedelta(minutes=1)
                for earlier, later in zip(timestamps, timestamps[1:]))
        )

    def test_labels_and_sensor_are_explicit(self):
        self.assertEqual({row["leak_label"] for row in self.rows}, {"0", "1"})
        self.assertEqual({row["sensor_id"] for row in self.rows}, {"SENSOR_A"})


class SavedRunArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions = read_csv(PREDICTIONS_PATH)
        with METRICS_PATH.open(encoding="utf-8") as file:
            cls.metrics = json.load(file)

    def test_predictions_are_chronological_and_match_metrics_row_counts(self):
        self.assertEqual(len(self.predictions), self.metrics["test_rows_chronological"])
        timestamps = [datetime.fromisoformat(row["timestamp"]) for row in self.predictions]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(len(self.predictions) + self.metrics["train_rows_chronological"],
                         self.metrics["rows_total"])

    def test_split_uses_exact_integer_70_percent_boundary(self):
        self.assertEqual(self.metrics["train_rows_chronological"], 1008)
        self.assertEqual(self.metrics["test_rows_chronological"], 432)
        self.assertEqual(self.metrics["test_start"], "2026-10-01T16:48:00")
        self.assertEqual(self.predictions[0]["timestamp"], "2026-10-01 16:48:00")

    def test_metrics_record_runtime_and_dependency_versions(self):
        versions = self.metrics["package_versions"]
        self.assertTrue(versions["python"])
        for package in ("numpy", "pandas", "matplotlib", "scikit_learn"):
            self.assertTrue(versions[package])

    def test_saved_metrics_match_confusion_matrix_and_predictions(self):
        matrix = [[0, 0], [0, 0]]
        for row in self.predictions:
            matrix[int(row["actual_leak"])][int(row["predicted_leak"])] += 1

        self.assertEqual(matrix, self.metrics["confusion_matrix"])
        true_negative, false_positive = matrix[0]
        false_negative, true_positive = matrix[1]
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / (true_positive + false_negative)
        accuracy = (true_negative + true_positive) / len(self.predictions)
        f1 = 2 * precision * recall / (precision + recall)
        self.assertAlmostEqual(self.metrics["accuracy"], accuracy)
        self.assertAlmostEqual(self.metrics["precision"], precision)
        self.assertAlmostEqual(self.metrics["recall"], recall)
        self.assertAlmostEqual(self.metrics["f1_score"], f1)


if __name__ == "__main__":
    unittest.main()
