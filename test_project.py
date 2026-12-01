import tempfile
import unittest
from pathlib import Path
import numpy as np

from gesture_features import SignStabilizer, normalize_landmarks, predict_rule_based
from ml.collect_data import generate_starter_dataset
from ml.predict_sign import ISLClassifier
from ml.train_model import train_and_evaluate


class TestISLProject(unittest.TestCase):
    def _sample_hand(self):
        pts = np.zeros((21, 2), dtype=np.float32)
        pts[0] = [0.5, 0.8]
        pts[9] = [0.5, 0.5]
        for i in range(1, 21):
            pts[i] = [0.3 + (i % 5) * 0.08, 0.75 - (i // 4) * 0.09]
        return pts

    def test_normalization_invariance(self):
        base = self._sample_hand()
        f1 = normalize_landmarks(base)
        shifted = base + np.array([0.2, -0.15], dtype=np.float32)
        f2 = normalize_landmarks(shifted)
        self.assertEqual(f1.shape, (42,))
        np.testing.assert_allclose(f1, f2, atol=1e-5)

    def test_stabilizer_commits_once_per_streak(self):
        stab = SignStabilizer(window_size=4, min_matches=3)
        self.assertIsNone(stab.update("Hello", 0.9, 0.65)["committed_word"])
        self.assertIsNone(stab.update("Hello", 0.9, 0.65)["committed_word"])
        r3 = stab.update("Hello", 0.9, 0.65)
        self.assertEqual(r3["committed_word"], "Hello")
        r4 = stab.update("Hello", 0.9, 0.65)
        self.assertIsNone(r4["committed_word"])

    def test_rule_based_fallback(self):
        pts = self._sample_hand()
        label, conf, mode = predict_rule_based(pts)
        self.assertIsInstance(label, str)
        self.assertGreaterEqual(conf, 0.0)
        self.assertEqual(mode, "rule_baseline")

    def test_train_and_predict_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_file = tmp_path / "sample.csv"
            model_file = tmp_path / "model.joblib"

            # Generate small synthetic CSV
            import csv
            with open(csv_file, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["label"] + [f"f{i}" for i in range(42)])
                for lbl in ["Hello", "Yes"]:
                    for k in range(12):
                        vec = normalize_landmarks(self._sample_hand() + (0.05 if lbl == "Yes" else 0.0) + k * 0.001)
                        w.writerow([lbl] + vec.tolist())

            # Patch paths temporarily
            import ml.train_model as tm
            orig_model = tm.MODEL_FILE
            orig_metrics = tm.METRICS_FILE
            tm.MODEL_FILE = model_file
            tm.METRICS_FILE = tmp_path / "metrics.json"
            try:
                metrics = train_and_evaluate(csv_path=csv_file)
                self.assertGreaterEqual(metrics["test_accuracy"], 0.5)
                clf = ISLClassifier(model_path=model_file)
                self.assertTrue(clf.is_trained)
                pred = clf.predict(self._sample_hand())
                self.assertIn(pred["label"], ["Hello", "Yes"])
            finally:
                tm.MODEL_FILE = orig_model
                tm.METRICS_FILE = orig_metrics


if __name__ == "__main__":
    unittest.main()
