import json
from pathlib import Path
import joblib
import numpy as np

from gesture_features import normalize_landmarks, predict_rule_based

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "models" / "isl_mlp_model.joblib"
METRICS_FILE = BASE_DIR / "models" / "metrics.json"


class ISLClassifier:
    def __init__(self, model_path=MODEL_FILE):
        self.model_path = Path(model_path)
        self.bundle = None
        self.reload()

    def reload(self):
        if self.model_path.exists():
            self.bundle = joblib.load(self.model_path)
        else:
            self.bundle = None

    @property
    def is_trained(self):
        return self.bundle is not None and "pipeline" in self.bundle

    def get_info(self):
        metrics = {}
        if METRICS_FILE.exists():
            try:
                metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}

        return {
            "model_loaded": self.is_trained,
            "classes": self.bundle.get("classes", []) if self.bundle else [],
            "test_accuracy": metrics.get("test_accuracy"),
            "total_samples": metrics.get("total_samples", 0),
        }

    def predict(self, landmarks, use_ml_if_available=True):
        if use_ml_if_available and self.is_trained:
            feat = normalize_landmarks(landmarks).reshape(1, -1)
            probs = self.bundle["pipeline"].predict_proba(feat)[0]
            idx = int(np.argmax(probs))
            label = str(self.bundle["classes"][idx])
            conf = float(probs[idx])
            return {"label": label, "confidence": round(conf, 4), "mode": "ml_mlp"}

        label, conf, mode = predict_rule_based(landmarks)
        return {"label": label, "confidence": round(conf, 4), "mode": mode}
