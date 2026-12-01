import csv
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "isl_landmarks.csv"
MODEL_FILE = BASE_DIR / "models" / "isl_mlp_model.joblib"
METRICS_FILE = BASE_DIR / "models" / "metrics.json"


def load_dataset(csv_path=DATA_FILE):
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Run ml.collect_data first.")

    X, y = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        feat_cols = [f"f{i}" for i in range(42)]
        for row in reader:
            lbl = (row.get("label") or "").strip()
            if not lbl:
                continue
            vals = [float(row[c]) for c in feat_cols]
            X.append(vals)
            y.append(lbl)

    if len(X) < 12 or len(set(y)) < 2:
        raise ValueError("Need at least 12 samples across at least 2 classes to train.")

    return np.asarray(X, dtype=np.float32), np.asarray(y)


def train_and_evaluate(csv_path=DATA_FILE, test_size=0.25, random_state=42):
    X, y = load_dataset(csv_path)
    classes = sorted(list(set(y.tolist())))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=400,
            random_state=random_state,
        )),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds, labels=classes).tolist()
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "classes": classes,
        "feature_dim": 42,
    }, MODEL_FILE)

    metrics = {
        "model_type": "StandardScaler + MLPClassifier (128, 64)",
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classes": classes,
        "test_accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    metrics = train_and_evaluate()
    print(f"Model saved -> {MODEL_FILE}")
    print(f"Test Accuracy: {metrics['test_accuracy'] * 100:.2f}% across {len(metrics['classes'])} classes")
    print(f"Metrics saved -> {METRICS_FILE}")


if __name__ == "__main__":
    main()
