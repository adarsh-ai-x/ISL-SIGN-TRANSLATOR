import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp

from gesture_features import normalize_landmarks

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "isl_landmarks.csv"
DEFAULT_CLASSES = ["Hello", "Yes", "Good", "Peace", "Stop"]


def collect_signs(labels, samples_per_sign=35):
    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = DATA_FILE.exists()
    all_rows = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:
        for label in labels:
            print(f"\n>>> Get ready for '{label}' ({samples_per_sign} samples). Starting in 2 seconds...")
            time.sleep(2.0)
            count = 0

            while count < samples_per_sign:
                ok, frame = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                display = frame.copy()
                if res.multi_hand_landmarks:
                    lm = [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]
                    feat = normalize_landmarks(lm)
                    all_rows.append([label] + [round(float(v), 6) for v in feat])
                    count += 1
                    cv2.putText(
                        display, f"Sign: {label} [{count}/{samples_per_sign}]",
                        (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (52, 211, 153), 2
                    )
                else:
                    cv2.putText(
                        display, f"Show '{label}' clearly...",
                        (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (251, 191, 36), 2
                    )

                cv2.imshow("Collect Real ISL Data (Press Q to abort)", display)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    raise RuntimeError("Collection aborted by user.")

    cap.release()
    cv2.destroyAllWindows()

    with open(DATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f{i}" for i in range(42)])
        writer.writerows(all_rows)

    return {"saved_rows": len(all_rows), "labels": labels, "file": str(DATA_FILE)}


def main():
    parser = argparse.ArgumentParser(description="Collect real webcam hand landmark samples")
    parser.add_argument("--labels", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--count", type=int, default=35)
    args = parser.parse_args()
    res = collect_signs(args.labels, args.count)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
