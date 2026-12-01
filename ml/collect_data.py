import argparse
import csv
import json
from pathlib import Path
import numpy as np

from gesture_features import normalize_landmarks

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "isl_landmarks.csv"

DEFAULT_SIGNS = ["Hello", "Yes", "Good", "Peace", "Stop", "ThankYou"]


def _synthetic_base_hand(sign_name):
    """Creates distinct 21-point hand landmark templates for quick offline ML training/testing."""
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [0.50, 0.82]  # wrist

    # Base palm & finger joints
    finger_bases = [
        (1, 2, 3, 4, [0.40, 0.72], [0.33, 0.62], [0.27, 0.53], [0.22, 0.45]),   # thumb
        (5, 6, 7, 8, [0.43, 0.56], [0.42, 0.44], [0.41, 0.34], [0.40, 0.25]),   # index
        (9, 10, 11, 12, [0.50, 0.55], [0.50, 0.42], [0.50, 0.31], [0.50, 0.22]),# middle
        (13, 14, 15, 16, [0.57, 0.57], [0.58, 0.45], [0.59, 0.35], [0.60, 0.27]),# ring
        (17, 18, 19, 20, [0.63, 0.60], [0.65, 0.50], [0.67, 0.41], [0.69, 0.33]),# pinky
    ]

    for mcp, pip, dip, tip, p_mcp, p_pip, p_dip, p_tip in finger_bases:
        pts[mcp] = p_mcp
        pts[pip] = p_pip
        pts[dip] = p_dip
        pts[tip] = p_tip

    key = sign_name.lower()
    if key == "yes":  # folded fist
        for idx, y_val in [(4, 0.58), (8, 0.62), (12, 0.62), (16, 0.63), (20, 0.65)]:
            pts[idx][0] = 0.48
            pts[idx][1] = y_val
    elif key == "good":  # thumbs up
        for idx, y_val in [(8, 0.63), (12, 0.63), (16, 0.64), (20, 0.66)]:
            pts[idx][0] = 0.52
            pts[idx][1] = y_val
        pts[3] = [0.34, 0.52]
        pts[4] = [0.29, 0.36]
    elif key == "peace":  # index + middle up, ring + pinky folded
        for idx, y_val in [(16, 0.64), (20, 0.66)]:
            pts[idx][0] = 0.55
            pts[idx][1] = y_val
        pts[8][0] = 0.37
        pts[12][0] = 0.56
    elif key == "stop":  # fingers close together & raised
        for idx, x_val in [(8, 0.46), (12, 0.50), (16, 0.54), (20, 0.58)]:
            pts[idx][0] = x_val
            pts[idx][1] = 0.24
    elif key == "thankyou":  # tilted hand / palm forward
        pts[:, 0] += 0.05
        pts[4] = [0.36, 0.54]

    return pts


def generate_starter_dataset(samples_per_class=60, seed=42):
    rng = np.random.default_rng(seed)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    header = ["label"] + [f"f{i}" for i in range(42)]
    rows = []
    for sign in DEFAULT_SIGNS:
        base = _synthetic_base_hand(sign)
        for _ in range(samples_per_class):
            noise = rng.normal(0.0, 0.014, size=base.shape).astype(np.float32)
            jitter_scale = rng.uniform(0.88, 1.12)
            wrist = base[0].copy()
            sample_pts = wrist + (base - wrist) * jitter_scale + noise
            feat = normalize_landmarks(sample_pts)
            rows.append([sign] + [round(float(v), 6) for v in feat])

    with open(DATA_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    return {"file": str(DATA_FILE), "total_rows": len(rows), "classes": DEFAULT_SIGNS}


def collect_from_webcam(label, count=40):
    import cv2
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = DATA_FILE.exists()
    collected = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:
        print(f"Recording '{label}' ({count} samples). Press 'q' to quit early.")
        while len(collected) < count:
            ok, frame = cap.read()
            if not ok:
                continue
            flipped = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            if res.multi_hand_landmarks:
                lm = [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]
                feat = normalize_landmarks(lm)
                collected.append([label] + [round(float(v), 6) for v in feat])
                cv2.putText(
                    flipped, f"{label}: {len(collected)}/{count}", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 120), 2
                )
            else:
                cv2.putText(
                    flipped, "Show hand clearly...", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 180, 255), 2
                )

            cv2.imshow("ISL Data Collector", flipped)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    with open(DATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f{i}" for i in range(42)])
        writer.writerows(collected)

    return {"label": label, "saved": len(collected), "file": str(DATA_FILE)}


def main():
    parser = argparse.ArgumentParser(description="Collect or generate ISL landmark dataset")
    parser.add_argument("--mode", choices=["starter", "webcam"], default="starter")
    parser.add_argument("--label", default="Hello", help="Sign label when --mode webcam")
    parser.add_argument("--count", type=int, default=60, help="Samples per class or webcam capture")
    args = parser.parse_args()

    if args.mode == "starter":
        info = generate_starter_dataset(samples_per_class=args.count)
    else:
        info = collect_from_webcam(label=args.label, count=args.count)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
