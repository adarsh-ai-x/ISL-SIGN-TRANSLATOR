import math
import numpy as np

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def normalize_landmarks(landmarks):
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 21:
        raise ValueError(f"Expected at least 21 landmark points, got shape {pts.shape}")

    xy = pts[:21, :2].copy()
    wrist = xy[0].copy()
    centered = xy - wrist

    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-5:
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-5:
        scale = 1.0

    normed = centered / scale
    return normed.flatten().astype(np.float32)


def _dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def predict_rule_based(landmarks):
    """
    Practical rule-based hand shape detector for Open Palm, Fist, Thumbs Up, and V/Peace.
    Returns (label, confidence, mode).
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 21:
        return ("Unknown", 0.0, "rule_baseline")

    xy = pts[:21, :2]
    wrist = xy[0]
    palm_size = max(_dist(wrist, xy[9]), 1e-4)

    # Compare tip-to-wrist distance vs PIP-to-wrist distance
    index_up = _dist(wrist, xy[8]) > _dist(wrist, xy[6]) * 1.03
    middle_up = _dist(wrist, xy[12]) > _dist(wrist, xy[10]) * 1.03
    ring_up = _dist(wrist, xy[16]) > _dist(wrist, xy[14]) * 1.03
    pinky_up = _dist(wrist, xy[20]) > _dist(wrist, xy[18]) * 1.03

    up_fingers = [index_up, middle_up, ring_up, pinky_up]
    up_count = sum(up_fingers)

    # Thumb is extended if tip (4) is clearly away from index MCP (5) or middle MCP (9)
    thumb_away = (_dist(xy[4], xy[5]) / palm_size > 0.42) or (_dist(xy[4], xy[9]) / palm_size > 0.52)
    thumb_up_vertical = (xy[4][1] < xy[2][1] - 0.03 * palm_size)

    # 1. Open Palm -> Hello
    if up_count >= 3 and thumb_away:
        return ("Hello", 0.88, "rule_baseline")

    # 2. Thumbs Up -> Good (other 4 fingers curled)
    if up_count <= 1 and thumb_away and thumb_up_vertical:
        return ("Good", 0.86, "rule_baseline")

    # 3. V / Peace -> Peace (index & middle extended, ring & pinky folded)
    if index_up and middle_up and not ring_up and not pinky_up:
        return ("Peace", 0.85, "rule_baseline")

    # 4. Closed Fist -> Yes (fingers curled toward palm)
    if up_count == 0 and not thumb_up_vertical:
        return ("Yes", 0.85, "rule_baseline")

    # Soft fallback if hand is clearly present
    if up_count >= 2:
        return ("Hello", 0.72, "rule_baseline")
    return ("Yes", 0.72, "rule_baseline")


class SignStabilizer:
    def __init__(self, window_size=4, min_matches=2):
        self.window_size = max(1, int(window_size))
        self.min_matches = max(1, int(min_matches))
        self.history = []
        self.last_committed = None
        self.miss_count = 0

    def reset(self):
        self.history.clear()
        self.last_committed = None
        self.miss_count = 0

    def note_no_hand(self):
        self.miss_count += 1
        # Allow signing the same word again after briefly lowering/moving hand
        if self.miss_count >= 3:
            self.last_committed = None
            self.history.clear()

    def update(self, label, confidence, threshold=0.65):
        self.miss_count = 0
        if not label or label in ("Unknown", "Uncertain") or confidence < threshold:
            self.history.clear()
            return {"stable_label": None, "committed_word": None, "streak": 0}

        self.history.append(label)
        if len(self.history) > self.window_size:
            self.history.pop(0)

        streak = sum(1 for item in self.history if item == label)
        if streak >= self.min_matches:
            committed = None
            if label != self.last_committed:
                committed = label
                self.last_committed = label
            return {"stable_label": label, "committed_word": committed, "streak": streak}

        return {"stable_label": None, "committed_word": None, "streak": streak}
