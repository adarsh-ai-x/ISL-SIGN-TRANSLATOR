import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, render_template, request

from gesture_features import SignStabilizer
from ml.predict_sign import ISLClassifier
from ml.train_model import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

classifier = ISLClassifier()
stabilizer = SignStabilizer(window_size=4, min_matches=2)

mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

STATE = {
    "sentence": "",
    "history": [],
    "saved_sentences": [],
}

HINDI_MAP = {
    "hello": "नमस्ते",
    "yes": "हाँ",
    "no": "नहीं",
    "good": "अच्छा",
    "peace": "शांति",
    "stop": "रुकें",
    "thankyou": "धन्यवाद",
    "thank you": "धन्यवाद",
    "please": "कृपया",
    "help": "मदद",
}


def translate_to_hindi(text):
    raw = (text or "").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if lowered in HINDI_MAP:
        return HINDI_MAP[lowered]

    words = raw.split()
    out = []
    for w in words:
        clean = w.strip(".,!?").lower()
        out.append(HINDI_MAP.get(clean, w))
    return " ".join(out)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    info = classifier.get_info()
    return jsonify({
        "ok": True,
        "model_loaded": info["model_loaded"],
        "classes": info["classes"],
        "test_accuracy": info["test_accuracy"],
        "total_samples": info["total_samples"],
        "sentence": STATE["sentence"],
        "hindi": translate_to_hindi(STATE["sentence"]),
    })


@app.route("/api/translate", methods=["POST"])
def api_translate():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or STATE["sentence"] or "")
    return jsonify({"ok": True, "text": text, "hindi": translate_to_hindi(text)})


@app.route("/api/train-demo", methods=["POST"])
def api_train_demo():
    try:
        metrics = train_and_evaluate()
        classifier.reload()
        stabilizer.reset()
        return jsonify({"ok": True, "metrics": metrics})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/predict", methods=["POST"])
def api_predict():
    t0 = time.perf_counter()
    threshold = float(request.args.get("threshold", 0.65))
    use_ml = request.args.get("use_ml", "true").lower() != "false"

    raw_bytes = request.get_data()
    if not raw_bytes:
        return jsonify({"ok": False, "error": "Empty frame payload"}), 400

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"ok": False, "error": "Invalid image frame"}), 400

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb)

    hands_payload = []
    prediction = None
    stab = {"stable_label": None, "committed_word": None, "streak": 0}

    if results.multi_hand_landmarks:
        for hand_lm in results.multi_hand_landmarks:
            pts = [[round(p.x, 4), round(p.y, 4)] for p in hand_lm.landmark]
            hands_payload.append({"landmarks": pts})

        primary_pts = hands_payload[0]["landmarks"]
        prediction = classifier.predict(primary_pts, use_ml_if_available=use_ml)
        stab = stabilizer.update(prediction["label"], prediction["confidence"], threshold=threshold)

        if stab["committed_word"]:
            word = stab["committed_word"]
            STATE["sentence"] = f"{STATE['sentence']} {word}".strip()
            entry = {
                "label": word,
                "confidence": prediction["confidence"],
                "mode": prediction["mode"],
                "created_at": datetime.now().strftime("%H:%M:%S"),
            }
            STATE["history"].insert(0, entry)
            STATE["history"] = STATE["history"][:60]
    else:
        stabilizer.note_no_hand()

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify({
        "ok": True,
        "hand_count": len(hands_payload),
        "hands": hands_payload,
        "prediction": prediction,
        "stabilizer": stab,
        "sentence": STATE["sentence"],
        "hindi": translate_to_hindi(STATE["sentence"]),
        "history": STATE["history"],
        "latency_ms": latency_ms,
    })


@app.route("/api/sentence", methods=["GET", "PUT", "POST"])
def api_sentence():
    if request.method == "GET":
        return jsonify({"ok": True, "sentence": STATE["sentence"], "hindi": translate_to_hindi(STATE["sentence"])})

    data = request.get_json(silent=True) or {}
    if "sentence" in data:
        STATE["sentence"] = str(data["sentence"])
    elif "action" in data:
        act = data["action"]
        cur = STATE["sentence"]
        if act == "space":
            STATE["sentence"] = cur + " "
        elif act == "backspace":
            STATE["sentence"] = cur[:-1]
        elif act == "period":
            STATE["sentence"] = cur.rstrip() + "."
        elif act == "clear":
            STATE["sentence"] = ""
            stabilizer.reset()

    return jsonify({"ok": True, "sentence": STATE["sentence"], "hindi": translate_to_hindi(STATE["sentence"])})


@app.route("/api/sentences", methods=["GET", "POST", "DELETE"])
def api_saved_sentences():
    if request.method == "GET":
        return jsonify({"ok": True, "items": STATE["saved_sentences"]})

    if request.method == "DELETE":
        STATE["saved_sentences"].clear()
        return jsonify({"ok": True, "items": []})

    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or data.get("sentence") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "Sentence text cannot be empty"}), 400

    item = {
        "text": text,
        "hindi": translate_to_hindi(text),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    STATE["saved_sentences"].insert(0, item)
    return jsonify({"ok": True, "item": item, "items": STATE["saved_sentences"]})


if __name__ == "__main__":
    print("ISL Major Project Server running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
