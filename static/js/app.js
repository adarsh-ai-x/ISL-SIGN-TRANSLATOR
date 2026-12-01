"use strict";
const $ = (id) => document.getElementById(id);
const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]
];

const state = { stream: null, running: false, timer: null, inFlight: false, tab: "signs", history: [], saved: [] };
const grab = document.createElement("canvas");
grab.width = 320;
grab.height = 240;
const grabCtx = grab.getContext("2d");

function toast(msg, ms = 2600) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const d = await res.json();
    const pill = $("pillModel");
    if (d.model_loaded) {
      pill.className = "pill on";
      pill.textContent = `ML Model ✓ (${d.classes.length} classes)`;
    } else {
      pill.className = "pill off";
      pill.textContent = "ML Model ✗ (Rule active)";
    }
    $("mAcc").textContent = d.test_accuracy != null ? `${Math.round(d.test_accuracy * 100)}%` : "–";
    if (typeof d.sentence === "string" && document.activeElement !== $("sentence")) {
      $("sentence").value = d.sentence;
      updateHindi();
    }
  } catch (_) {}
}

async function trainModelNow() {
  const btn = $("btnTrainNow");
  btn.disabled = true;
  btn.textContent = "Training...";
  try {
    const res = await fetch("/api/train-demo", { method: "POST" });
    const d = await res.json();
    if (!res.ok || !d.ok) throw new Error(d.error || "Training failed");
    toast(`Trained! Test Accuracy: ${(d.metrics.test_accuracy * 100).toFixed(1)}%`);
    await refreshStatus();
  } catch (err) {
    toast(`Train error: ${err.message}`, 4500);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Train ML Model";
  }
}

async function startCamera() {
  if (state.running) return;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (err) {
    toast("Camera access denied or unavailable.");
    return;
  }
  const v = $("video");
  v.srcObject = state.stream;
  await v.play().catch(() => {});
  const o = $("overlay");
  o.width = v.videoWidth || 640;
  o.height = v.videoHeight || 480;
  $("placeholder").classList.add("hidden");
  state.running = true;
  $("btnStart").disabled = true;
  $("btnStop").disabled = false;
  $("pillCam").className = "pill on";
  $("pillCam").textContent = "Camera on";
  tick();
}

function stopCamera() {
  state.running = false;
  clearTimeout(state.timer);
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = null;
  $("video").srcObject = null;
  $("overlay").getContext("2d").clearRect(0, 0, $("overlay").width, $("overlay").height);
  $("placeholder").classList.remove("hidden");
  $("btnStart").disabled = false;
  $("btnStop").disabled = true;
  $("pillCam").className = "pill off";
  $("pillCam").textContent = "Camera off";
  $("bigSign").textContent = "–";
  $("confFill").style.width = "0%";
  $("confText").textContent = "0%";
  $("badgeMode").textContent = "—";
  $("hint").textContent = "Camera stopped.";
}

function tick() {
  if (!state.running) return;
  const interval = 1000 / Number($("fps").value || 12);
  const t0 = performance.now();
  sendFrame().finally(() => {
    if (state.running) state.timer = setTimeout(tick, Math.max(20, interval - (performance.now() - t0)));
  });
}

async function sendFrame() {
  const v = $("video");
  if (state.inFlight || v.readyState < 2) return;
  state.inFlight = true;
  try {
    grabCtx.drawImage(v, 0, 0, grab.width, grab.height);
    const blob = await new Promise((r) => grab.toBlob(r, "image/jpeg", 0.72));
    const thr = Number($("thr").value) / 100;
    const useMl = $("modeSelect").value;
    const res = await fetch(`/api/predict?threshold=${thr}&use_ml=${useMl}`, {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: blob,
    });
    const d = await res.json();
    if (!d.ok) return;

    drawLandmarks(d.hands || []);
    $("mHands").textContent = d.hand_count ?? 0;
    $("mLat").textContent = `${d.latency_ms ?? 0} ms`;

    if (d.prediction) {
      const pct = Math.round((d.prediction.confidence || 0) * 100);
      $("bigSign").textContent = d.prediction.label;
      $("confFill").style.width = `${pct}%`;
      $("confFill").style.background = pct >= Number($("thr").value) ? "var(--ok)" : "var(--warn)";
      $("confText").textContent = `${pct}%`;
      $("badgeMode").textContent = d.prediction.mode;
      $("hint").textContent = d.stabilizer?.committed_word
        ? `Added "${d.stabilizer.committed_word}" to sentence.`
        : `Hold steady (${d.stabilizer?.streak || 0}/2)...`;
    } else {
      $("bigSign").textContent = "–";
      $("confFill").style.width = "0%";
      $("confText").textContent = "0%";
      $("badgeMode").textContent = "—";
      $("hint").textContent = "Show your hand clearly in front of camera.";
    }

    if (typeof d.sentence === "string" && document.activeElement !== $("sentence")) {
      $("sentence").value = d.sentence;
      updateHindi();
    }
    if (Array.isArray(d.history)) {
      state.history = d.history;
      if (state.tab === "signs") renderList();
    }
  } catch (_) {
  } finally {
    state.inFlight = false;
  }
}

function drawLandmarks(hands) {
  const o = $("overlay"), c = o.getContext("2d");
  c.clearRect(0, 0, o.width, o.height);
  if (!$("showLm").checked) return;
  hands.forEach((h) => {
    // Video element is visually mirrored via CSS scaleX(-1), so mirror x for canvas overlay
    const pts = (h.landmarks || []).map(([x, y]) => [(1 - x) * o.width, y * o.height]);
    c.strokeStyle = "#34d399";
    c.lineWidth = 2.5;
    CONNECTIONS.forEach(([a, b]) => {
      if (pts[a] && pts[b]) {
        c.beginPath(); c.moveTo(...pts[a]); c.lineTo(...pts[b]); c.stroke();
      }
    });
    c.fillStyle = "#fb923c";
    pts.forEach(([x, y]) => {
      c.beginPath(); c.arc(x, y, 4, 0, Math.PI * 2); c.fill();
    });
  });
}

function updateHindi() {
  const box = $("hindiBox");
  const txt = $("sentence").value.trim();
  if ($("lang").value !== "hi" || !txt) {
    box.classList.add("hidden");
    return;
  }
  fetch("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: $("sentence").value }),
  })
    .then((r) => r.json())
    .then((d) => {
      if (d.hindi) {
        box.textContent = d.hindi;
        box.classList.remove("hidden");
      }
    })
    .catch(() => {});
}

async function sentenceAction(action) {
  const res = await fetch("/api/sentence", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  const d = await res.json();
  $("sentence").value = d.sentence || "";
  updateHindi();
}

function speakSentence() {
  const txt = ($("lang").value === "hi" && !$("hindiBox").classList.contains("hidden")
    ? $("hindiBox").textContent
    : $("sentence").value).trim();
  if (!txt) return toast("Sentence is empty.");
  if (!("speechSynthesis" in window)) return toast("Speech not supported.");
  const u = new SpeechSynthesisUtterance(txt);
  u.lang = $("lang").value === "hi" ? "hi-IN" : "en-IN";
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(u);
}

async function saveSentence() {
  const text = $("sentence").value.trim();
  if (!text) return toast("Nothing to save.");
  const res = await fetch("/api/sentences", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const d = await res.json();
  if (d.ok) {
    state.saved = d.items || [];
    toast("Sentence saved!");
    if (state.tab === "saved") renderList();
  }
}

function renderList() {
  const ul = $("histList");
  const items = state.tab === "signs" ? state.history : state.saved;
  if (!items || !items.length) {
    ul.innerHTML = `<li class="empty">${state.tab === "signs" ? "No signs recognised yet." : "No saved sentences yet."}</li>`;
    return;
  }
  ul.innerHTML = items.slice(0, 30).map((it) => {
    if (state.tab === "signs") {
      return `<li><span><b>${it.label}</b> <small>(${it.mode}, ${Math.round((it.confidence || 0) * 100)}%)</small></span><span>${it.created_at || ""}</span></li>`;
    }
    return `<li><span>${it.text}</span><span>${(it.created_at || "").slice(11)}</span></li>`;
  }).join("");
}

$("btnTrainNow").onclick = trainModelNow;
$("btnStart").onclick = startCamera;
$("btnStop").onclick = stopCamera;
$("btnSpeak").onclick = speakSentence;
$("btnSpace").onclick = () => sentenceAction("space");
$("btnBack").onclick = () => sentenceAction("backspace");
$("btnPeriod").onclick = () => sentenceAction("period");
$("btnClear").onclick = () => sentenceAction("clear");
$("btnSave").onclick = saveSentence;
$("thr").oninput = () => { $("thrVal").textContent = `${$("thr").value}%`; };
$("lang").onchange = updateHindi;

document.querySelectorAll(".tab").forEach((t) => {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    state.tab = t.dataset.tab;
    renderList();
  };
});

refreshStatus();
renderList();
