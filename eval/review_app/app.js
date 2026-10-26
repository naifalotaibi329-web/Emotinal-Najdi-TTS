// Task 3.1 native check app: review marker sentences, record the kit, label the blind clips.
// Every action is saved by server.py right away; reloading the page restores the state.

const $ = (sel, el = document) => el.querySelector(sel);
const CONTROLS = new Set(["THETA", "DHAL", "JIM"]);
let data, tab = "review";
const current = { review: 0, record: 0, listen: 0, heldout: 0 };

async function api(path, body, raw) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: raw ? { "Content-Type": "audio/wav" } : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : raw ? body : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 1600);
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k);
  return e;
}

// ---------- 1. Review ----------
function renderReview() {
  $("#legend").replaceChildren(...Object.entries(data.features).map(([k, v]) =>
    el("span", { class: CONTROLS.has(k) ? "ctl" : "" }, v)));
  $("#sentences").replaceChildren(...data.sentences.map((s, i) => {
    const r = data.review[s.id] || {};
    const words = s.words.map(w => {
      const span = el("span", { class: "w" + (w.features.length ? " m" : "") +
        (w.features.length && w.features.every(f => CONTROLS.has(f)) ? " ctl" : "") }, w.w);
      if (w.features.length) span.title = w.features.map(f => data.features[f]).join(", ");
      return span;
    });
    const ar = el("div", { class: "ar" });
    words.forEach((w, k) => { if (k) ar.append(" "); ar.append(w); });
    const feats = [...new Set(s.words.flatMap(w => w.features))].map(f => data.features[f]).join(" · ");
    const comment = el("textarea", { placeholder: "كيف تقولها أنت؟ (how would you say it?)", dir: "rtl" });
    comment.value = r.comment || "";
    comment.hidden = r.verdict !== "fix";
    comment.addEventListener("input", () => {
      clearTimeout(comment.timer);
      comment.timer = setTimeout(() => saveReview(s.id, "fix", comment.value), 500);
    });
    const ok = el("button", { class: "btn" + (r.verdict === "ok" ? " on-ok" : ""), onclick: () => verdict(i, "ok") }, "✓ Natural");
    const fix = el("button", { class: "btn" + (r.verdict === "fix" ? " on-fix" : ""), onclick: () => verdict(i, "fix") }, "✎ Needs a fix");
    return el("li", { class: "card" + (r.verdict ? ` done-${r.verdict}` : ""), id: `s-${i}`, onclick: () => setCurrent("review", i, false) },
      el("div", { class: "meta" }, el("span", {}, s.id), el("span", {}, `${i + 1} / ${data.sentences.length}`)),
      ar, el("div", { class: "feat" }, feats), el("div", { class: "row" }, ok, fix), comment);
  }));
}

async function saveReview(id, v, comment = "") {
  const prev = data.review[id] || {};
  data.review[id] = { verdict: v, comment: v === "fix" ? comment : "" };
  if (prev.verdict === v && prev.comment === data.review[id].comment) return;
  await api("/api/review", { id, verdict: v, comment: data.review[id].comment });
  updateCounts();
}

async function verdict(i, v) {
  const s = data.sentences[i];
  const card = $(`#s-${i}`), ta = $("textarea", card);
  await saveReview(s.id, v, v === "fix" ? ta.value : "");
  card.className = `card done-${v}` + (current.review === i ? " current" : "");
  const [ok, fix] = card.querySelectorAll(".row .btn");
  ok.className = "btn" + (v === "ok" ? " on-ok" : "");
  fix.className = "btn" + (v === "fix" ? " on-fix" : "");
  ta.hidden = v !== "fix";
  if (v === "fix") ta.focus();
  else setCurrent("review", Math.min(i + 1, data.sentences.length - 1));
  toast(v === "ok" ? "Saved: natural" : "Saved: needs a fix");
}

// ---------- 2. Record ----------
let stream, recorder, recordingKey;

async function getMic() {
  if (stream && stream.active) return stream;
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    throw Object.assign(new Error("this browser cannot record; use Chrome"), { name: "Unsupported" });
  }
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  $("#mic-status").textContent = "Microphone: ready";
  return stream;
}

function micHelp(err) {
  if (err.name === "NotAllowedError" || err.name === "SecurityError") {
    return "Microphone blocked. In Chrome: click the icon left of the address, set Microphone to Allow, reload. " +
      "On the Mac also check System Settings → Privacy & Security → Microphone → Google Chrome is on " +
      "(then quit and reopen Chrome).";
  }
  if (err.name === "NotFoundError") return "No microphone found. Plug one in or pick one in System Settings → Sound → Input.";
  if (err.name === "NotReadableError") return "The microphone is busy in another app (Zoom, Teams…). Close it and try again.";
  return `${err.name || "Error"}: ${err.message}`;
}

function setStatus(take, text, cls = "") {
  const st = $(".status", take);
  st.textContent = text;
  st.className = "status" + (cls ? ` ${cls}` : "");
}

// live input level while recording, so a silent microphone is obvious
function meter(take) {
  const ctx = new AudioContext(), an = ctx.createAnalyser();
  ctx.createMediaStreamSource(stream).connect(an);
  const buf = new Float32Array(an.fftSize);
  let peak = 0;
  const tick = setInterval(() => {
    an.getFloatTimeDomainData(buf);
    const lvl = Math.sqrt(buf.reduce((a, v) => a + v * v, 0) / buf.length);
    peak = Math.max(peak, lvl);
    const bars = Math.min(10, Math.round(lvl * 60));
    setStatus(take, "recording  " + "▮".repeat(bars) + "▯".repeat(10 - bars), "rec-live");
  }, 120);
  return () => { clearInterval(tick); ctx.close(); return peak; };
}

// decoded audio -> 16 kHz mono 16-bit WAV (what the scorer reads)
async function toWav16k(blob) {
  const ctx = new AudioContext();
  const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
  ctx.close();
  const frames = Math.ceil(buf.duration * 16000);
  const off = new OfflineAudioContext(1, frames, 16000);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const pcm = (await off.startRendering()).getChannelData(0);
  const out = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const str = (o, s) => [...s].forEach((c, k) => out.setUint8(o + k, c.charCodeAt(0)));
  str(0, "RIFF"); out.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, 16000, true); out.setUint32(28, 32000, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  str(36, "data"); out.setUint32(40, pcm.length * 2, true);
  pcm.forEach((v, k) => out.setInt16(44 + k * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true));
  return { wav: new Blob([out], { type: "audio/wav" }), seconds: buf.duration };
}

async function toggleRecord(key, btn) {
  if (recorder && recorder.state === "recording") {
    const same = recordingKey === key;
    recorder.stop();
    if (same) return;
  }
  const take = btn.closest(".take");
  try {
    await getMic();
  } catch (err) {
    console.error(err);
    setStatus(take, micHelp(err), "err");
    $("#mic-status").textContent = "Microphone: " + micHelp(err);
    return;
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recordingKey = key;
  const stopMeter = meter(take);
  recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
  recorder.onstop = async () => {
    const peak = stopMeter();
    btn.classList.remove("recording");
    btn.textContent = "● Re-record";
    try {
      setStatus(take, "saving…");
      if (!chunks.length) throw new Error("the browser returned no audio");
      const { wav, seconds } = await toWav16k(new Blob(chunks, { type: recorder.mimeType }));
      if (seconds < 0.8) { setStatus(take, "Too short, record again", "err"); return; }
      if (peak < 0.003) { setStatus(take, "Silent: the microphone gave no sound. Check the input device.", "err"); return; }
      await api(`/api/record/${key}`, wav, true);
      if (!data.recorded.includes(key)) data.recorded.push(key);
      $("audio", take).src = `/native/${key}.wav?t=${Date.now()}`;
      $("audio", take).hidden = false;
      setStatus(take, `saved · ${seconds.toFixed(1)} s`, "ok");
      updateCounts();
      toast(`Saved ${key}.wav`);
    } catch (err) {
      console.error(err);
      setStatus(take, `Not saved: ${err.message}. Is server.py still running?`, "err");
    }
  };
  recorder.start(250);  // timeslice: data arrives in chunks, not only at stop
  btn.classList.add("recording");
  btn.textContent = "■ Stop";
}

function renderRecord() {
  const byId = Object.fromEntries(data.sentences.map(s => [s.id, s]));
  $("#kit").replaceChildren(...data.kit.map((id, i) => {
    const s = byId[id];
    if (!s) return el("li", { class: "card" }, `${id}: not in the marker set (rebuild the kit)`);
    const takes = ["najdi", "msa"].map(style => {
      const key = `${id}_${style}`, has = data.recorded.includes(key);
      const audio = el("audio", { controls: "", preload: "none" });
      if (has) audio.src = `/native/${key}.wav`; else audio.hidden = true;
      const btn = el("button", { class: "btn rec", onclick: e => toggleRecord(key, e.currentTarget) }, has ? "● Re-record" : "● Record");
      return el("div", { class: "take" }, el("span", { class: "lbl" }, style === "najdi" ? "Najdi" : "MSA"),
        el("div", { class: "ctrls" }, btn, audio, el("span", { class: "status" + (has ? " ok" : "") }, has ? "saved" : "")));
    });
    const ar = el("div", { class: "ar" });
    s.words.forEach((w, k) => {
      if (k) ar.append(" ");
      ar.append(el("span", { class: "w" + (w.features.length ? " m" : "") +
        (w.features.length && w.features.every(f => CONTROLS.has(f)) ? " ctl" : "") }, w.w));
    });
    return el("li", { class: "card", id: `k-${i}`, onclick: () => setCurrent("record", i, false) },
      el("div", { class: "meta" }, el("span", {}, id), el("span", {}, `${i + 1} / ${data.kit.length}`)), ar, ...takes);
  }));
}

// ---------- 3. Listen ----------
function renderListen() {
  $("#clips").replaceChildren(...data.clips.map((c, i) => {
    const audio = el("audio", { controls: "", preload: "none", src: `/audio/${c}.wav` });
    const btns = ["D", "M", "U"].map(v => el("button", {
      class: "btn" + (data.labels[c] === v ? " on" : ""), title: { D: "dialect", M: "MSA", U: "unclear" }[v],
      onclick: e => { e.stopPropagation(); label(i, v); },
    }, v));
    return el("li", { class: "card", id: `l-${i}`, onclick: () => setCurrent("listen", i, false) },
      el("div", { class: "clip" }, el("span", { class: "name" }, c), audio, ...btns));
  }));
}

async function label(i, v) {
  const c = data.clips[i];
  data.labels[c] = v;
  await api("/api/label", { clip: c, label: v });
  $(`#l-${i}`).querySelectorAll(".btn").forEach(b => b.className = "btn" + (b.textContent === v ? " on" : ""));
  updateCounts();
  if (i + 1 < data.clips.length) {
    setCurrent("listen", i + 1);
    $(`#l-${i + 1} audio`).play().catch(() => {});
  }
}

// ---------- 4. Test set (0.4 held-out keep / drop) ----------
function renderHeldout() {
  $("#heldout").replaceChildren(...data.heldout.map((h, i) => {
    const r = data.heldout_review[h.segment] || {};
    const audio = el("audio", { controls: "", preload: "none", src: `/heldout/${h.segment}.wav` });
    const keep = el("button", { class: "btn" + (r.verdict === "keep" ? " on-ok" : ""), onclick: e => { e.stopPropagation(); judge(i, "keep"); } }, "✓ Keep");
    const reasons = data.drop_reasons.map((reason, k) => el("button", {
      class: "btn" + (r.verdict === "drop" && r.reason === reason ? " on-fix" : ""), title: `${k + 1}`,
      onclick: e => { e.stopPropagation(); judge(i, "drop", reason); },
    }, `${k + 1} ${reason}`));
    const meta = `${h.show} · ${h.genre || ""} · ${h.gender} · ${h.duration_s.toFixed(1)} s`;
    const flags = h.flags.length ? el("div", { class: "flags" }, "⚑ " + h.flags.join(" · ") + (h.heard ? `  — STT heard: ${h.heard}` : "")) : "";
    return el("li", { class: "card" + (r.verdict ? (r.verdict === "keep" ? " done-ok" : " done-fix") : ""), id: `h-${i}`, onclick: () => setCurrent("heldout", i, false) },
      el("div", { class: "meta" }, el("span", {}, meta), el("span", {}, `${i + 1} / ${data.heldout.length}`)),
      el("div", { class: "ar" }, h.text), flags, el("div", { class: "row" }, audio), el("div", { class: "row" }, keep, ...reasons));
  }));
}

async function judge(i, verdict, reason = "") {
  const h = data.heldout[i];
  data.heldout_review[h.segment] = { verdict, reason };
  await api("/api/heldout", { segment: h.segment, verdict, reason });
  const card = $(`#h-${i}`);
  card.classList.remove("done-ok", "done-fix");
  card.classList.add(verdict === "keep" ? "done-ok" : "done-fix");
  card.querySelectorAll(".row .btn").forEach((b, k) => {
    const on = k === 0 ? verdict === "keep" : verdict === "drop" && data.drop_reasons[k - 1] === reason;
    b.className = "btn" + (on ? (k === 0 ? " on-ok" : " on-fix") : "");
  });
  updateCounts();
  toast(verdict === "keep" ? "Saved: keep" : `Saved: drop (${reason})`);
  if (i + 1 < data.heldout.length) setCurrent("heldout", i + 1);
}

// ---------- shared ----------
const lists = () => ({ review: data.sentences, record: data.kit, listen: data.clips, heldout: data.heldout });
const prefix = { review: "s", record: "k", listen: "l", heldout: "h" };

function setCurrent(t, i, scroll = true) {
  document.querySelectorAll(`#tab-${t} .card.current`).forEach(c => c.classList.remove("current"));
  current[t] = i;
  const card = $(`#${prefix[t]}-${i}`);
  if (!card) return;
  card.classList.add("current");
  if (scroll) card.scrollIntoView({ block: "center", behavior: "smooth" });
}

function updateCounts() {
  const n = {
    review: [Object.keys(data.review).filter(id => data.sentences.some(s => s.id === id)).length, data.sentences.length],
    record: [data.kit.flatMap(id => [`${id}_najdi`, `${id}_msa`]).filter(k => data.recorded.includes(k)).length, data.kit.length * 2],
    listen: [data.clips.filter(c => data.labels[c]).length, data.clips.length],
    heldout: [data.heldout.filter(h => data.heldout_review[h.segment]).length, data.heldout.length],
  };
  for (const [t, [a, b]] of Object.entries(n)) {
    $(`#c-${t}`).textContent = `${a}/${b}`;
    $(`#p-${t}`).style.width = b ? `${(100 * a) / b}%` : "0";
  }
  $("#done").hidden = !Object.values(n).every(([a, b]) => b && a === b);
}

function showTab(t) {
  tab = t;
  document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach(s => (s.hidden = s.id !== `tab-${t}`));
  setCurrent(t, current[t], false);
  try { localStorage.setItem("najdi-check-tab", t); } catch (e) {}
}

document.addEventListener("keydown", e => {
  if (e.target.matches("textarea, input") || e.metaKey || e.ctrlKey || e.altKey) return;
  const n = lists()[tab].length, i = current[tab], k = e.key.toLowerCase();
  if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); setCurrent(tab, Math.min(i + 1, n - 1)); }
  else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); setCurrent(tab, Math.max(i - 1, 0)); }
  else if (tab === "review" && (k === "n" || k === "f")) { e.preventDefault(); verdict(i, k === "n" ? "ok" : "fix"); }
  else if (tab === "listen" && ["d", "m", "u"].includes(k)) { e.preventDefault(); label(i, k.toUpperCase()); }
  else if (tab === "heldout" && k === "k") { e.preventDefault(); judge(i, "keep"); }
  else if (tab === "heldout" && /^[1-5]$/.test(e.key)) { e.preventDefault(); judge(i, "drop", data.drop_reasons[+e.key - 1]); }
  else if ((tab === "listen" || tab === "heldout") && e.key === " ") {
    e.preventDefault();
    const a = $(`#${prefix[tab]}-${i} audio`);
    a.paused ? a.play() : a.pause();
  }
});

document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));

(async () => {
  data = await api("/api/data");
  renderReview();
  renderRecord();
  renderListen();
  renderHeldout();
  // start each tab at the first unfinished item
  current.review = Math.max(0, data.sentences.findIndex(s => !data.review[s.id]));
  current.record = Math.max(0, data.kit.findIndex(id => !data.recorded.includes(`${id}_najdi`) || !data.recorded.includes(`${id}_msa`)));
  current.listen = Math.max(0, data.clips.findIndex(c => !data.labels[c]));
  current.heldout = Math.max(0, data.heldout.findIndex(h => !data.heldout_review[h.segment]));
  updateCounts();
  let saved;
  try { saved = localStorage.getItem("najdi-check-tab"); } catch (e) {}
  showTab(["review", "record", "listen", "heldout"].includes(saved) ? saved : "heldout");
})().catch(err => {
  document.querySelector("main").prepend(el("p", { class: "card" }, `Could not load data: ${err.message}. Is server.py running?`));
});
