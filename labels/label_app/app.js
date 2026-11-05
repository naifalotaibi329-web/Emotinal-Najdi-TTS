// Task 1.1 (+ 1.3) labeling page: one SADA clip at a time; every change is saved by server.py right away.

const $ = (sel) => document.querySelector(sel);

const DIALECTS = [
  ["najdi", "Najdi", "N"],
  ["other_saudi", "Other Saudi", "S"],
  ["msa", "MSA (فصحى)", "M"],
  ["non_saudi", "Non-Saudi Arabic", "A"],
  ["unclear", "Unclear", "U"],
];
const SAUDI = [
  ["hijazi", "Hijazi"],
  ["eastern", "Eastern / Khaliji"],
  ["southern", "Southern"],
  ["northern", "Northern"],
  ["not_sure", "Not sure which"],
];
const EMOTIONS = [
  ["neutral", "Neutral", "1"],
  ["happy", "Happy", "2"],
  ["sad", "Sad", "3"],
  ["angry", "Angry", "4"],
  ["other", "Other", "5"],
  ["unclear", "Unclear", "6"],
];
const ISSUES = [
  ["noise_music", "Noise / music"],
  ["overlap", "Two speakers"],
  ["cut_off", "Cut off"],
  ["not_speech", "Not speech"],
];

let clips = [], labels = {}, i = 0, annotator = "";

// localStorage only remembers the annotator and position in this browser; labels live on the server
function store(key, value) {
  try { localStorage.setItem(key, value); } catch (e) { /* private mode: nothing to remember */ }
}
function recall(key) {
  try { return localStorage.getItem(key); } catch (e) { return null; }
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 1400);
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

const seg = () => clips[i].sada_segment;
const cur = () => labels[seg()] || {};
const done = (l) => l && l.dialect && l.emotion;

async function save(patch) {
  const l = { issues: [], transcript_ok: null, ...cur(), ...patch };
  if (l.dialect !== "other_saudi") l.saudi = null;
  if (l.transcript_ok !== false) l.transcript_fix = "";
  labels[seg()] = l;
  render();
  try {
    await api("/api/label", { annotator, segment: seg(), label: l });
  } catch (e) {
    toast("Not saved: is server.py still running?");
  }
}

function buttons(box, options, isOn, onPick) {
  box.replaceChildren(...options.map(([value, text, key]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "choice" + (isOn(value) ? " on" : "");
    b.setAttribute("aria-pressed", isOn(value));
    b.innerHTML = key ? `${text} <kbd>${key}</kbd>` : text;
    b.onclick = () => onPick(value);
    return b;
  }));
}

function render() {
  const c = clips[i], l = cur();
  const n = clips.filter((x) => done(labels[x.sada_segment])).length;
  $("#count").textContent = `${n} / ${clips.length} labeled`;
  $("#progress").style.width = `${(100 * n) / clips.length}%`;
  $("#pos").textContent = `${i + 1} / ${clips.length}`;
  $("#meta").textContent = [c.show, c.category, c.gender, `${c.duration_s.toFixed(1)} s`, c.env].filter(Boolean).join(" · ");
  $("#text").textContent = c.text;
  $("#card").classList.toggle("complete", !!done(l));

  buttons($("#dialect"), DIALECTS, (v) => l.dialect === v, (v) => save({ dialect: v }));
  $("#saudi").hidden = l.dialect !== "other_saudi";
  buttons($("#saudi"), SAUDI, (v) => l.saudi === v, (v) => save({ saudi: v }));
  buttons($("#emotion"), EMOTIONS, (v) => l.emotion === v, (v) => save({ emotion: v }));
  buttons($("#issues"), ISSUES, (v) => (l.issues || []).includes(v), (v) => {
    const s = new Set(l.issues || []);
    s.has(v) ? s.delete(v) : s.add(v);
    save({ issues: [...s] });
  });
  buttons($("#transcript"), [[true, "Matches", "T"], [false, "Wrong", "W"]], (v) => l.transcript_ok === v,
    (v) => save({ transcript_ok: v }));
  const fix = $("#fix");
  fix.hidden = l.transcript_ok !== false;
  if (document.activeElement !== fix) fix.value = l.transcript_fix || "";
  if (document.activeElement !== $("#note")) $("#note").value = l.note || "";
}

function go(to, play = true) {
  i = Math.max(0, Math.min(clips.length - 1, to));
  const a = $("#audio");
  a.src = `/clip/${seg()}.wav`;
  if (play) a.play().catch(() => {});
  store(`pos:${annotator}`, String(i));
  render();
}

function nextTodo() {
  const k = clips.findIndex((c, j) => j > i && !done(labels[c.sada_segment]));
  const any = clips.findIndex((c) => !done(labels[c.sada_segment]));
  if (k >= 0) go(k);
  else if (any >= 0) go(any);
  else toast("All clips labeled. Thank you!");
}

async function start(name) {
  annotator = name.trim();
  store("annotator", annotator);
  const data = await api(`/api/data?annotator=${encodeURIComponent(annotator)}`);
  clips = data.clips;
  labels = data.labels;
  $("#login").hidden = true;
  $("#work").hidden = false;
  $("#who").hidden = false;
  $("#who-name").textContent = annotator;
  const saved = parseInt(recall(`pos:${annotator}`), 10);
  const first = clips.findIndex((c) => !done(labels[c.sada_segment]));
  go(Number.isInteger(saved) ? saved : Math.max(0, first), false);
}

let typing;
function debounced(field) {
  return (e) => {
    clearTimeout(typing);
    typing = setTimeout(() => save({ [field]: e.target.value }), 500);
  };
}

$("#fix").addEventListener("input", debounced("transcript_fix"));
$("#note").addEventListener("input", debounced("note"));
$("#prev").onclick = () => go(i - 1);
$("#next").onclick = () => go(i + 1);
$("#next-todo").onclick = nextTodo;
$("#switch").onclick = () => {
  $("#work").hidden = true;
  $("#who").hidden = true;
  $("#login").hidden = false;
  $("#name").value = annotator;
  $("#name").focus();
};
$("#login-form").onsubmit = (e) => {
  e.preventDefault();
  start($("#name").value).catch((err) => toast(err.message));
};

document.addEventListener("keydown", (e) => {
  if ($("#work").hidden || e.metaKey || e.ctrlKey || e.altKey) return;
  if (["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
    if (e.key === "Escape") document.activeElement.blur();
    return;
  }
  const k = e.key.toUpperCase(), a = $("#audio");
  const d = DIALECTS.find((x) => x[2] === k), m = EMOTIONS.find((x) => x[2] === e.key);
  if (e.key === " ") { e.preventDefault(); a.paused ? a.play() : a.pause(); }
  else if (k === "R") { a.currentTime = 0; a.play(); }
  else if (d) save({ dialect: d[0] });
  else if (m) save({ emotion: m[0] });
  else if (k === "T") save({ transcript_ok: true });
  else if (k === "W") { save({ transcript_ok: false }).then(() => $("#fix").focus()); }
  else if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); go(i + 1); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); go(i - 1); }
});

const remembered = recall("annotator");
if (remembered) start(remembered).catch(() => { $("#login").hidden = false; });
else $("#login").hidden = false;
