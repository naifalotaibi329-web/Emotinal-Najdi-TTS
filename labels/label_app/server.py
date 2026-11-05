"""Task 1.1 (+ 1.3): native labeling of SADA Najdi clips: Saudi dialect, emotion, audio, transcript.

  python3 labels/label_app/server.py --root outputs/sada-full      # then open http://127.0.0.1:8766
  python3 labels/label_app/server.py --root outputs/sada-full export   # -> labels.jsonl + summary

Clips come from the 1.1 manifest (outputs/sada-full/najdi/manifest.jsonl, or candidates.jsonl before
`final` has run). A fixed sample (--sample clips, spread over shows and Clean/Noisy, seed --seed) is drawn
once and saved, so every annotator labels the same clips. Each annotator's labels are saved on every click
(git-ignored):
  outputs/labels/sada_najdi/sample.jsonl         the clips to label
  outputs/labels/sada_najdi/<annotator>.json     {segment: label}
Per clip: dialect (Najdi / other Saudi + which / MSA / non-Saudi Arabic / unclear), emotion (neutral / happy
/ sad / angry / other / unclear), audio problems, transcript OK or a correction.
Uses: 1.1 estimates how much of the selection is really Najdi and drops clips judged otherwise; the emotion
labels are a starting set for task 1.3 (owners Waleed Almutairi, Mohammed Aldekhiyl), who set its final
protocol.
"""

import argparse
import json
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "outputs" / "labels" / "sada_najdi"
SEGMENT = re.compile(r"^[A-Za-z0-9_\-]{1,120}$")
ANNOTATOR = re.compile(r"^[A-Za-z][A-Za-z .'-]{0,39}$")
DIALECTS = ("najdi", "other_saudi", "msa", "non_saudi", "unclear")
SAUDI = ("hijazi", "eastern", "southern", "northern", "not_sure")
EMOTIONS = ("neutral", "happy", "sad", "angry", "other", "unclear")
ISSUES = ("noise_music", "overlap", "cut_off", "not_speech")
LOCK = threading.Lock()  # quick clicks send overlapping saves; one read-modify-write at a time


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def draw_sample(root, n, seed):
    """Round-robin over shows (shuffled), alternating Clean / Noisy within a show, so the sample spreads."""
    najdi = root / "najdi"
    src = najdi / "manifest.jsonl" if (najdi / "manifest.jsonl").exists() else najdi / "candidates.jsonl"
    items = [o for o in read_jsonl(src) if (najdi / o["audio_path"]).exists()]
    if not items:
        sys.exit(f"no clips on disk for {src}; run data/sada_najdi.py audio and cut first")
    rng = random.Random(seed)
    by_show = defaultdict(lambda: defaultdict(list))
    for o in items:
        by_show[o["show"]][o["env"]].append(o)
    queues = []
    for show in sorted(by_show):
        envs = [rng.sample(v, len(v)) for _, v in sorted(by_show[show].items())]
        mixed = [o for group in zip(*envs) for o in group] + [o for v in envs for o in v[min(map(len, envs)) :]]
        queues.append(mixed)
    rng.shuffle(queues)
    sample, i = [], 0
    while len(sample) < n and any(queues):
        q = queues[i % len(queues)]
        if q:
            sample.append(q.pop(0))
        i += 1
    keep = ("id", "sada_segment", "audio_path", "text", "show", "category", "env", "gender", "duration_s")
    sample = [{k: o.get(k) for k in keep} for o in sample]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sample.jsonl", "w", encoding="utf-8") as f:
        for o in sample:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"sample: {len(sample)} clips from {len({o['show'] for o in sample})} shows ({src.name}) -> {OUT}")
    return sample


def annotator_file(name):
    return OUT / f"{name.strip().replace(' ', '_')}.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # a crash mid-write never leaves a half-written label file


def valid(label):
    if label.get("dialect") not in DIALECTS + (None,) or label.get("emotion") not in EMOTIONS + (None,):
        return False
    if label.get("saudi") not in SAUDI + (None,) or not set(label.get("issues", [])) <= set(ISSUES):
        return False
    return label.get("transcript_ok") in (True, False, None)


class Handler(SimpleHTTPRequestHandler):
    root = None
    sample = []

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        m = re.fullmatch(r"/api/data\?annotator=([A-Za-z .'%0-9-]{1,60})", self.path)
        if m:
            from urllib.parse import unquote

            name = unquote(m.group(1))
            if not ANNOTATOR.match(name):
                return self.send_json({"error": "bad annotator name"}, 400)
            with LOCK:
                labels = load(annotator_file(name))
            return self.send_json({"clips": self.sample, "labels": labels})
        m = re.fullmatch(r"/clip/([A-Za-z0-9_\-]{1,120})\.wav", self.path)
        if m:
            path = self.root / "najdi" / "clips" / f"{m.group(1)}.wav"
            if not path.exists():
                return self.send_error(404)
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if self.path in ("/", "/index.html", "/app.js", "/style.css"):
            return super().do_GET()
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/label":
            return self.send_error(404)
        try:
            r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self.send_json({"error": "bad JSON"}, 400)
        name, seg, label = r.get("annotator", ""), r.get("segment", ""), r.get("label")
        if not ANNOTATOR.match(name) or not SEGMENT.match(seg) or (label is not None and not valid(label)):
            return self.send_json({"error": "bad request"}, 400)
        if label is not None:
            label["transcript_fix"] = str(label.get("transcript_fix") or "")[:500]
            label["note"] = str(label.get("note") or "")[:300]
        path = annotator_file(name)
        with LOCK:
            labels = load(path)
            if label is None:
                labels.pop(seg, None)
            else:
                labels[seg] = label
            OUT.mkdir(parents=True, exist_ok=True)
            write_atomic(path, labels)
        return self.send_json({"saved": len(labels)})


def export(sample):
    """All annotators -> labels.jsonl (one row per clip and annotator) + summary and agreement."""
    segs = {o["sada_segment"]: o for o in sample}
    rows = []
    for path in sorted(OUT.glob("*.json")):
        for seg, lab in load(path).items():
            if seg in segs:
                rows.append(
                    {"annotator": path.stem, "segment": seg, "id": segs[seg]["id"], "env": segs[seg]["env"], **lab}
                )
    with open(OUT / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} labels from {len({r['annotator'] for r in rows})} annotators -> {OUT / 'labels.jsonl'}")
    for field in ("dialect", "emotion"):
        c = Counter(r[field] for r in rows if r.get(field))
        n = sum(c.values())
        print(f"{field:8}", {k: f"{v} ({v / n:.0%})" for k, v in c.most_common()} if n else "-")
    by_env = defaultdict(Counter)
    for r in rows:
        if r.get("dialect"):
            by_env[r["env"]][r["dialect"] == "najdi"] += 1
    for env, c in sorted(by_env.items()):
        print(f"judged Najdi, {env:6} {c[True]}/{c[True] + c[False]}")
    by_seg = defaultdict(dict)
    for r in rows:
        by_seg[r["segment"]][r["annotator"]] = r
    for field in ("dialect", "emotion"):
        pairs = [
            (a[field], b[field])
            for labs in by_seg.values()
            for i, a in enumerate(labs.values())
            for b in list(labs.values())[i + 1 :]
            if a.get(field) and b.get(field)
        ]
        if pairs:
            print(
                f"{field} agreement between annotators: {sum(x == y for x, y in pairs) / len(pairs):.0%} of {len(pairs)} pairs"
            )


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="serve", choices=["serve", "export"])
    ap.add_argument("--root", default=str(REPO / "outputs" / "sada-full"))
    ap.add_argument("--sample", type=int, default=300, help="clips to label (drawn once, then fixed)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--out", default=str(OUT), help="where the sample and labels are saved")
    args = ap.parse_args()
    OUT = Path(args.out).expanduser()
    root = Path(args.root).expanduser()
    sample = (
        read_jsonl(OUT / "sample.jsonl")
        if (OUT / "sample.jsonl").exists()
        else draw_sample(root, args.sample, args.seed)
    )
    if args.command == "export":
        return export(sample)
    Handler.root, Handler.sample = root, sample
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)  # this machine only
    print(f"{len(sample)} clips. Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
