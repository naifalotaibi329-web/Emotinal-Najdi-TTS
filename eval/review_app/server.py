"""Task 3.1: local app for the native-speaker steps of the Najdi measures (standard library only).

  python3 eval/review_app/server.py          # then open http://127.0.0.1:8765

Four tabs, saved as you go (all under outputs/, git-ignored):
  Review  check the 80 marker sentences    -> outputs/eval/markers/review.json
  Record  read the 20-sentence kit twice   -> outputs/eval/markers/native/<id>_{najdi,msa}.wav
  Listen  label the 80 blind smoke clips   -> outputs/eval/smoke/listen_check/labels.csv
  Test set  keep / drop each 0.4 held-out clip -> outputs/heldout/review.json
Afterwards:
  eval/.venv/bin/python eval/calibrate_markers.py native --dir outputs/eval/markers/native
  eval/.venv/bin/python eval/listen_check.py score --config eval/configs/smoke.json \
      --labels outputs/eval/smoke/listen_check/labels.csv
Inputs: python3 eval/markers/build_markers.py, eval/calibrate_markers.py kit and eval/listen_check.py make.
The page never sees listen_check/key.jsonl, so the labelling stays blind.
"""

import argparse
import csv
import io
import json
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MARKERS = ROOT / "outputs" / "eval" / "markers"
LISTEN = ROOT / "outputs" / "eval" / "smoke" / "listen_check"
NATIVE = MARKERS / "native"
HELDOUT = ROOT / "outputs" / "heldout"
HELDOUT_SCORES = ROOT / "outputs" / "eval" / "heldout" / "groundtruth" / "scores.jsonl"
HREVIEW = HELDOUT / "review.json"
DROP_REASONS = (
    "not Najdi speech (MSA, presenter)",
    "poetry or recitation",
    "music or noise",
    "transcript does not match",
    "other",
)
REVIEW = MARKERS / "review.json"
LABELS = LISTEN / "labels.csv"
ID = re.compile(r"^nm_\d{3}$")
CLIP = re.compile(r"^clip_\d{3}$")
SEGMENT = re.compile(r"^[A-Za-z0-9_\-]{1,120}$")  # SADA segment ids; no dots or slashes
FEATURE_NAMES = {
    "QAF": "ق → g",
    "KAF": "ك → ts / tʃ",
    "DIPH": "ay / aw → eː / oː",
    "GAHAWA": "gahawa vowel",
    "THETA": "θ kept (control)",
    "DHAL": "ð kept (control)",
    "JIM": "dʒ kept (control)",
}


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def sentences():
    """Marker sentences with the features of each word (text words align with the "|" phoneme groups)."""
    out = []
    for r in read_jsonl(MARKERS / "test.jsonl"):
        groups = r["phonemes"].split("|")
        words = [
            {"w": w, "features": sorted(set(re.findall(r"\{([A-Z]+):", g)))} for w, g in zip(r["text"].split(), groups)
        ]
        out.append({"id": r["id"], "text": r["text"], "words": words})
    return out


def kit_ids():
    path = MARKERS / "native_kit.md"
    return re.findall(r"^\| (nm_\d{3}) \|", path.read_text(encoding="utf-8"), re.M) if path.exists() else []


def heldout_items():
    """0.4 draft items with their QA flags (low P(dialect), high CER), flagged first."""
    scores = {r["id"]: r for r in read_jsonl(HELDOUT_SCORES)}
    out = []
    for r in read_jsonl(HELDOUT / "test.jsonl"):
        s = scores.get(r["id"], {})
        p, cer = s.get("p_dialect"), s.get("cer")
        flags = ([f"P(dialect) {p:.2f}"] if p is not None and p < 0.5 else []) + (
            [f"CER {cer:.2f}"] if cer is not None and cer > 0.3 else []
        )
        out.append(
            {
                "id": r["id"],
                "segment": r["sada_segment"],
                "text": r["text"],
                "show": r["show"],
                "genre": r.get("genre"),
                "gender": r["gender"],
                "duration_s": r["duration_s"],
                "flags": flags,
                "heard": s.get("asr_text") if flags else None,
            }
        )
    return sorted(out, key=lambda x: (not x["flags"], x["id"]))


def load_labels():
    if not LABELS.exists():
        return {}
    with open(LABELS, newline="") as f:
        return {r["clip"]: r["label"] for r in csv.DictReader(f)}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, fmt, *args):  # keep the terminal quiet except for saves
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if self.path == "/api/data":
            clips = sorted(p.stem for p in (LISTEN / "clips").glob("clip_*.wav"))
            recorded = sorted(p.stem for p in NATIVE.glob("nm_*.wav")) if NATIVE.exists() else []
            review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
            return self.send_json(
                {
                    "sentences": sentences(),
                    "kit": kit_ids(),
                    "clips": clips,
                    "review": review,
                    "recorded": recorded,
                    "labels": load_labels(),
                    "features": FEATURE_NAMES,
                    "heldout": heldout_items(),
                    "heldout_review": json.loads(HREVIEW.read_text(encoding="utf-8")) if HREVIEW.exists() else {},
                    "drop_reasons": DROP_REASONS,
                }
            )
        m = (
            re.fullmatch(r"/audio/(clip_\d{3})\.wav", self.path)
            or re.fullmatch(r"/native/(nm_\d{3}_(?:najdi|msa))\.wav", self.path)
            or re.fullmatch(r"/heldout/([A-Za-z0-9_\-]{1,120})\.wav", self.path)
        )
        if m:
            folder = {"/audio/": LISTEN / "clips", "/native/": NATIVE, "/heldout/": HELDOUT / "clips"}
            path = next(f for k, f in folder.items() if self.path.startswith(k)) / f"{m.group(1)}.wav"
            if not path.exists():
                return self.send_error(404)
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        if self.path in ("/", "/index.html", "/app.js", "/style.css"):
            return super().do_GET()
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/review":
            r = json.loads(self.body())
            if not ID.match(r.get("id", "")) or r.get("verdict") not in ("ok", "fix", None):
                return self.send_json({"error": "bad request"}, 400)
            review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
            if r["verdict"] is None:
                review.pop(r["id"], None)
            else:
                review[r["id"]] = {"verdict": r["verdict"], "comment": str(r.get("comment", ""))[:500]}
            REVIEW.write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
            return self.send_json({"saved": len(review)})
        m = re.fullmatch(r"/api/record/(nm_\d{3})_(najdi|msa)", self.path)
        if m:
            data = self.body()
            if data[:4] != b"RIFF" or len(data) > 20_000_000:
                return self.send_json({"error": "expected a WAV file"}, 400)
            NATIVE.mkdir(parents=True, exist_ok=True)
            (NATIVE / f"{m.group(1)}_{m.group(2)}.wav").write_bytes(data)
            print(f"saved {m.group(1)}_{m.group(2)}.wav", flush=True)
            return self.send_json({"saved": True})
        if self.path == "/api/heldout":
            r = json.loads(self.body())
            if not SEGMENT.match(r.get("segment", "")) or r.get("verdict") not in ("keep", "drop", None):
                return self.send_json({"error": "bad request"}, 400)
            review = json.loads(HREVIEW.read_text(encoding="utf-8")) if HREVIEW.exists() else {}
            if r["verdict"] is None:
                review.pop(r["segment"], None)
            else:
                review[r["segment"]] = {"verdict": r["verdict"], "reason": str(r.get("reason") or "")[:200]}
            HREVIEW.write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
            return self.send_json({"saved": len(review)})
        if self.path == "/api/label":
            r = json.loads(self.body())
            if not CLIP.match(r.get("clip", "")) or r.get("label") not in ("D", "M", "U", None):
                return self.send_json({"error": "bad request"}, 400)
            labels = load_labels()
            if r["label"] is None:
                labels.pop(r["clip"], None)
            else:
                labels[r["clip"]] = r["label"]
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["clip", "label"])
            w.writerows(sorted(labels.items()))
            LABELS.write_text(buf.getvalue())
            return self.send_json({"saved": len(labels)})
        self.send_error(404)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not (MARKERS / "test.jsonl").exists():
        sys.exit("Run python3 eval/markers/build_markers.py first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)  # this machine only
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
