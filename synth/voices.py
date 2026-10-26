"""Task 1.2: design the synthetic Najdi speaker voices with ElevenLabs Voice Design.

Steps:
  python synth/voices.py models                 # list the account's models (check the latest)
  python synth/voices.py design [--run]         # design previews for every voice in voices.json
  python synth/voices.py save NAME=IDX ... --run   # save the chosen preview of each voice

Without --run, design/save only print what they would do (API calls cost credits).
Keys are read from .env in the repo root (git-ignored): ELEVENLABS_API_KEY=...
Previews and IDs go to outputs/voices/ (git-ignored); the saved voice IDs go to
synth/voice_ids.json, which is safe to commit (IDs are not secrets).
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROSTER = ROOT / "synth" / "voices.json"
OUT = ROOT / "outputs" / "voices"
VOICE_IDS = ROOT / "synth" / "voice_ids.json"
API = "https://api.elevenlabs.io"


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("ELEVENLABS_API_KEY missing: add it to .env in the repo root")
    return key


def call(method, path, key, body=None):
    req = urllib.request.Request(
        API + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"xi-api-key": key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path} -> HTTP {e.code}: {e.read().decode()[:500]}")


def description(roster, v):
    return f"{v['description']}. {roster['accent_suffix']}"


def cmd_models(args):
    key = load_env()
    for m in call("GET", "/v1/models", key):
        langs = {l["language_id"] for l in m.get("languages", [])}
        print(f"{m['model_id']:32} tts={m.get('can_do_text_to_speech')} arabic={'ar' in langs or 'ara' in langs}")


def cmd_design(args):
    roster = json.loads(ROSTER.read_text())
    voices = [v for v in roster["voices"] if not args.only or v["name"] in args.only]
    for v in voices:
        print(f"{v['name']}: {description(roster, v)}")
    print(f"\n{len(voices)} voices x {roster['design_model']}, 3 previews each")
    if not args.run:
        print("Dry run. Add --run to call the API (uses ElevenLabs credits).")
        return
    key = load_env()
    for v in voices:
        res = call(
            "POST",
            "/v1/text-to-voice/design?output_format=mp3_44100_128",
            key,
            {
                "voice_description": description(roster, v),
                "model_id": roster["design_model"],
                "text": roster["preview_text"],
                "seed": args.seed,
            },
        )
        d = OUT / v["name"]
        d.mkdir(parents=True, exist_ok=True)
        ids = []
        for i, p in enumerate(res["previews"]):
            (d / f"preview_{i}.mp3").write_bytes(base64.b64decode(p["audio_base_64"]))
            ids.append(p["generated_voice_id"])
        (d / "generated_ids.json").write_text(json.dumps(ids, indent=2))
        print(f"{v['name']}: {len(ids)} previews -> {d.relative_to(ROOT)}")
    print("\nListen, then: python synth/voices.py save NAME=IDX ... --run")


def cmd_save(args):
    full = json.loads(ROSTER.read_text())
    roster = {v["name"]: v for v in full["voices"]}
    saved = json.loads(VOICE_IDS.read_text()) if VOICE_IDS.exists() else {}
    picks = [p.split("=", 1) for p in args.picks]
    key = load_env() if args.run else None
    for name, idx in picks:
        v = roster[name]
        gen_id = json.loads((OUT / name / "generated_ids.json").read_text())[int(idx)]
        print(f"{name}: preview {idx} ({gen_id})")
        if not args.run:
            continue
        res = call(
            "POST",
            "/v1/text-to-voice",
            key,
            {
                "voice_name": name,
                "voice_description": description(full, v)[:1000],
                "generated_voice_id": gen_id,
                "labels": {"gender": v["gender"], "age": v["age"], "project": "najdi-tts"},
            },
        )
        saved[name] = {"voice_id": res["voice_id"], "gender": v["gender"], "age": v["age"]}
        # write after each voice so a failure part-way (e.g. voice limit) keeps the saved ones
        VOICE_IDS.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
    if args.run:
        print(f"Saved {len(picks)} voices -> {VOICE_IDS.relative_to(ROOT)}")
    else:
        print("Dry run. Add --run to save these voices.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models").set_defaults(fn=cmd_models)
    d = sub.add_parser("design")
    d.add_argument("--only", nargs="*", help="voice names to design (default: all)")
    d.add_argument("--seed", type=int, default=12)
    d.add_argument("--run", action="store_true")
    d.set_defaults(fn=cmd_design)
    s = sub.add_parser("save")
    s.add_argument("picks", nargs="+", metavar="NAME=IDX")
    s.add_argument("--run", action="store_true")
    s.set_defaults(fn=cmd_save)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
