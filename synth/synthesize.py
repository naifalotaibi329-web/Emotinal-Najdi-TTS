"""Task 1.2: speak the generated Najdi sentences with ElevenLabs eleven_v4 and write a manifest.

  python synth/synthesize.py                       # dry run: voices, split, estimated credits
  python synth/synthesize.py --run [--limit 50]    # synthesize (resumable; skips existing clips)

Each sentence is spoken once, by the voice with the fewest characters so far, so the hours stay
balanced across the voices in synth/voice_ids.json and no two voices share text.
Output (git-ignored): outputs/synthetic/wavs/<id>.wav (mono 16-bit, 24 kHz) and
outputs/synthetic/manifest.jsonl in the docs/architecture.md manifest format.
"""

import argparse
import json
import sys
import threading
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voices import API, ROOT, VOICE_IDS, load_env  # noqa: E402

SYN = ROOT / "outputs" / "synthetic"
SENTENCES = SYN / "sentences.jsonl"
WAVS = SYN / "wavs"
MANIFEST = SYN / "manifest.jsonl"
RATE = 24000


def assign(sentences, voices):
    """Give each sentence to the voice with the fewest characters so far (deterministic)."""
    load = {v: 0 for v in voices}
    out = []
    for s in sentences:
        v = min(load, key=lambda k: (load[k], k))
        load[v] += len(s["text"])
        out.append((s, v))
    return out, load


def tts(key, voice_id, text, model, seed):
    req = urllib.request.Request(
        f"{API}/v1/text-to-speech/{voice_id}?output_format=pcm_{RATE}",
        method="POST",
        data=json.dumps({"text": text, "model_id": model, "seed": seed}).encode(),
        headers={"xi-api-key": key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="eleven_v4")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (plan concurrency limit)")
    ap.add_argument("--limit", type=int, help="only the first N sentences (pilot)")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    voices = json.loads(VOICE_IDS.read_text())
    sentences = [json.loads(l) for l in SENTENCES.read_text().splitlines()]
    if args.limit:
        sentences = sentences[: args.limit]
    plan, load = assign(sentences, sorted(voices))
    done = {json.loads(l)["id"] for l in MANIFEST.read_text().splitlines()} if MANIFEST.exists() else set()
    todo = [(s, v) for s, v in plan if s["id"] not in done]
    chars = sum(len(s["text"]) for s, _ in todo)
    print(f"{len(voices)} voices, {len(sentences):,} sentences, {len(done):,} done, {len(todo):,} to do")
    for v, c in load.items():
        print(f"  {v:28} {c:>9,} chars")
    print(f"~{chars:,} ElevenLabs characters for the remaining clips ({args.model})")
    if not args.run:
        print("Dry run. Add --run to synthesize (uses ElevenLabs credits).")
        return

    key = load_env()
    WAVS.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(s, v):
        pcm = tts(key, voices[v]["voice_id"], s["text"], args.model, args.seed)
        path = WAVS / f"{s['id']}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm)
        return {
            "id": s["id"], "audio_path": f"wavs/{path.name}", "text": s["text"], "text_norm": None,
            "speaker_id": v, "source": "synthetic", "duration_s": round(len(pcm) / 2 / RATE, 2),
            "emotion": None, "emotion_src": None, "split": "train",
            "tts_model": args.model, "topic": s.get("topic"),
        }

    total = 0.0
    with MANIFEST.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, s, v): s["id"] for s, v in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]
                print(f"{futures[fut]}: HTTP {e.code} {msg}")
                if e.code in (401, 402) or "quota" in msg:
                    pool.shutdown(cancel_futures=True)
                    sys.exit("Stopping: out of credits or bad key. Rerun to resume.")
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            total += row["duration_s"]
            if i % 25 == 0 or i == len(todo):
                print(f"{i:,}/{len(todo):,} clips, {total / 3600:.2f} h this run")


if __name__ == "__main__":
    main()
