"""Task 1.2: speak the generated Najdi sentences with ElevenLabs eleven_v4 and write a manifest.

  python synth/synthesize.py                       # dry run: voices, split, estimated credits
  python synth/synthesize.py --run [--limit 50]    # synthesize (resumable; skips existing clips)
  python synth/synthesize.py --voice dr_mohammed --dir outputs/synthetic_drmohammed --run

Each sentence is spoken once, by the voice with the fewest characters so far, so the hours stay
balanced across the voices in synth/voice_ids.json and no two voices share text. Voices marked
"single": true (e.g. dr_mohammed) are only used when named with --voice.
Output (git-ignored): outputs/synthetic/wavs/<id>.wav (mono 16-bit, 24 kHz) and
outputs/synthetic/manifest.jsonl in the docs/architecture.md manifest format.
"""

import argparse
import functools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voices import API, ROOT, VOICE_IDS, load_env  # noqa: E402

RATE = 24000
RETRY = (429, 500, 502, 503, 504)
print = functools.partial(print, flush=True)  # progress shows up live in log files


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
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in RETRY or attempt == 5:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 5:
                raise
        time.sleep(2**attempt * 2)  # 2, 4, 8, 16, 32 s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="eleven_v4")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (plan concurrency limit)")
    ap.add_argument("--limit", type=int, help="only the first N sentences (pilot)")
    ap.add_argument("--voice", help="use only this voice from voice_ids.json")
    ap.add_argument("--dir", default="outputs/synthetic", help="dataset folder with sentences.jsonl")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    syn = ROOT / args.dir
    sentences_path, wavs, manifest = syn / "sentences.jsonl", syn / "wavs", syn / "manifest.jsonl"
    voices = json.loads(VOICE_IDS.read_text())
    if args.voice:
        voices = {args.voice: voices[args.voice]}
    else:
        voices = {k: v for k, v in voices.items() if not v.get("single")}
    sentences = [json.loads(l) for l in sentences_path.read_text().splitlines()]
    if args.limit:
        sentences = sentences[: args.limit]
    plan, load = assign(sentences, sorted(voices))
    done = {json.loads(l)["id"] for l in manifest.read_text().splitlines()} if manifest.exists() else set()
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
    wavs.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(s, v):
        pcm = tts(key, voices[v]["voice_id"], s["text"], args.model, args.seed)
        path = wavs / f"{s['id']}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm)
        return {
            "id": s["id"],
            "audio_path": f"wavs/{path.name}",
            "text": s["text"],
            "text_norm": None,
            "speaker_id": v,
            "source": "synthetic",
            "duration_s": round(len(pcm) / 2 / RATE, 2),
            "emotion": None,
            "emotion_src": None,
            "split": "train",
            "tts_model": args.model,
            "topic": s.get("topic"),
            "phonemes": s.get("phonemes"),
        }

    total, fails = 0.0, 0
    with manifest.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(one, s, v): s["id"] for s, v in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001 - log every failure, keep going unless it is systemic
                msg = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else repr(e)[:300]
                print(f"{futures[fut]}: {msg}")
                fails += 1
                if "quota" in msg or getattr(e, "code", None) in (401, 402) or fails >= 20:
                    pool.shutdown(cancel_futures=True)
                    sys.exit(f"Stopping after {fails} consecutive failures (last: {msg[:120]}). Rerun to resume.")
                continue
            fails = 0
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            total += row["duration_s"]
            if i % 25 == 0 or i == len(todo):
                print(f"{i:,}/{len(todo):,} clips, {total / 3600:.2f} h this run")


if __name__ == "__main__":
    main()
