"""Live check of the dialect-vs-MSA scorer: speak into the microphone, get P(dialect).

  najdi-classifier/.venv/bin/python najdi-classifier/listen.py              # Enter -> record 6 s -> score
  najdi-classifier/.venv/bin/python najdi-classifier/listen.py --seconds 10 --mic "MacBook Pro Microphone"
  najdi-classifier/.venv/bin/python najdi-classifier/listen.py --once         # 3-2-1 countdown, one take
  najdi-classifier/.venv/bin/python najdi-classifier/listen.py clip1.wav clip2.wav   # score files instead

Records with ffmpeg (macOS avfoundation), so no extra Python packages are needed. Each recording is kept
under outputs/najdi-classifier/listen/ (git-ignored) so a surprising score can be replayed. Read the score as
a rough check only: the model was trained on Saudi TV speech, not on a laptop microphone (README, Limitations).
"""

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from najdi_score import SR, DialectScorer, load_audio

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "outputs" / "najdi-classifier" / "model.joblib"
SAVE = ROOT / "outputs" / "najdi-classifier" / "listen"


def microphones():
    """Names of the avfoundation audio inputs, in ffmpeg's order."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
    ).stderr
    audio = out.split("audio devices:")[-1]
    return re.findall(r"\]\s\[\d+\]\s(.+?)(?:\s+\[uid:.*)?$", audio, flags=re.M)


def pick_microphone(name):
    mics = microphones()
    if name:
        return name
    # skip virtual loopback devices (Teams, Zoom, BlackHole), which record silence
    real = [m for m in mics if not re.search(r"teams|zoom|blackhole|loopback|aggregate", m, re.I)]
    return next((m for m in real if "macbook" in m.lower()), real[0] if real else mics[0])


def record(mic, seconds, path):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation", "-i", f":{mic}"]
        + ["-t", str(seconds), "-ac", "1", "-ar", str(SR), str(path)],
        check=True,
    )
    return load_audio(path)


def verdict(p):
    if p >= 0.7:
        return "dialect"
    if p <= 0.3:
        return "MSA"
    return "unclear"


def report(scorer, audio, label):
    rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    if rms < 1e-3:
        print(f"{label}: almost silent (RMS {rms:.4f}); check the microphone permission for this terminal")
        return
    p = scorer.p_dialect(audio)
    bar = "#" * round(p * 30)
    print(f"{label}: P(dialect) = {p:.3f}  [{bar:<30}]  -> {verdict(p)}   ({len(audio) / SR:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="audio files to score; none = record from the microphone")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--seconds", type=float, default=6, help="recording length (the model saw 3-15 s clips)")
    ap.add_argument("--mic", help="avfoundation input name (default: the built-in microphone)")
    ap.add_argument("--once", action="store_true", help="one take after a countdown, no keyboard input")
    args = ap.parse_args()

    print("loading Whisper encoder + head ...", flush=True)
    scorer = DialectScorer(args.model)
    if args.files:
        for f in args.files:
            report(scorer, load_audio(f), f)
        return

    mic = pick_microphone(args.mic)
    SAVE.mkdir(parents=True, exist_ok=True)
    print(f"microphone: {mic}; P(dialect) >= 0.7 dialect, <= 0.3 MSA")
    take = 0
    while True:
        if args.once:
            if take:
                break
            take = 1
            for i in (3, 2, 1):
                print(f"{i} ...", flush=True)
                time.sleep(1)
        else:
            try:
                cmd = input(f"\nEnter = record {args.seconds:g} s, q = quit: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if cmd == "q":
                break
        path = SAVE / f"{time.strftime('%Y%m%d-%H%M%S')}.wav"
        print("recording, speak now ...", flush=True)
        report(scorer, record(mic, args.seconds, path), path.name)


if __name__ == "__main__":
    main()
