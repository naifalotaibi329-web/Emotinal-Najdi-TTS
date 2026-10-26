"""Task 3.1: the job loop every model adapter shares (models/<name>/infer.py).

Each candidate model has its own virtual environment (their dependencies conflict), so eval/run.py
calls `<that venv's python> models/<name>/infer.py --jobs jobs.jsonl --log log.jsonl` and the adapter
only has to provide load(device, **options) and synthesize(model, job) -> (float waveform, sample rate).

A job line is {"id", "text", "ref_audio", "ref_text", "ref_extra", "out"} (absolute paths; ref_extra is a
list of more clips of the same voice, used only by adapters that opt in). Finished clips are
skipped, so a stopped run resumes. Every attempt is logged as {"id", "ok", "seconds", "audio_s", "error"}.
"""

import argparse
import json
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np


def pick_device(name="auto"):
    if name != "auto":
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def write_wav(path, audio, sr):
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    tmp.rename(path)  # a clip only counts as done once fully written
    return len(pcm) / sr


def main(load, synthesize):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--options", default="{}", help="JSON object of model options from the eval config")
    args = ap.parse_args()

    jobs = [json.loads(l) for l in Path(args.jobs).read_text().splitlines() if l.strip()]
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    device = pick_device(args.device)
    model = load(device, **json.loads(args.options))
    fails = 0
    with open(args.log, "a") as log:
        for i, job in enumerate(todo, 1):
            t0 = time.perf_counter()
            row = {"id": job["id"], "ok": False, "seconds": None, "audio_s": None, "error": None}
            try:
                audio, sr = synthesize(model, job)
                row["audio_s"] = round(write_wav(Path(job["out"]), audio, sr), 3)
                row["ok"] = True
                fails = 0
            except Exception as e:  # noqa: BLE001 - one bad item must not stop the run
                row["error"] = repr(e)[:500]
                traceback.print_exc()
                fails += 1
            row["seconds"] = round(time.perf_counter() - t0, 3)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{i}/{len(todo)} {job['id']} {'ok' if row['ok'] else 'FAILED'} {row['seconds']} s", flush=True)
            if fails >= 5:
                sys.exit("Stopping after 5 consecutive failures. Fix the error above and rerun to resume.")
