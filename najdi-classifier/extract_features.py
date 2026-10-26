"""Task 3.1: Whisper-encoder features for the SADA clips, cached and incremental.

  python najdi-classifier/extract_features.py [--device cuda]     # adds only clips missing from the cache

Used by najdi_classifier.ipynb (update_cache) and runnable on a GPU machine (a vast.ai RTX 4090 does
the full set in minutes; the M5 needs ~0.76 s per clip). The encoder runs in float32 everywhere, so
features from different machines match. Reads outputs/sada/clips.jsonl (+ clips_extra.jsonl);
writes outputs/najdi-classifier/features.npz (ids + one array per layer).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from najdi_score import WhisperEncoder, load_audio  # noqa: E402

DATA = ROOT / "outputs" / "sada"
CACHE = ROOT / "outputs" / "najdi-classifier" / "features.npz"
ENCODER = "openai/whisper-large-v3-turbo"
LAYERS = [8, 12, 16, 20, 24, 28, 32]


def all_clips():
    out = []
    for name in ("clips.jsonl", "clips_extra.jsonl"):
        path = DATA / name
        if path.exists():
            out += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [c for c in out if (DATA / c["audio_path"]).exists()]


def load_cache(path=CACHE):
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=True)  # older caches stored the ids as an object array
    ids = z["ids"].astype(str)
    arrays = {l: z[f"l{l}"] for l in LAYERS}  # each z[...] access re-reads the file, so read every layer once
    return {i: {l: arrays[l][k] for l in LAYERS} for k, i in enumerate(ids)}


def update_cache(ids, paths, device="auto", path=CACHE, encoder=None):
    """Features for ids (computing only the missing ones) -> {layer: array in ids order}."""
    cache = load_cache(path)
    todo = [(i, p) for i, p in zip(ids, paths, strict=True) if i not in cache]
    if todo:
        enc, t0 = encoder or WhisperEncoder(ENCODER, device), time.time()
        print(f"{len(todo)} clips to extract ({len(cache)} cached) on {enc.device}", flush=True)
        for k, (i, p) in enumerate(todo, 1):
            cache[i] = enc(load_audio(p), LAYERS)
            if k % 500 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} clips, {time.time() - t0:.0f} s", flush=True)
        keys = sorted(cache)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(keys), **{f"l{l}": np.stack([cache[i][l] for i in keys]) for l in LAYERS})
    return {l: np.stack([cache[i][l] for i in ids]) for l in LAYERS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    clips = all_clips()
    feats = update_cache([c["id"] for c in clips], [DATA / c["audio_path"] for c in clips], args.device)
    print({l: v.shape for l, v in feats.items()})


if __name__ == "__main__":
    main()
