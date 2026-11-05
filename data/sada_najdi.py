"""Task 1.1: select 20-30 h of natural Najdi speech from SADA for TTS training (manifest builder).

Standard library only for select / audio / cut / final (runs with the storage server's python3); `quality`
needs torch + torchaudio (najdi-classifier/.venv, or any machine with a GPU).

  python3 data/sada_najdi.py select  --root outputs/sada-full      # funnel + najdi/candidates.jsonl
  python3 data/sada_najdi.py audio   --root outputs/sada-full --workers 32   # episodes of the candidates
  python3 data/sada_najdi.py cut     --root outputs/sada-full      # najdi/clips/<SegmentID>.wav
  najdi-classifier/.venv/bin/python data/sada_najdi.py quality --root outputs/sada-full   # SQUIM scores
  python3 data/sada_najdi.py final   --root outputs/sada-full      # najdi/manifest.jsonl (+ stats)

The root holds SADA's train/valid/test.csv (`python3 najdi-classifier/sada_fetch.py meta --root <root>`)
and gets audio/ (episode files), najdi/ (this task's outputs). Everything there is git-ignored.

Selection (docs/worklog/1.1.md):
- SpeakerDialect = Najdi (every such segment is single-speaker), a transcript, 2-20 s.
- Not in the 0.4 held-out set: no show, speaker (episode file | speaker) or segment of
  outputs/heldout/exclusion.json, checked again on the final manifest.
- Environment Clean or Noisy. Clean alone gives ~19 h, so every Clean clip that passes the checks is kept
  and the cleanest Noisy clips (by SQUIM's reference-free PESQ estimate) fill up to --hours.
- Speaking-rate check (characters of transcript per second) drops clips whose transcript does not fit the
  audio. Splits are by show (SADA speaker IDs are only unique within an episode file): a few whole shows
  form `dev`, the rest `train`.
Source of record: Kaggle sdaiancai/sada2022 v23, CC BY-NC-SA 4.0 (docs/worklog/0.5.md).
"""

import argparse
import csv
import json
import random
import sys
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "najdi-classifier"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # on the server: sada_fetch.py next to this file
from sada_fetch import download  # noqa: E402 (Kaggle downloader shared with 3.1)

CSVS = ("train.csv", "valid.csv", "test.csv")
ENVS = ("Clean", "Noisy")
MIN_S, MAX_S = 2.0, 20.0
MIN_CPS, MAX_CPS = 4.0, 20.0  # transcript characters per second; SADA Najdi median is 11
DEV_SHARE = 0.05  # share of hours in whole dev shows
MAX_DEV_SHOW = 0.04  # a dev show is at most this share of the hours (keep the big shows in train)


def rows(root):
    for name in CSVS:
        with open(root / name, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                r["_csv"] = name
                yield r


def hours(items):
    return sum(o["duration_s"] for o in items) / 3600


def summary(items):
    return f"{hours(items):6.1f} h {len(items):6} clips {len({o['show'] for o in items}):3} shows"


def exclusion(path):
    e = json.loads(Path(path).read_text(encoding="utf-8"))
    return set(e["shows"]), set(e["speakers"]), set(e["segments"])


def isolated(o, excl):
    shows, speakers, segments = excl
    return o["show"] not in shows and o["sada_speaker"] not in speakers and o["sada_segment"] not in segments


def item(r):
    seg = r["SegmentID"]
    return {
        "id": f"sada_{seg}",
        "audio_path": f"clips/{seg}.wav",
        "text": r["GroundTruthText"].strip(),  # hand transcript, as in the 0.4 manifest
        "text_norm": None,  # filled by 1.6
        "text_processed": r["ProcessedText"].strip(),
        "speaker_id": f"sada:{r['FileName']}|{r['Speaker']}",
        "source": "sada",
        "duration_s": round(float(r["SegmentLength"]), 3),
        "emotion": None,
        "emotion_src": None,
        "split": None,
        "gender": r["SpeakerGender"],
        "age": r["SpeakerAge"].split(" -- ")[0],
        "show": r["ShowName"],
        "category": r["Category"],
        "env": r["Environment"].split(" -- ")[0],
        "sada_segment": seg,
        "sada_speaker": f"{r['FileName']}|{r['Speaker']}",
        "sada_file": r["FileName"],
        "sada_start": float(r["SegmentStart"]),
        "sada_end": float(r["SegmentEnd"]),
        "sada_csv": r["_csv"],
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for o in items:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def cmd_select(root, args):
    excl = exclusion(args.exclusion)
    najdi = [item(r) for r in rows(root) if r["SpeakerDialect"] == "Najdi"]
    steps = [
        ("SpeakerDialect = Najdi", lambda o: True),
        ("not in the 0.4 held-out set", lambda o: isolated(o, excl)),
        ("single speaker (SpeakerN)", lambda o: o["sada_speaker"].split("|")[1].startswith("Speaker")),
        ("has a transcript", lambda o: bool(o["text"])),
        (f"environment {'/'.join(ENVS)}", lambda o: o["env"] in ENVS),
        (f"{MIN_S:g}-{MAX_S:g} s", lambda o: MIN_S <= o["duration_s"] <= MAX_S),
    ]
    kept = najdi
    for name, keep in steps:
        kept = [o for o in kept if keep(o)]
        print(f"{name:32} {summary(kept)}")
    for env in ENVS:
        print(f"  of which {env:21} {summary([o for o in kept if o['env'] == env])}")
    files = {o["sada_file"] for o in kept}
    print(f"{len(files)} episode files to download")
    write_jsonl(root / "najdi" / "candidates.jsonl", kept)
    print("->", root / "najdi" / "candidates.jsonl")


def cmd_audio(root, args):
    # episodes with the most Clean candidate audio first, so quality scoring and labeling can start early
    clean = Counter()
    for o in read_jsonl(root / "najdi" / "candidates.jsonl"):
        clean[o["sada_file"]] += o["duration_s"] if o["env"] == "Clean" else 0.0
    files = sorted(clean, key=lambda f: (-clean[f], f))
    todo = [f for f in files if not (root / "audio" / f).exists()]
    print(f"{len(files)} episode files, {len(files) - len(todo)} present, {len(todo)} to download", flush=True)
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(download, f, root / "audio" / f): f for f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - log and continue; rerun to retry the failed files
                failed += 1
                print(f"{futs[fut]}: {e!r}", flush=True)
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} files, {failed} failed", flush=True)


def cmd_cut(root, args):
    out = root / "najdi" / "clips"
    out.mkdir(parents=True, exist_ok=True)
    by_file = defaultdict(list)
    for o in read_jsonl(root / "najdi" / "candidates.jsonl"):
        by_file[o["sada_file"]].append(o)
    done = missing = 0
    for fname, items in sorted(by_file.items()):
        src = root / "audio" / fname
        if not src.exists():
            missing += len(items)
            continue
        with wave.open(str(src)) as w:
            sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            for o in items:
                dest = out / f"{o['sada_segment']}.wav"
                if not dest.exists():
                    w.setpos(int(o["sada_start"] * sr))
                    frames = w.readframes(int((o["sada_end"] - o["sada_start"]) * sr))
                    with wave.open(str(dest), "wb") as d:
                        d.setnchannels(ch)
                        d.setsampwidth(width)
                        d.setframerate(sr)
                        d.writeframes(frames)
                done += 1
    print(f"{done} clips in {out}, {missing} skipped (episode not downloaded; rerun audio)")


def cmd_quality(root, args):
    """Reference-free speech quality per clip (torchaudio SQUIM objective: STOI, PESQ, SI-SDR estimates)."""
    import soundfile as sf  # torchaudio >= 2.9 loads audio only through torchcodec
    import torch
    import torchaudio
    from torchaudio.pipelines import SQUIM_OBJECTIVE

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SQUIM_OBJECTIVE.get_model().to(dev).eval()
    path = root / "najdi" / "quality.jsonl"
    done = {o["id"] for o in read_jsonl(path)} if path.exists() else set()
    todo = [o for o in read_jsonl(root / "najdi" / "candidates.jsonl") if o["id"] not in done]
    todo = [o for o in todo if (root / "najdi" / o["audio_path"]).exists()]
    print(f"{len(done)} scored, {len(todo)} to score on {dev}", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, o in enumerate(todo, 1):
            audio, sr = sf.read(str(root / "najdi" / o["audio_path"]), dtype="float32", always_2d=True)
            wav = torch.from_numpy(audio.mean(1))[None]
            wav = torchaudio.functional.resample(wav, sr, SQUIM_OBJECTIVE.sample_rate)
            with torch.no_grad():
                stoi, pesq, si_sdr = (float(t) for t in model(wav.to(dev)))
            f.write(json.dumps({"id": o["id"], "stoi": stoi, "pesq": pesq, "si_sdr": si_sdr}) + "\n")
            if i % 500 == 0 or i == len(todo):
                f.flush()
                print(f"{i}/{len(todo)}", flush=True)


def dev_shows(items, seed):
    """Whole shows for dev, about DEV_SHARE of the hours, none above MAX_DEV_SHOW (big shows stay in train)."""
    by_show = Counter()
    for o in items:
        by_show[o["show"]] += o["duration_s"]
    total = sum(by_show.values())
    shows = sorted(s for s, t in by_show.items() if t <= MAX_DEV_SHOW * total)
    random.Random(seed).shuffle(shows)
    dev, t = set(), 0.0
    for s in shows:
        if t >= DEV_SHARE * total:
            break
        dev.add(s)
        t += by_show[s]
    return dev


def cmd_final(root, args):
    excl = exclusion(args.exclusion)
    q = {o["id"]: o for o in read_jsonl(root / "najdi" / "quality.jsonl")}
    pool = []
    for o in read_jsonl(root / "najdi" / "candidates.jsonl"):
        if o["id"] not in q:
            continue  # not downloaded / not scored
        cps = len(o["text"].replace(" ", "")) / o["duration_s"]
        if not MIN_CPS <= cps <= MAX_CPS or q[o["id"]]["pesq"] < args.min_pesq:
            continue
        pool.append(
            {**o, "quality_pesq": round(q[o["id"]]["pesq"], 3), "quality_si_sdr": round(q[o["id"]]["si_sdr"], 2)}
        )
    print(f"scored and passing checks       {summary(pool)}  (of {len(q)} scored)")
    clean = [o for o in pool if o["env"] == "Clean"]
    noisy = sorted((o for o in pool if o["env"] != "Clean"), key=lambda o: -o["quality_pesq"])
    chosen, budget = list(clean), args.hours * 3600 - sum(o["duration_s"] for o in clean)
    for o in noisy:
        if budget <= 0:
            break
        chosen.append(o)
        budget -= o["duration_s"]
    added = chosen[len(clean) :]
    print(f"Clean (all)                     {summary(clean)}")
    if added:
        print(f"Noisy, best PESQ first          {summary(added)}  (PESQ >= {added[-1]['quality_pesq']:.2f})")
    dev = dev_shows(chosen, args.seed)
    for o in chosen:
        o["split"] = "dev" if o["show"] in dev else "train"
    # test-set isolation, checked in code on the final manifest (docs/architecture.md section 3.2)
    bad = [o["id"] for o in chosen if not isolated(o, excl)]
    assert not bad, f"{len(bad)} clips overlap the 0.4 held-out set, e.g. {bad[:3]}"
    assert len({o["id"] for o in chosen}) == len(chosen)
    chosen.sort(key=lambda o: (o["split"], o["show"], o["id"]))
    write_jsonl(root / "najdi" / "manifest.jsonl", chosen)
    for split in ("train", "dev"):
        print(f"{split:5}                           {summary([o for o in chosen if o['split'] == split])}")
    g = Counter()
    for o in chosen:
        g[o["gender"]] += o["duration_s"] / 3600
    print("hours by gender:", {k: round(v, 1) for k, v in g.items()})
    print("dev shows:", sorted(dev))
    print("->", root / "najdi" / "manifest.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select", "audio", "cut", "quality", "final"])
    ap.add_argument("--root", default="~/sada", help="folder with SADA's train/valid/test.csv")
    ap.add_argument("--exclusion", default=str(REPO / "outputs" / "heldout" / "exclusion.json"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--hours", type=float, default=25.0, help="target hours of the final manifest")
    ap.add_argument("--min-pesq", type=float, default=1.0, help="drop clips below this SQUIM PESQ estimate")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    globals()[f"cmd_{args.command}"](root, args)


if __name__ == "__main__":
    sys.exit(main())
