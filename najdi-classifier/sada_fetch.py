"""Task 3.1: fetch the SADA subset for the Najdi dialect classifier (standard library only).

Runs on the storage server (SADA is ~77 GB; we only download the episodes we need):
  python3 sada_fetch.py meta  --root ~/sada                    # README + train/valid/test CSVs
  python3 sada_fetch.py stats --root ~/sada                    # segments, hours and shows per dialect
  python3 sada_fetch.py select --root ~/sada [--per-class 1500 --per-show 60]
  python3 sada_fetch.py audio --root ~/sada [--workers 4]      # episodes used by the selection
  python3 sada_fetch.py cut   --root ~/sada                    # segments -> clips/<SegmentID>.wav + clips.jsonl
  python3 sada_fetch.py extra --root ~/sada --env Music,Noisy  # more MSA shows -> selection_extra.jsonl
  python3 sada_fetch.py audio --selection selection_extra.jsonl && python3 sada_fetch.py cut --selection selection_extra.jsonl

Source of record: Kaggle sdaiancai/sada2022, version 23, CC BY-NC-SA 4.0 (docs/worklog/0.5.md).
extra: MSA has only 19 shows in Clean audio, so `extra` adds every usable MSA segment from other
environments (up to --per-show per show) plus the same number of segments of the other classes from the
same environments, so the environment does not predict the label. Shows keep the split they already
have; the existing selection (and features computed from it) is unchanged.
Selection: single-speaker segments with a dialect label, --env environments (default Clean), 3-15 s; at most --per-show
segments per show and dialect (taken from as few episode files as possible) so many shows are represented. Each show goes to exactly one split
(train / valid / test), so the classifier is tested on shows and speakers it never saw.
"""

import argparse
import csv
import functools
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/sdaiancai/sada2022/"
CSVS = ("train.csv", "valid.csv", "test.csv")
# Labels kept as classes; the rest of the Arabic dialects are pooled into "Other".
# Shamali and Janubi have under 30 clean segments each, so they join "Other".
CLASSES = ("Najdi", "Hijazi", "Khaliji", "ModernStandardArabic")
OTHER = ("Shamali", "Janubi", "Levantine", "Egyptian", "Iraqi", "Yemeni", "Maghrebi")
print = functools.partial(print, flush=True)  # progress shows up live in nohup logs


def download(name, dest):
    """Download one dataset file; Kaggle may serve it zipped, so unzip if needed. Resumable by file."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            # nested paths need "/" encoded as %2F, or Kaggle answers 404
            with urllib.request.urlopen(URL + urllib.request.quote(name, safe=""), timeout=300) as r:
                data = r.read()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 5:
                raise
            time.sleep(2**attempt * 2)
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(z.namelist()[0])
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return dest


def rows(root):
    for name in CSVS:
        with open(root / name, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                r["_csv"] = name
                yield r


def label(r):
    d = r["SpeakerDialect"]
    return d if d in CLASSES else "Other" if d in OTHER else None


ENVS = ("Clean",)  # set from --env; values look like "Clean -- نظيف"


def usable(r):
    try:
        length = float(r["SegmentLength"])
    except ValueError:
        return False
    return label(r) and r["Environment"].split(" -- ")[0] in ENVS and 3.0 <= length <= 15.0


def cmd_meta(root, args):
    for name in ("README.md", *CSVS):
        print(name, download(name, root / name).stat().st_size, "bytes")


def cmd_stats(root, args):
    seg, hours, shows = Counter(), Counter(), defaultdict(set)
    useg, uhours, ushows = Counter(), Counter(), defaultdict(set)
    for r in rows(root):
        d = r["SpeakerDialect"]
        seg[d] += 1
        hours[d] += float(r["SegmentLength"] or 0) / 3600
        shows[d].add(r["ShowName"])
        if usable(r):
            c = label(r)
            useg[c] += 1
            uhours[c] += float(r["SegmentLength"]) / 3600
            ushows[c].add(r["ShowName"])
    print(f"{'dialect':24}{'segments':>10}{'hours':>9}{'shows':>7}")
    for d, n in seg.most_common():
        print(f"{d:24}{n:>10,}{hours[d]:>9.1f}{len(shows[d]):>7}")
    print(f"\nusable for the classifier ({'/'.join(ENVS)}, single labelled speaker, 3-15 s):")
    for c, n in useg.most_common():
        print(f"{c:24}{n:>10,}{uhours[c]:>9.1f}{len(ushows[c]):>7}")


def split_shows(shows, rng, valid=0.15, test=0.15):
    shows = sorted(shows)
    rng.shuffle(shows)
    n = len(shows)
    nt, nv = max(1, round(n * test)), max(1, round(n * valid))
    return {s: ("test" if i < nt else "valid" if i < nt + nv else "train") for i, s in enumerate(shows)}


def pool_for(by, c, per_show, rng):
    """Segments of class c: at most per_show per show, filled file by file (fewer episode files to fetch)."""
    pool = []
    for (cl, _show), rs in sorted(by.items()):
        if cl != c:
            continue
        files = defaultdict(list)
        for r in rs:
            files[r["FileName"]].append(r)
        order = sorted(files)
        rng.shuffle(order)
        taken = []
        for fname in order:
            taken += files[fname]
            if len(taken) >= per_show:
                break
        pool += taken[:per_show]
    rng.shuffle(pool)
    return pool


def row_out(r, split):
    return {
        "id": r["SegmentID"],
        "file": r["FileName"],
        "start": float(r["SegmentStart"]),
        "end": float(r["SegmentEnd"]),
        "dialect": r["SpeakerDialect"],
        "label": label(r),
        "show": r["ShowName"],
        "split": split[r["ShowName"]],
        "gender": r["SpeakerGender"],
        "text": r["ProcessedText"],
        "sada_csv": r["_csv"],
        "env": r["Environment"].split(" -- ")[0],
    }


def write_selection(root, name, out):
    with open(root / name, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    files = sorted({o["file"] for o in out})
    print(f"{len(out)} segments from {len(files)} episode files -> {root / name}")


def cmd_select(root, args):
    rng = random.Random(args.seed)
    by = defaultdict(list)
    for r in rows(root):
        if usable(r):
            by[(label(r), r["ShowName"])].append(r)
    all_shows = sorted({s for _, s in by})
    split = split_shows(all_shows, rng)  # one split per show, shared by every class
    chosen = []
    for c in (*CLASSES, "Other"):
        pool = pool_for(by, c, args.per_show, rng)[: args.per_class]
        chosen += pool
        n = Counter(split[r["ShowName"]] for r in pool)
        print(
            f"{c:22}{len(pool):>6} segments, {len({r['ShowName'] for r in pool}):>3} shows "
            f"(train {n['train']}, valid {n['valid']}, test {n['test']})"
        )
    write_selection(root, "selection.jsonl", [row_out(r, split) for r in chosen])


def cmd_extra(root, args):
    rng = random.Random(args.seed + 1)
    main = selection(root, "selection.jsonl")
    taken, split = {o["id"] for o in main}, {o["show"]: o["split"] for o in main}
    by = defaultdict(list)
    for r in rows(root):
        if usable(r) and r["SegmentID"] not in taken:
            by[(label(r), r["ShowName"])].append(r)
    new_shows = sorted({s for _, s in by} - set(split))
    split |= split_shows(new_shows, rng) if new_shows else {}  # unseen shows get their own split
    msa = pool_for(by, "ModernStandardArabic", args.per_show, rng)
    others = ("Najdi", "Hijazi", "Khaliji", "Other")
    chosen = list(msa)
    for c in others:  # same environments for the other classes, so noise or music does not mean "MSA"
        chosen += pool_for(by, c, args.per_show, rng)[: len(msa) // len(others)]
    for c in (*CLASSES, "Other"):
        pool = [r for r in chosen if label(r) == c]
        n = Counter(split[r["ShowName"]] for r in pool)
        print(
            f"{c:22}{len(pool):>6} segments, {len({r['ShowName'] for r in pool}):>3} shows "
            f"(train {n['train']}, valid {n['valid']}, test {n['test']})"
        )
    print(f"{len(new_shows)} shows not in the main selection")
    write_selection(root, "selection_extra.jsonl", [row_out(r, split) for r in chosen])


def selection(root, name):
    return [json.loads(l) for l in (root / name).read_text(encoding="utf-8").splitlines()]


def cmd_audio(root, args):
    files = sorted({o["file"] for o in selection(root, args.selection)})
    todo = [f for f in files if not (root / "audio" / f).exists()]
    print(f"{len(files)} episode files, {len(files) - len(todo)} present, {len(todo)} to download")
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(download, f, root / "audio" / f): f for f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - log and continue; rerun to retry
                print(f"{futs[fut]}: {e!r}")
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} files")


def cmd_cut(root, args):
    out_dir = root / "clips"
    out_dir.mkdir(exist_ok=True)
    sel = selection(root, args.selection)
    by_file = defaultdict(list)
    for o in sel:
        by_file[o["file"]].append(o)
    manifest, missing = [], 0
    for fname, segs in sorted(by_file.items()):
        src = root / "audio" / fname
        if not src.exists():
            missing += len(segs)
            continue
        with wave.open(str(src)) as w:
            sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            for o in segs:
                dest = out_dir / f"{o['id']}.wav"
                if not dest.exists():
                    w.setpos(int(o["start"] * sr))
                    frames = w.readframes(int((o["end"] - o["start"]) * sr))
                    with wave.open(str(dest), "wb") as d:
                        d.setnchannels(ch)
                        d.setsampwidth(width)
                        d.setframerate(sr)
                        d.writeframes(frames)
                manifest.append(
                    {**o, "audio_path": f"clips/{dest.name}", "duration_s": round(o["end"] - o["start"], 3)}
                )
    name = args.selection.replace("selection", "clips")  # selection_extra.jsonl -> clips_extra.jsonl
    with open(root / name, "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"{len(manifest)} clips in {out_dir} -> {name}, {missing} segments skipped (episode not downloaded)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["meta", "stats", "select", "extra", "audio", "cut"])
    ap.add_argument("--selection", default="selection.jsonl", help="selection file for audio / cut")
    ap.add_argument("--root", default="~/sada")
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--per-show", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--env", default="Clean", help="comma-separated environments to keep (Clean, Music, Noisy, Car)")
    args = ap.parse_args()
    global ENVS
    ENVS = tuple(args.env.split(","))
    root = Path(args.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{args.command}"](root, args)


if __name__ == "__main__":
    sys.exit(main())
