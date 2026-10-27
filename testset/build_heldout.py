"""Task 0.4: build the held-out Najdi test set from SADA (standard library only; runs on the storage server).

  scp testset/build_heldout.py nsa@192.168.1.134:~/sada/ && ssh nsa@192.168.1.134
  cd ~/sada
  python3 build_heldout.py select       # -> heldout/selection.jsonl (items + their reference clips), stats
  python3 build_heldout.py audio        # download the episode files not yet on disk
  python3 build_heldout.py cut          # -> heldout/clips/*.wav, test.jsonl, refs.jsonl, exclusion.json
Then copy heldout/ to the machine that evaluates (outputs/heldout/) and record the sha256 of test.jsonl.

What the set is (docs/evaluation-plan.md, docs/architecture.md section 3.1):
- Real Najdi speech: SADA segments labelled SpeakerDialect=Najdi, Clean audio, one speaker, 3-12 s,
  with a hand transcript (GroundTruthText as `text`, ProcessedText kept as `text_processed`).
- Held out by TV show, chosen by design (HELDOUT_SHOWS): everyday-conversation genres only (drama,
  family/comedy, social/majlis), shows with female speakers, and not the largest training shows, so 1.1
  keeps most of SADA's Najdi hours. Left out on purpose: kids' shows, game shows (host style), history
  drama (older register), documentaries, awareness and cooking programmes. Every SADA name variant of a
  show is held out (SADA spells some shows two ways). SADA speaker IDs are only unique within an episode
  file, so a speaker-level split is not possible; whole shows are held out instead.
  exclusion.json lists the shows, speakers and segment IDs that 1.1 and every training manifest exclude.
- Equal quota per show (TARGET items / number of shows), at most PER_SPEAKER items per speaker, and
  speakers taken alternately female / male within each show, so no show or gender dominates.
- Each item has one fixed voice reference: another Clean segment of the same speaker in the same episode,
  REF_MIN_S-REF_MAX_S long (refs.jsonl, the eval pipeline's reference format). Items without one are dropped.
- A native speaker then reviews every item (keep / drop: not Najdi speech, poetry, music, wrong
  transcript); drops go in DROPPED with a reason. `select` ignores DROPPED, so it still reproduces the
  reviewed draft; `cut` leaves the dropped items out (no redraw: every frozen item was reviewed).
- emotion / emotion_src are null: SADA has no emotion labels; manual labels are a later 0.4 step.
  text_norm is null until the 1.6 normalizer exists.
Source of record: Kaggle sdaiancai/sada2022 v23, CC BY-NC-SA 4.0.
"""

import argparse
import csv
import io
import json
import random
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
# show: (genre, every SADA spelling of its name)
HELDOUT_SHOWS = {
    "دمعة عمر": ("drama", ("دمعة عمر",)),
    "غلطة نوف": ("drama", ("غلطة نوف",)),
    "طعم الأيام": ("drama", ("طعم الأيام",)),
    "قلوب من ورق": ("drama", ("قلوب من ورق",)),
    "عيادة سكنية": ("drama", ("عيادة سكنية",)),
    "عائلة أبو رويشد": ("comedy", ("عائلة أبو رويشد",)),
    "عائلة الدكتور سعود": ("comedy", ("عائلة الدكتور سعود",)),
    "شير شات": ("comedy", ("شير شات", "شير شاتشير شات")),
    "اخواني اخواتي": ("comedy", ("اخواني اخواتي",)),
    "حالتنا حالة": ("comedy", ("حالتنا حالة",)),
    "الناس للناس": ("social", ("الناس للناس",)),
    "حديث المجالس": ("social", ("حديث المجالس", "حديث المجالس بمناسبة مرور")),
    "برنامج اخر الأسبوع": ("social", ("برنامج اخر الأسبوع",)),
}
ALIAS = {a: show for show, (_, names) in HELDOUT_SHOWS.items() for a in names}
TARGET = 240  # before the native review drops items
MIN_S, MAX_S = 3.0, 12.0  # test items: long enough to judge, short enough for every TTS
REF_MIN_S, REF_MAX_S = 6.0, 15.0  # voice references: long enough for zero-shot cloning
PER_SPEAKER = 4
DROPPED = {  # sada segment id -> reason, from the native review of draft 2 (2026-10-27)
    "6k_v2ms_SBA_635_segmented_2-seg_27_910-31_430": "other (no detail recorded)",
    "6k_v2ms_SBA_430_segmented_1-seg_181_960-187_070": "other (no detail recorded)",
    "6k_v2ms_SBA_771_segmented_2-seg_104_520-109_320": "transcript does not match",
    "6k_v2ms_SBA_1871_segmented_0-seg_66_620-72_130": "other (no detail recorded)",
    "6k_v2ms_SBA_1871_segmented_0-seg_132_120-135_760": "other (no detail recorded)",
    "6k_v2ms_SBA_311_segmented_0-seg_567_310-571_970": "other (no detail recorded)",
    "6k_v2ms_SBA_246_segmented_2-seg_214_110-222_270": "other (no detail recorded)",
    "6k_v2ms_SBA_1871_segmented_0-seg_313_850-322_960": "other (no detail recorded)",
    "6k_v2ms_SBA_1871_segmented_0-seg_359_200-364_820": "other (no detail recorded)",
    "6k_v2ms_SBA_482_segmented_0-seg_583_240-587_770": "other (no detail recorded)",
    "6k_v2ms_SBA_482_segmented_0-seg_355_710-366_160": "other (no detail recorded)",
    "6k_v2ms_SBA_482_segmented_0-seg_323_750-332_050": "other (no detail recorded)",
    "6k_v2ms_SBA_311_segmented_0-seg_471_590-475_160": "music or noise",
    "6k_v2ms_SBA_227_segmented_1-seg_43_420-46_480": "music or noise",
    "6k_v_SBA_1352_1-seg_334_990-340_480": "other (no detail recorded)",
    "6k_v_SBA_1352_1-seg_232_650-235_800": "other (no detail recorded)",
    "6k_v_SBA_1352_1-seg_142_050-145_840": "other (no detail recorded)",
    "6k_v_SBA_334_4-seg_278_540-282_220": "other (no detail recorded)",
    "6k_v_SBA_334_4-seg_232_670-235_850": "other (no detail recorded)",
    "6k_v_SBA_1352_2-seg_153_170-157_740": "other (no detail recorded)",
    "6k_v_SBA_1635_1-seg_168_980-172_270": "not reviewed before the freeze",
    "6k_v_SBA_589_2-seg_24_210-30_140": "other (no detail recorded)",
    "6k_v_SBA_691_2-seg_180_741-184_641": "not reviewed before the freeze",
    "6k_v_SBA_589_0-seg_373_470-378_090": "other (no detail recorded)",
    "6k_v_SBA_589_0-seg_399_150-406_170": "other (no detail recorded)",
    "6k_v_SBA_844_3-seg_313_930-317_240": "other (no detail recorded)",
    "6k_v_SBA_844_3-seg_285_610-289_140": "other (no detail recorded)",
    "6k_v_SBA_1590_2-seg_554_340-557_700": "other (no detail recorded)",
    "6k_v_SBA_589_2-seg_18_340-24_150": "other (no detail recorded)",
    "6k_v_SBA_1590_0-seg_206_710-211_050": "other (no detail recorded)",
    "6k_v_SBA_853_0-seg_294_430-302_580": "other (no detail recorded)",
    "6k_v_SBA_710_1-seg_149_830-154_430": "other (no detail recorded)",
    "6k_v_SBA_853_0-seg_3_580-13_360": "other (no detail recorded)",
    "6k_v_SBA_1418_1-seg_127_660-131_600": "other (no detail recorded)",
    "6k_v_SBA_468_0-seg_561_850-565_800": "other (no detail recorded)",
    "6k_v_SBA_1617_1-seg_174_300-178_260": "other (no detail recorded)",
    "6k_v_SBA_1617_1-seg_295_180-298_320": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA_788_0-seg_493_846-505_170": "other (no detail recorded)",
    "6k_v_SBA_788_0-seg_484_817-490_067": "other (no detail recorded)",
    "6k_v_SBA_1092_1-seg_11_800-17_470": "other (no detail recorded)",
    "6k_v2ms_SBA_1028_segmented_1-seg_232_520-237_320": "not reviewed before the freeze",
    "6k_v_SBA_1472_1-seg_329_362-333_195": "transcript does not match",
    "6k_v_SBA_1472_1-seg_157_460-169_292": "other (no detail recorded)",
    "6k_v_SBA_1472_1-seg_87_944-93_678": "other (no detail recorded)",
    "6k_v_SBA_306_0-seg_537_650-545_600": "other (no detail recorded)",
    "6k_SBA_58_1-seg_50_550-57_120": "not reviewed before the freeze",
    "6k_SBA_59_1-seg_278_839-282_059": "other (no detail recorded)",
    "6k_SBA_59_1-seg_282_659-286_099": "transcript does not match",
    "6k_SBA_61_2-seg_81_330-88_650": "not Najdi speech (MSA, presenter)",
    "6k_SBA_61_2-seg_91_840-100_110": "not Najdi speech (MSA, presenter)",
    "6k_SBA_58_2-seg_72_152-75_885": "not reviewed before the freeze",
    "6k_v_SBA_49_1-seg_135_999-141_599": "other (no detail recorded)",
    "6k_v_SBA_49_1-seg_51_204-55_204": "other (no detail recorded)",
    "6k_v_SBA_49_1-seg_315_835-321_730": "transcript does not match",
    "6k_v_SBA_49_1-seg_527_190-531_340": "other (no detail recorded)",
    "6k_v_SBA3_2427_2-seg_405_210-413_000": "transcript does not match",
    "6k_v_SBA3_2514_3-seg_110_830-116_360": "music or noise",
    "6k_v_SBA3_2736_0-seg_318_650-324_620": "other (no detail recorded)",
    "6k_v_SBA3_2736_0-seg_90_710-102_590": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_0-seg_559_780-564_390": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_0-seg_530_900-536_180": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_0-seg_317_460-320_890": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_0-seg_551_300-558_990": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2427_0-seg_78_290-83_400": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2427_0-seg_90_090-93_780": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2427_0-seg_248_110-253_630": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2427_0-seg_95_260-103_010": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_2-seg_98_360-102_120": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA3_2416_2-seg_357_460-360_640": "transcript does not match",
    "6k_v_SBA3_2428_0-seg_505_150-511_230": "not Najdi speech (MSA, presenter)",
    "6k_v_SBA2_2346_2-seg_18_500-21_990": "poetry or recitation",
    "6k_v_SBA2_2034_2-seg_216_720-221_770": "not Najdi speech (MSA, presenter)",
}
SEED = 4


def download(name, dest):
    """One dataset file; Kaggle may serve it zipped. Resumable by file."""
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
                try:
                    r["_len"] = float(r["SegmentLength"])
                except ValueError:
                    continue
                r["_csv"] = name
                r["_speaker"] = f"{r['FileName']}|{r['Speaker']}"  # unique only within an episode file
                yield r


def clean(r, lo, hi):
    return (
        r["SpeakerDialect"] == "Najdi"
        and r["Environment"].split(" -- ")[0] == "Clean"
        and r["Speaker"].strip()
        and (r["ProcessedText"] or "").strip()
        and lo <= r["_len"] <= hi
    )


def interleave(speakers, by_speaker):
    """Speakers ordered female, male, female, ... (each group shuffled by the caller)."""
    f = [k for k in speakers if by_speaker[k][0]["SpeakerGender"] == "Female"]
    m = [k for k in speakers if by_speaker[k][0]["SpeakerGender"] != "Female"]
    out = []
    for i in range(max(len(f), len(m))):
        out += f[i : i + 1] + m[i : i + 1]
    return out


def cmd_select(root, args):
    rng = random.Random(SEED)
    all_rows = [r for r in rows(root) if r["ShowName"] in ALIAS]
    missing = set(HELDOUT_SHOWS) - {ALIAS[r["ShowName"]] for r in all_rows}
    if missing:
        raise SystemExit(f"shows not found in the SADA metadata: {sorted(missing)}")
    by_speaker, per_show = defaultdict(list), defaultdict(list)
    for r in all_rows:
        if clean(r, MIN_S, REF_MAX_S):
            by_speaker[r["_speaker"]].append(r)
    for spk in sorted(by_speaker):
        per_show[ALIAS[by_speaker[spk][0]["ShowName"]]].append(spk)
    quota = -(-args.target // len(HELDOUT_SHOWS))
    items = []
    for show in HELDOUT_SHOWS:
        speakers = per_show.get(show, [])
        rng.shuffle(speakers)
        taken = []
        for spk in interleave(speakers, by_speaker):
            segs = sorted(by_speaker[spk], key=lambda r: r["SegmentID"])
            rng.shuffle(segs)
            refs = [r for r in segs if REF_MIN_S <= r["_len"] <= REF_MAX_S]
            if not refs:
                continue
            ref = refs[0]
            cands = [r for r in segs if r is not ref and MIN_S <= r["_len"] <= MAX_S][: args.per_speaker]
            taken += [(r, ref) for r in cands[: quota - len(taken)]]
            if len(taken) >= quota:
                break
        items += taken
    out = [
        {
            "id": f"sada_{r['SegmentID']}",
            "segment": r["SegmentID"],
            "file": r["FileName"],
            "start": float(r["SegmentStart"]),
            "end": float(r["SegmentEnd"]),
            "text": r["GroundTruthText"].strip() or r["ProcessedText"].strip(),
            "text_processed": r["ProcessedText"].strip(),
            "speaker_id": f"sada:{r['_speaker']}",
            "gender": r["SpeakerGender"],
            "age": r["SpeakerAge"].split(" -- ")[0],
            "show": ALIAS[r["ShowName"]],
            "genre": HELDOUT_SHOWS[ALIAS[r["ShowName"]]][0],
            "category": r["Category"],
            "sada_csv": r["_csv"],
            "ref_segment": ref["SegmentID"],
            "ref_file": ref["FileName"],
            "ref_start": float(ref["SegmentStart"]),
            "ref_end": float(ref["SegmentEnd"]),
            "ref_text": ref["GroundTruthText"].strip() or ref["ProcessedText"].strip(),
        }
        for r, ref in items
    ]
    (root / "heldout").mkdir(exist_ok=True)
    with open(root / "heldout" / "selection.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    # everything 1.1 must exclude: whole shows, plus their speakers and segments as a code-level check
    excl = {
        "shows": sorted(ALIAS),
        "speakers": sorted({r["_speaker"] for r in all_rows}),
        "segments": sorted({r["SegmentID"] for r in all_rows}),
        "note": "Task 0.4 held-out shows: exclude every SADA segment of these shows from training.",
    }
    (root / "heldout" / "exclusion.json").write_text(json.dumps(excl, ensure_ascii=False, indent=1))
    hours = sum(o["end"] - o["start"] for o in out) / 3600
    print(f"{len(out)} items, {hours:.2f} h, {len({o['speaker_id'] for o in out})} speakers, "
          f"{len({o['show'] for o in out})} shows, {len({o['file'] for o in out} | {o['ref_file'] for o in out})} episode files")  # fmt: skip
    print("gender:", dict(Counter(o["gender"] for o in out)), "| age:", dict(Counter(o["age"] for o in out)))
    print("per show:", dict(Counter(o["show"] for o in out).most_common()))
    print("per genre:", dict(Counter(o["genre"] for o in out)))
    print(f"excluded from training: {len(excl['shows'])} shows, {len(excl['speakers'])} speakers, "
          f"{len(excl['segments'])} segments")  # fmt: skip


def selection(root):
    path = root / "heldout" / "selection.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def cmd_audio(root, args):
    files = sorted({o[k] for o in selection(root) for k in ("file", "ref_file")})
    todo = [f for f in files if not (root / "audio" / f).exists()]
    print(f"{len(files)} episode files, {len(files) - len(todo)} present, {len(todo)} to download", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(download, f, root / "audio" / f): f for f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001 - log and continue; rerun to retry
                print(f"{futs[fut]}: {e!r}", flush=True)
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} files", flush=True)


def cut(src, start, end, dest):
    with wave.open(str(src)) as w:
        sr, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        w.setpos(int(start * sr))
        frames = w.readframes(int((end - start) * sr))
    with wave.open(str(dest), "wb") as d:
        d.setnchannels(ch)
        d.setsampwidth(width)
        d.setframerate(sr)
        d.writeframes(frames)


def cmd_cut(root, args):
    out_dir = root / "heldout" / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    test, refs, missing = [], [], 0
    for o in selection(root):
        if o["segment"] in DROPPED:
            continue
        src, ref_src = root / "audio" / o["file"], root / "audio" / o["ref_file"]
        if not (src.exists() and ref_src.exists()):
            missing += 1
            continue
        for seg, s, e, f in ((o["segment"], o["start"], o["end"], src), (o["ref_segment"], o["ref_start"], o["ref_end"], ref_src)):  # fmt: skip
            dest = out_dir / f"{seg}.wav"
            if not dest.exists():
                cut(f, s, e, dest)
        test.append({
            "id": o["id"], "audio_path": f"clips/{o['segment']}.wav", "text": o["text"], "text_norm": None,
            "text_processed": o["text_processed"], "speaker_id": o["speaker_id"], "source": "sada",
            "duration_s": round(o["end"] - o["start"], 3), "emotion": None, "emotion_src": None,
            "split": "test_heldout", "gender": o["gender"], "age": o["age"], "show": o["show"], "genre": o["genre"],
            "category": o["category"], "sada_segment": o["segment"], "sada_csv": o["sada_csv"],
        })  # fmt: skip
        refs.append({"id": o["id"], "ref_id": f"sada_{o['ref_segment']}", "ref_audio": f"clips/{o['ref_segment']}.wav",
                     "ref_text": o["ref_text"]})  # fmt: skip
    for name, data in (("test.jsonl", test), ("refs.jsonl", refs)):
        with open(root / "heldout" / name, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(test)} test items + references -> {root / 'heldout'} ({missing} skipped: episode not downloaded)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select", "audio", "cut"])
    ap.add_argument("--root", default="~/sada")
    ap.add_argument("--per-speaker", type=int, default=PER_SPEAKER)
    ap.add_argument("--target", type=int, default=TARGET)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    {"select": cmd_select, "audio": cmd_audio, "cut": cmd_cut}[args.command](root, args)


if __name__ == "__main__":
    main()
