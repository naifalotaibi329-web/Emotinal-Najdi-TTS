"""Tasks 2.2 / 2.3: turn a training manifest into the input of the Habibi-TTS (or XTTS) fine-tune.

  python train/prepare_data.py --manifest <manifest.jsonl> --out <run_dir> [--stage overfit|small|full]
  python train/prepare_data.py --manifest <manifest.jsonl> --out <run_dir> --target xtts   # XTTS side run

The manifest is the common format (docs/architecture.md section 3.1: `audio_path`, `text`, `duration_s`,
paths relative to the manifest's folder) or the Hugging Face audiofolder metadata of the 1.2 set
(`file_name` instead of `audio_path`). --stage takes a fixed-seed random subset (train/base.yaml `stages`:
`clips` or `hours`); `full` keeps everything. Writes into <run_dir>/data:
  split.json                       ids of the train and dev clips (dev: data.dev_clips, fixed seed)
  habibi/raw.arrow, duration.json  F5-TTS CustomDataset format (absolute audio paths, raw text)
  xtts/metadata_train.csv, metadata_eval.csv   (--target xtts) Coqui "coqui" format, eval = the dev clips;
                                   audio paths relative to xtts/audio_root.txt (the manifest's folder)
  summary.json                     stage, hours, clip counts, manifest sha256, Habibi vocab coverage
The same base.yaml and this script serve 2.2 and 2.3, so only the manifest differs between them (RQ2).
--target xtts uses the same filter and split (base.yaml seed and dev_clips), so XTTS trains on the same clips.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def load_rows(manifest):
    root = manifest.parent
    rows = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rel = r.get("audio_path") or r["file_name"]
            rows.append(
                {
                    "id": r["id"],
                    "audio": str((root / rel).resolve()),
                    "text": r["text"].strip(),
                    "duration_s": float(r["duration_s"]),
                    "speaker": r.get("speaker_id") or "speaker",
                }
            )
    return rows


def subset(rows, stage_cfg, seed):
    """Fixed-seed random subset by clip count or by hours (the whole set when the stage sets neither)."""
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    if "clips" in stage_cfg:
        return rows[: stage_cfg["clips"]]
    if "hours" in stage_cfg:
        out, total = [], 0.0
        for r in rows:
            if total >= stage_cfg["hours"] * 3600:
                break
            out.append(r)
            total += r["duration_s"]
        return out
    return rows


def vocab_coverage(rows, vocab_uri):
    from cached_path import cached_path

    with open(cached_path(vocab_uri), encoding="utf-8") as f:
        vocab = {line[:-1] for line in f}
    chars = [c for r in rows for c in r["text"]]
    missing = sorted({c for c in chars if c not in vocab})
    return {"chars": len(chars), "missing": missing, "missing_share": sum(c not in vocab for c in chars) / len(chars)}


def write_habibi(rows, out):
    from datasets.arrow_writer import ArrowWriter

    out.mkdir(parents=True, exist_ok=True)
    with ArrowWriter(path=str(out / "raw.arrow")) as w:
        for r in rows:
            w.write({"audio_path": r["audio"], "text": r["text"], "duration": r["duration_s"]})
        w.finalize()
    (out / "duration.json").write_text(json.dumps({"duration": [r["duration_s"] for r in rows]}))


def write_xtts(rows, path, root):
    """Coqui needs audio paths relative to one dataset root (the manifest's folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        w.writerow(["audio_file", "text", "speaker_name"])
        for r in rows:
            w.writerow([str(Path(r["audio"]).relative_to(root)), r["text"].replace("|", " "), r["speaker"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="run directory")
    ap.add_argument("--stage", default="full", help="a key of base.yaml `stages` (default full)")
    ap.add_argument("--config", default=HERE / "base.yaml", type=Path)
    ap.add_argument("--target", default="habibi", choices=["habibi", "xtts"])
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.stage not in cfg["stages"]:
        sys.exit(f"unknown stage {args.stage!r}; base.yaml has {list(cfg['stages'])}")

    rows = load_rows(args.manifest)
    n_all = len(rows)
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate ids in the manifest"
    rows = [r for r in rows if cfg["data"]["min_s"] <= r["duration_s"] <= cfg["data"]["max_s"] and r["text"]]
    rows = subset(rows, cfg["stages"][args.stage], cfg["seed"])
    missing_audio = [r["id"] for r in rows if not Path(r["audio"]).exists()]
    if missing_audio:
        sys.exit(f"{len(missing_audio)} audio files missing, e.g. {missing_audio[:3]}")

    # dev: a fixed share of the selected clips, never trained on (the overfit stage keeps a few for listening)
    n_dev = min(cfg["data"]["dev_clips"], max(1, len(rows) // 10))
    dev = set(random.Random(cfg["seed"] + 1).sample(sorted(r["id"] for r in rows), n_dev))
    train = sorted((r for r in rows if r["id"] not in dev), key=lambda r: r["id"])
    dev_rows = sorted((r for r in rows if r["id"] in dev), key=lambda r: r["id"])

    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    split = {"train": [r["id"] for r in train], "dev": [r["id"] for r in dev_rows]}
    (data / "split.json").write_text(json.dumps(split, indent=0))
    (data / "clips.json").write_text(json.dumps({r["id"]: r for r in rows}, ensure_ascii=False))
    if args.target == "xtts":
        root = args.manifest.parent.resolve()
        write_xtts(train, data / "xtts" / "metadata_train.csv", root)
        write_xtts(dev_rows, data / "xtts" / "metadata_eval.csv", root)
        (data / "xtts" / "audio_root.txt").write_text(str(root) + "\n")
    else:
        write_habibi(train, data / "habibi")

    summary = {
        "stage": args.stage,
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "clips_in_manifest": n_all,
        "clips_selected": len(rows),
        "train_clips": len(train),
        "train_hours": round(sum(r["duration_s"] for r in train) / 3600, 3),
        "dev_clips": len(dev_rows),
        "dev_hours": round(sum(r["duration_s"] for r in dev_rows) / 3600, 3),
        "speakers": len({r["speaker"] for r in rows}),
        "target": args.target,
    }
    if args.target == "habibi":
        summary["habibi_vocab"] = vocab_coverage(rows, cfg["habibi"]["vocab"])
    (data / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.target == "habibi" and summary["habibi_vocab"]["missing_share"] > 0.001:
        print("WARNING: more than 0.1% of characters are not in the Habibi vocabulary (they train as 'unknown')")


if __name__ == "__main__":
    main()
