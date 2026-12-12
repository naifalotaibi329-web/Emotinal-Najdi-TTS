"""Task 2.3 side run: write the VoxCPM2 fine-tune manifests from the Dr. Mohammed set.

  python train/prepare_voxcpm.py --manifest <metadata.jsonl> --split <run_dir>/data/split.json --out <dir>

Uses the same train / dev split as the XTTS run (split.json from prepare_data.py), so all models see the
same clips. Writes <out>/train.jsonl and <out>/val.jsonl in the VoxCPM format (`audio`, `text`,
`duration`, optional `ref_audio`). A fixed share of the training rows (--ref-share, default 0.4) gets a
different clip of the same speaker as `ref_audio`, as the VoxCPM docs advise, so the model keeps learning
to follow a reference voice instead of only the training voice.
"""

import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = args.manifest.parent
    rows = {}
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = {
                    "audio": str((root / r["file_name"]).resolve()),
                    "text": r["text"].strip(),
                    "duration": float(r["duration_s"]),
                }
    split = json.loads(args.split.read_text(encoding="utf-8"))
    train_ids, dev_ids = split["train"], split["dev"]

    rng = random.Random(args.seed)
    n_ref = 0
    train = []
    for i in train_ids:
        row = dict(rows[i])
        if rng.random() < args.ref_share:
            ref = rng.choice(train_ids)
            while ref == i:
                ref = rng.choice(train_ids)
            row["ref_audio"] = rows[ref]["audio"]
            row["ref_duration"] = rows[ref]["duration"]
            n_ref += 1
        train.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("val", [rows[i] for i in dev_ids])):
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in train) / 3600
    print(f"train {len(train)} clips ({hours:.2f} h, {n_ref} with ref_audio), val {len(dev_ids)} clips -> {args.out}")


if __name__ == "__main__":
    main()
