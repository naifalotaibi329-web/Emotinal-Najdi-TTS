"""Task 1.2: merge hand/LLM-written sentence parts into outputs/synthetic/sentences.jsonl.

  python synth/merge_parts.py --source claude-opus-5.5 [--dir outputs/synthetic_drmohammed]

Reads outputs/synthetic/parts/*.jsonl ({"text", "topic"} per line), drops sentences with Latin
letters, digits, diacritics, or fewer than 3 / more than 30 words, removes exact duplicates and
near-duplicates (word-trigram Jaccard >= --near, after light normalization), and assigns ids. Appends to an existing sentences.jsonl, so ids stay stable across merges.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voices import ROOT  # noqa: E402

NORM = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "،": " ", "؟": " ", "؛": " ", ".": " ", "!": " "}
)
BAD = re.compile(r"[A-Za-z0-9٠-٩ً-ْ]")  # Latin, digits, Arabic digits, tashkeel


def shingles(text):
    w = text.translate(NORM).split()
    return {" ".join(w[i : i + 3]) for i in range(max(1, len(w) - 2))}


class NearDup:
    """Inverted index over word trigrams; flags a sentence too similar to one already kept."""

    def __init__(self, threshold):
        self.threshold, self.sets, self.index = threshold, [], {}

    def check_add(self, text):
        sh = shingles(text)
        cands = {i for g in sh for i in self.index.get(g, ())}
        for i in cands:
            other = self.sets[i]
            if len(sh & other) / len(sh | other) >= self.threshold:
                return True
        for g in sh:
            self.index.setdefault(g, []).append(len(self.sets))
        self.sets.append(sh)
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="who wrote the text, e.g. claude-opus-5.5 or gpt-5.5")
    ap.add_argument("--dir", default="outputs/synthetic", help="dataset folder containing parts/")
    ap.add_argument("--near", type=float, default=0.5, help="near-duplicate Jaccard threshold (1 = off)")
    ap.add_argument("--prefix", default="syn", help="id prefix, e.g. drm for the Dr. Mohammed set")
    args = ap.parse_args()
    syn = ROOT / args.dir
    PARTS, OUT = syn / "parts", syn / "sentences.jsonl"

    rows = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    seen = {r["text"] for r in rows}
    near = NearDup(args.near)
    for r in rows:
        near.check_add(r["text"])
    kept, dropped, dup, ndup = [], 0, 0, 0
    for part in sorted(PARTS.glob("*.jsonl")):
        for line in part.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = " ".join(r["text"].split())
            if BAD.search(t) or not 3 <= len(t.split()) <= 30:
                dropped += 1
                continue
            if t in seen:
                dup += 1
                continue
            seen.add(t)
            if near.check_add(t):
                ndup += 1
                continue
            row = {"text": t, "topic": r.get("topic"), "text_source": args.source, "part": part.stem}
            if "phonemes" in r:
                row["phonemes"] = r["phonemes"]
            kept.append(row)
    with OUT.open("a") as f:
        for i, r in enumerate(kept, len(rows) + 1):
            f.write(json.dumps({"id": f"{args.prefix}_{i:06d}", **r}, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in rows + kept)
    print(f"+{len(kept)} sentences ({dropped} dropped by checks, {dup} duplicates, {ndup} near-duplicates)")
    print(f"total {len(rows) + len(kept):,} sentences, {chars:,} chars ≈ {chars / 12 / 3600:.2f} h at 12 chars/s")


if __name__ == "__main__":
    main()
