"""Task 1.2: Najdi phoneme inventory and coverage report for phoneme-balanced scripts.

  python synth/phonemes.py outputs/synthetic_drmohammed/sentences.jsonl [--min 60]

Transcription format (field "phonemes"): IPA phonemes separated by spaces, words separated by " | ".
Geminates are written twice ("t t"), long vowels with ː ("aː"). Example:
  وش علومك  ->  w ʃ | ʕ l uː m a k
The inventory is a working set for this project (to be confirmed by the 1.6 normalizer / G2P work);
transcriptions written by an LLM must be spot-checked by a native Najdi speaker.
"""

import argparse
import json
import sys
from collections import Counter

# hand-laid table: keep the formatter from putting one item per line
# fmt: off
CONSONANTS = [
    "ʔ", "b", "t", "θ", "dʒ", "ħ", "x", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "ðˤ", "tˤ",
    "ʕ", "ɣ", "f", "q", "g", "k", "tʃ", "l", "m", "n", "h", "w", "j",
]
# fmt: on
# Najdi notes: ق is usually g (q in formal/religious words); ض and ظ merge to ðˤ;
# ك can be tʃ next to front vowels for some speakers; ay/aw become eː/oː.
VOWELS = ["a", "i", "u", "aː", "iː", "uː", "eː", "oː"]
INVENTORY = set(CONSONANTS + VOWELS)


def parse(phonemes):
    """Return the phoneme list (word boundaries dropped) and any unknown symbols."""
    seq, bad = [], []
    for word in phonemes.split("|"):
        for p in word.split():
            (seq if p in INVENTORY else bad).append(p)
    return seq, bad


def report(rows, minimum):
    uni, di, bad = Counter(), Counter(), Counter()
    for r in rows:
        seq, b = parse(r.get("phonemes", ""))
        uni.update(seq)
        di.update(zip(seq, seq[1:], strict=False))  # neighbouring pairs
        bad.update(b)
    print(f"{len(rows):,} sentences, {sum(uni.values()):,} phonemes, {len(di):,} distinct diphones")
    for group, items in (("consonants", CONSONANTS), ("vowels", VOWELS)):
        print(f"\n{group}:")
        print("  " + "  ".join(f"{p}:{uni[p]}" for p in items))
    low = [p for p in CONSONANTS + VOWELS if uni[p] < minimum]
    print(f"\nbelow {minimum}: {' '.join(f'{p}({uni[p]})' for p in low) or 'none'}")
    if bad:
        print(f"unknown symbols: {dict(bad.most_common(20))}")
    missing = sum(1 for r in rows if not r.get("phonemes"))
    if missing:
        print(f"{missing} sentences have no phonemes")
    return low, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="JSONL files with a 'phonemes' field")
    ap.add_argument("--min", type=int, default=60, help="minimum count per phoneme")
    args = ap.parse_args()
    rows = [json.loads(l) for f in args.files for l in open(f, encoding="utf-8") if l.strip()]
    _, bad = report(rows, args.min)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
