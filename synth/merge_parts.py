"""Task 1.2: merge hand/LLM-written sentence parts into outputs/synthetic/sentences.jsonl.

  python synth/merge_parts.py --source claude-opus-5.5

Reads outputs/synthetic/parts/*.jsonl ({"text", "topic"} per line), drops sentences with Latin
letters, digits, diacritics, or fewer than 3 / more than 30 words, removes duplicates, and assigns
ids. Appends to an existing sentences.jsonl, so ids stay stable across merges.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voices import ROOT  # noqa: E402

SYN = ROOT / "outputs" / "synthetic"
PARTS = SYN / "parts"
OUT = SYN / "sentences.jsonl"
BAD = re.compile(r"[A-Za-z0-9٠-٩ً-ْ]")  # Latin, digits, Arabic digits, tashkeel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="who wrote the text, e.g. claude-opus-5.5 or gpt-5.5")
    args = ap.parse_args()

    rows = [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []
    seen = {r["text"] for r in rows}
    kept, dropped, dup = [], 0, 0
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
            kept.append({"text": t, "topic": r.get("topic"), "text_source": args.source, "part": part.stem})
    with OUT.open("a") as f:
        for i, r in enumerate(kept, len(rows) + 1):
            f.write(json.dumps({"id": f"syn_{i:06d}", **r}, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in rows + kept)
    print(f"+{len(kept)} sentences ({dropped} dropped by checks, {dup} duplicates)")
    print(f"total {len(rows) + len(kept):,} sentences, {chars:,} chars ≈ {chars / 12 / 3600:.2f} h at 12 chars/s")


if __name__ == "__main__":
    main()
