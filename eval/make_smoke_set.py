"""Task 3.1: build a tiny smoke-test set to check the evaluation pipeline end to end.

  python eval/make_smoke_set.py                 # 20 items from the 1.2 Dr. Mohammed set
  python eval/make_smoke_set.py --n 5 --seed 1

NOT the held-out test set (that is task 0.4). These clips come from the 1.2 training data, so scores
on them only show that the pipeline runs; never report them as results.
Each test item gets one fixed reference clip of the same speaker (the voice prompt), drawn from a
disjoint pool so no item is its own prompt. `ref_extra` lists more clips of that speaker, up to
--extra-ref-seconds in total; only systems that set "extra_refs" use them (a side experiment).
Output (git-ignored): outputs/eval/smoke/test.jsonl and outputs/eval/smoke/refs.jsonl.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, ROOT, read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="outputs/synthetic_drmohammed", help="dataset folder with manifest.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--extra-ref-seconds", type=float, default=20.0, help="main + extra reference audio per item")
    ap.add_argument("--out", default=str(EVAL_OUT / "smoke"))
    args = ap.parse_args()

    src = ROOT / args.source
    rows = [r for r in read_jsonl(src / "manifest.jsonl") if (src / r["audio_path"]).exists()]
    if not rows:
        sys.exit(f"No clips found under {src}")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    test = [r for r in rows if 2.0 <= r["duration_s"] <= 10.0][: args.n]
    taken = {r["id"] for r in test}
    pool = [r for r in rows if r["id"] not in taken and 5.0 <= r["duration_s"] <= 10.0]

    refs = []
    for t in test:
        same = [p for p in pool if p["speaker_id"] == t["speaker_id"]]
        if not same:
            sys.exit(f"No reference clip for speaker {t['speaker_id']}")
        ref = same[len(refs) % len(same)]
        refs.append({"id": t["id"], "ref_id": ref["id"], "ref_audio": ref["audio_path"], "ref_text": ref["text"]})
    for r, t in zip(refs, test):
        same = [p for p in pool if p["speaker_id"] == t["speaker_id"] and p["id"] != r["ref_id"]]
        total, extra = next(p["duration_s"] for p in pool if p["id"] == r["ref_id"]), []
        for p in same:
            if total >= args.extra_ref_seconds:
                break
            extra.append(p["audio_path"])
            total += p["duration_s"]
        r["ref_extra"] = extra
    test = [{**t, "split": "smoke"} for t in test]

    out = Path(args.out)
    write_jsonl(out / "test.jsonl", test)
    write_jsonl(out / "refs.jsonl", refs)
    print(f"{len(test)} test items, {sum(t['duration_s'] for t in test):.1f} s, from {src.relative_to(ROOT)}")
    print(f"Wrote {out / 'test.jsonl'} and {out / 'refs.jsonl'}")


if __name__ == "__main__":
    main()
