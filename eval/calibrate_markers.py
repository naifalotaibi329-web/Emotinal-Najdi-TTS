"""Task 3.1: check the Najdi marker scorer (eval/markers.py) on clips with known pronunciation.

  eval/.venv/bin/python eval/calibrate_markers.py                    # 1.2 Dr. Mohammed recordings
  eval/.venv/bin/python eval/calibrate_markers.py kit                # recording sheet for a native speaker
  eval/.venv/bin/python eval/calibrate_markers.py native --dir ~/najdi_recordings

1.2 check (default): slots are built automatically from the 911 phoneme-labelled 1.2 sentences (words
align one-to-one with the "|" groups): a word with one ق and one /g/ gets {QAF:g/q}; one ق and one /q/
gets {QAF_Q:q/g} (the label keeps q); likewise ك + /tʃ/ -> {KAF:tʃ,ts/k}, ث + /θ/ -> {THETA:θ/t},
ذ + /ð/ -> {DHAL:ð/d}, ج + /dʒ/ -> {JIM:dʒ/j}, ي + /eː/ -> {DIPH:eː/a+j}, و + /oː/ -> {DIPH:oː/a+w}.
The labelled variant is first, so "agrees" is the share of slots where the recognizer agrees with the
label. On ElevenLabs audio that mixes label, rendering and recognizer errors.

native (the real calibration): a native Najdi speaker reads the kit's marker sentences twice, once in
Najdi (<id>_najdi.wav) and once in MSA (<id>_msa.wav). A working scorer gives a high Najdi share on the
Najdi readings and a low one on the MSA readings, per feature.
Output: outputs/eval/markers_calib/<name>.md and <name>.jsonl
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, ROOT, read_jsonl, write_jsonl  # noqa: E402
from markers import MarkerScorer  # noqa: E402
from metrics import load_audio  # noqa: E402

RULES = [  # feature, letter, labelled phoneme, slot body
    ("QAF", "ق", "g", "g/q"),
    ("QAF_Q", "ق", "q", "q/g"),
    ("KAF", "ك", "tʃ", "tʃ,ts/k"),
    ("THETA", "ث", "θ", "θ/t"),
    ("DHAL", "ذ", "ð", "ð/d"),
    ("JIM", "ج", "dʒ", "dʒ/j"),
    ("DIPH", "ي", "eː", "eː/a+j"),
    ("DIPH", "و", "oː", "oː/a+w"),
]


def slotted(text, phonemes):
    """Phoneme string with slots, or None if the sentence gets none."""
    words, groups = text.split(), [g.split() for g in phonemes.split("|")]
    if len(words) != len(groups):
        return None
    n = 0
    for w, g in zip(words, groups, strict=True):
        for feat, letter, ph, body in RULES:
            if w.count(letter) == 1 and g.count(ph) == 1 and not (feat == "QAF" and "q" in g):
                i = g.index(ph)
                g[i] = f"{{{feat}:{body}}}"
                n += 1
                break  # one slot per word keeps the variants independent
    return " | ".join(" ".join(g) for g in groups) if n else None


KIT = [
    "nm_001",
    "nm_002",
    "nm_005",
    "nm_007",
    "nm_008",
    "nm_009",
    "nm_011",
    "nm_016",
    "nm_018",
    "nm_022",
    "nm_025",
    "nm_029",
    "nm_031",
    "nm_035",
    "nm_041",
    "nm_046",
    "nm_054",
    "nm_063",
    "nm_066",
    "nm_076",
]  # covers every feature; KAF (2nd person feminine) in most


def report(name, source, rows_by_group):
    out = EVAL_OUT / "markers_calib"
    lines = [f"# Marker scorer check: {name}", "", f"audio `{source}`", ""]
    for group, rows in rows_by_group.items():
        by = defaultdict(list)
        for r in rows:
            by[r["feature"]].append(r)
        lines += [
            f"## {group}" if group else "",
            "",
            "| Feature | Slots | Najdi variant preferred | Median LLR |",
            "|---|---|---|---|",
        ]
        for f, ss in sorted(by.items()):
            lines.append(
                f"| {f} | {len(ss)} | {np.mean([s['najdi'] for s in ss]):.2f} | "
                f"{np.median([s['llr'] for s in ss]):+.2f} |"
            )
        lines.append("")
    write_jsonl(out / f"{name}.jsonl", [r for rows in rows_by_group.values() for r in rows])
    (out / f"{name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def cmd_labelled(args):
    rows = [r for r in read_jsonl(ROOT / args.sentences) if r.get("phonemes")]
    rows = rows[: args.limit] if args.limit else rows
    scorer, out_rows = MarkerScorer(), []
    for k, r in enumerate(rows, 1):
        wav = ROOT / args.audio_dir / f"{r['id']}.wav"
        ph = slotted(r["text"], r["phonemes"])
        if ph is not None and wav.exists():
            out_rows += [{"id": r["id"], **s} for s in scorer.score(load_audio(wav), ph)]
        if k % 100 == 0:
            print(f"{k}/{len(rows)}", flush=True)
    report(args.name, args.audio_dir, {"": out_rows})


def cmd_kit(args):
    items = {r["id"]: r for r in read_jsonl(ROOT / args.markers)}
    lines = [
        "# Najdi marker recordings (native calibration)",
        "",
        "Read each sentence twice, in a quiet room, at normal speed:",
        "",
        "1. **Najdi**, the way you would say it at home (ق as g, ك to a woman as ts/tch, بيت as bēt).",
        "   Save as `<id>_najdi.wav`.",
        "2. **MSA**, the way a news reader would read it (ق as q, ك as k, بيت as bayt).",
        "   Save as `<id>_msa.wav`.",
        "",
        "Any recorder works (QuickTime, phone voice memos); wav, m4a or mp3 are fine. Put all files in one folder.",
        "",
        "| id | sentence |",
        "|---|---|",
    ]
    lines += [f"| {i} | {items[i]['text']} |" for i in KIT if i in items]
    path = EVAL_OUT / "markers" / "native_kit.md"
    path.write_text("\n".join(lines) + "\n")
    print(path)


def cmd_native(args):
    items = {r["id"]: r for r in read_jsonl(ROOT / args.markers)}
    folder = Path(args.dir).expanduser()
    scorer, groups = MarkerScorer(), {"Najdi readings": [], "MSA readings": []}
    for f in sorted(folder.iterdir()):
        stem, _, style = f.stem.rpartition("_")
        if stem in items and style in ("najdi", "msa"):
            for s in scorer.score(load_audio(f), items[stem]["phonemes"]):
                groups[f"{'Najdi' if style == 'najdi' else 'MSA'} readings"].append({"id": stem, "style": style, **s})
    report(args.name if args.name != "drmohammed" else "native", str(folder), groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="labelled", choices=["labelled", "kit", "native"])
    ap.add_argument("--sentences", default="outputs/synthetic_drmohammed/manifest.jsonl")
    ap.add_argument("--audio-dir", default="outputs/synthetic_drmohammed/wavs")
    ap.add_argument("--markers", default="outputs/eval/markers/test.jsonl")
    ap.add_argument("--dir", help="folder of native recordings (native)")
    ap.add_argument("--name", default="drmohammed")
    ap.add_argument("--limit", type=int, default=0, help="only the first N labelled sentences")
    args = ap.parse_args()
    {"labelled": cmd_labelled, "kit": cmd_kit, "native": cmd_native}[args.command](args)


if __name__ == "__main__":
    main()
