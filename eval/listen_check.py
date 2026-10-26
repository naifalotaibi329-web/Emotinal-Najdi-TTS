"""Task 3.1: check P(dialect) against a native listener before trusting it (a small early version of 3.6).

  eval/.venv/bin/python eval/listen_check.py make  --config eval/configs/smoke.json
  open outputs/eval/smoke/listen_check/index.html      # label every clip, then "Download labels.csv"
  eval/.venv/bin/python eval/listen_check.py score --config eval/configs/smoke.json --labels ~/Downloads/labels.csv

make   copies every scored clip of the chosen systems under a blind, shuffled name (clip_001.wav ...),
       writes index.html (player + D / M / U buttons; labels kept in the browser until downloaded) and
       key.jsonl (which system and item each clip is; do not open it before labelling).
score  joins the labels with P(dialect) from scores.jsonl: AUC of P(dialect) for "D" vs "M" (U is left
       out), accuracy at 0.5, and per system the listener's share of "D" next to the mean P(dialect).
Labels: D = sounds like spoken dialect, M = sounds like MSA, U = unclear or unintelligible.
Output: outputs/eval/<config name>/listen_check/{clips/, index.html, key.jsonl, listen_check.md}
"""

import argparse
import csv
import html
import random
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, read_jsonl, write_jsonl  # noqa: E402
from run import item_paths, load_config, wav_for  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>Listening check</title>
<style>body{{font:15px system-ui;max-width:760px;margin:24px auto;padding:0 16px}}
.row{{display:flex;gap:12px;align-items:center;padding:6px 0;border-bottom:1px solid #ddd}}
button{{padding:4px 12px}} button.on{{background:#245;color:#fff}} audio{{height:32px}}</style>
<h1>Listening check</h1>
<p>For each clip: <b>D</b> = sounds like spoken dialect, <b>M</b> = sounds like MSA, <b>U</b> = unclear or
unintelligible. Judge the pronunciation and delivery, not the words. Labels stay in this browser until you
press the button at the end.</p>
<div id="rows">{rows}</div>
<p id="left"></p><button onclick="dl()">Download labels.csv</button>
<script>
const K = "listen_check:{tag}", L = JSON.parse(localStorage.getItem(K) || "{{}}");
function show() {{
  document.querySelectorAll(".row").forEach(r => r.querySelectorAll("button").forEach(
    b => b.classList.toggle("on", L[r.dataset.clip] === b.textContent)));
  document.getElementById("left").textContent = `${{Object.keys(L).length}} / {n} labelled`;
}}
function set(c, v) {{ L[c] = v; localStorage.setItem(K, JSON.stringify(L)); show(); }}
function dl() {{
  const csv = "clip,label\\n" + Object.entries(L).map(e => e.join(",")).join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{type: "text/csv"}})); a.download = "labels.csv"; a.click();
}}
show();
</script>"""
ROW = (
    '<div class="row" data-clip="{c}"><span>{c}</span><audio controls preload="none" src="clips/{c}.wav"></audio>'
    + "".join(f"<button onclick=\"set('{{c}}','{v}')\">{v}</button>" for v in "DMU")
    + "</div>"
)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def cmd_make(cfg, items, run_dir, systems, out, seed):
    clips = []
    for name in systems:
        for r in read_jsonl(run_dir / name / "scores.jsonl"):
            if r["id"] in items:
                clips.append(
                    {"system": name, "id": r["id"], "src": str(wav_for(cfg, name, r["id"], items[r["id"]], run_dir))}
                )
    if not clips:
        sys.exit("No scored clips: run the score stage first")
    random.Random(seed).shuffle(clips)
    if (out / "clips").exists():
        shutil.rmtree(out / "clips")
    (out / "clips").mkdir(parents=True)
    for k, c in enumerate(clips, 1):
        c["clip"] = f"clip_{k:03d}"
        shutil.copy(c["src"], out / "clips" / f"{c['clip']}.wav")
    write_jsonl(out / "key.jsonl", clips)
    rows = "\n".join(ROW.format(c=c["clip"]) for c in clips)
    (out / "index.html").write_text(PAGE.format(rows=rows, n=len(clips), tag=html.escape(f"{cfg['name']}:{seed}")))
    print(f"{len(clips)} clips from {', '.join(systems)} -> {out / 'index.html'}")


def cmd_score(cfg, items, run_dir, out, labels_path):
    key = {c["clip"]: c for c in read_jsonl(out / "key.jsonl")}
    with open(labels_path, newline="") as f:
        labels = {r["clip"]: r["label"].strip().upper() for r in csv.DictReader(f) if r["clip"] in key}
    scores = {}
    for c in key.values():
        if c["system"] not in scores:
            scores[c["system"]] = {r["id"]: r for r in read_jsonl(run_dir / c["system"] / "scores.jsonl")}
    rows = []
    for clip, lab in labels.items():
        c = key[clip]
        p = scores[c["system"]].get(c["id"], {}).get("p_dialect")
        if p is not None:
            rows.append({"system": c["system"], "label": lab, "p": p})
    d = [r["p"] for r in rows if r["label"] == "D"]
    m = [r["p"] for r in rows if r["label"] == "M"]
    u = sum(r["label"] == "U" for r in rows)
    lines = [
        f"# Listening check: {cfg['name']}",
        "",
        f"{len(labels)} of {len(key)} clips labelled: {len(d)} D, {len(m)} M, {u} U (U left out of AUC).",
        "",
    ]
    if d and m:
        acc = (sum(p > 0.5 for p in d) + sum(p <= 0.5 for p in m)) / (len(d) + len(m))
        lines += [
            f"- AUC of P(dialect), listener D vs M: **{auc(d, m):.3f}** (0.5 = chance)",
            f"- Agreement at P(dialect) > 0.5: {acc:.3f}",
            "",
        ]
    else:
        lines += ["- AUC needs both D and M labels.", ""]
    lines += ["| System | Labelled | Listener share D (of D+M) | U | Mean P(dialect) |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(c["system"] for c in key.values()):
        rs = [r for r in rows if r["system"] == name]
        dm = [r for r in rs if r["label"] in "DM"]
        share = f"{sum(r['label'] == 'D' for r in dm) / len(dm):.2f}" if dm else "-"
        mean_p = f"{np.mean([r['p'] for r in rs]):.3f}" if rs else "-"
        lines.append(f"| {name} | {len(rs)} | {share} | {sum(r['label'] == 'U' for r in rs)} | {mean_p} |")
    (out / "listen_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "score"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--systems", help="comma-separated subset (default: every system in the config)")
    ap.add_argument("--labels", help="labels.csv downloaded from index.html (score)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg, test, refs = load_config(args.config)
    items = item_paths(cfg, test, refs)
    run_dir = EVAL_OUT / cfg["name"]
    out = run_dir / "listen_check"
    if args.command == "make":
        cmd_make(cfg, items, run_dir, args.systems.split(",") if args.systems else list(cfg["systems"]), out, args.seed)
    else:
        if not args.labels:
            sys.exit("score needs --labels")
        cmd_score(cfg, items, run_dir, out, Path(args.labels).expanduser())


if __name__ == "__main__":
    main()
