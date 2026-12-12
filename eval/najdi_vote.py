"""Blind "is it Najdi?" listening test over the systems compared in the paper (Table 3; input to task 3.6).

  eval/.venv/bin/python eval/najdi_vote.py make  --config eval/configs/heldout.json --items 20
  open outputs/eval/heldout/najdi_vote/index.html      # or zip the folder and send it to a listener
  eval/.venv/bin/python eval/najdi_vote.py score --config eval/configs/heldout.json \
      --labels ~/Downloads/najdi_vote_*.csv

make   picks --items held-out sentences (same ones for every system, seeded) and copies each system's clip
       for them under a blind name, loudness-matched so volume gives nothing away. The page shows one
       sentence at a time with its clips in a fresh random order (A, B, C ...); the listener marks each clip
       Najdi / Other dialect / MSA / Can't tell. Votes stay in the browser until "Download votes" (the file
       carries the listener's name). The key (which clip is which system) is kept outside the folder, in
       najdi_vote_key.jsonl, so the folder can be zipped and sent as is; do not open the key before voting.
score  joins one or more listeners' files with the key: per system the share of clips heard as Najdi
       (Najdi of Najdi + Other + MSA; Can't tell left out), 95% bootstrap CI over sentences, the mean
       P(dialect) of the same clips, paired differences against --ours, and listener agreement.
site   builds najdi_vote_site/ (eval/najdi_vote_site.html + tests.json + MP3 clips, no key) to publish as a
       web page; peers' votes are saved in the page's database (one record per listener: {who, votes}).
from-db turns those records (JSON lines, --db) into najdi_vote_db_votes.csv for score.
Output: outputs/eval/<config name>/najdi_vote/{clips/, index.html}, ../najdi_vote_key.jsonl, ../najdi_vote.md
--named (make and score) shows each model's name on the page, in a fixed order, for exploring the systems side
by side; it writes najdi_vote_named/ and its own key and report. Use the blind default for the reported test.
"""

import argparse
import csv
import html
import itertools
import json
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, read_jsonl, write_jsonl  # noqa: E402
from run import item_paths, load_config, wav_for  # noqa: E402

# The systems of the paper's comparison table (real recordings as the reference point).
PAPER_SYSTEMS = "groundtruth,xtts,xtts_2_3,habibi_sau,namaa_v2,fasee7,omnivoice_najdi,magpie_saudi"
# Names used in the results (never on the listening page, which stays blind).
MODEL_NAMES = {
    "groundtruth": "Real recordings (SADA)",
    "xtts": "XTTS-v2 (pretrained)",
    "xtts_2_3": "XTTS-v2 fine-tuned (ours)",
    "habibi_sau": "Habibi SAU",
    "habibi_2_3": "Habibi SAU fine-tuned (ours)",
    "namaa_v2": "NAMAA-Saudi-TTS-V2",
    "fasee7": "Wittify Fasee7-Najdi-Small",
    "omnivoice_najdi": "OmniVoice-Najdi",
    "magpie_saudi": "Magpie-TTS-Saudi-Arabic",
    "voxcpm2": "VoxCPM2 (pretrained)",
    "voxcpm2_2_3": "VoxCPM2 + LoRA (ours)",
    "f5tts": "F5-TTS (pretrained)",
    "cosyvoice": "CosyVoice (pretrained)",
}
CHOICES = (("N", "Najdi"), ("O", "Other dialect"), ("M", "MSA"), ("U", "Can't tell"))
TARGET_RMS_DB = -23.0
B = 2000

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Is it Najdi?</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font:15px system-ui;max-width:780px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-size:22px}} .text{{font:20px 'Noto Naskh Arabic',serif;direction:rtl;background:#f5f3ee;
padding:10px 14px;border-radius:6px}} .clip{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;
padding:8px 0;border-bottom:1px solid #e3e3e3}} .clip b{{min-width:22px}} audio{{height:34px}}
button{{padding:5px 11px;border:1px solid #889;border-radius:4px;background:#fff;cursor:pointer}}
button.on{{background:#234;color:#fff;border-color:#234}} .nav{{display:flex;gap:10px;align-items:center;
margin:16px 0}} .muted{{color:#666}} input{{padding:5px;font:inherit}}
</style>
<h1>Is it Najdi?</h1>
<p>Each page is one sentence read by several voices, in random order. For every clip choose what the
<b>pronunciation and delivery</b> sound like: <b>Najdi</b>, <b>Other dialect</b> (Hijazi, Gulf, other Arabic),
<b>MSA</b> (Fusha), or <b>Can't tell</b>. Judge the accent, not the words or the audio quality. Some clips are
real people, some are synthetic. Your votes are kept in this browser until you press <i>Download votes</i>.</p>
<p>Your name: <input id="who" placeholder="name or initials"></p>
<div id="page"></div>
<div class="nav"><button onclick="go(-1)">&larr; Previous</button><span id="pos"></span>
<button onclick="go(1)">Next &rarr;</button><span id="left" class="muted"></span></div>
<button onclick="dl()">Download votes</button>
<script>
const T = {tests}, N = {names}, C = {choices}, K = "najdi_vote:{tag}";
const S = JSON.parse(localStorage.getItem(K) || '{{"v":{{}},"i":0,"who":""}}');
const who = document.getElementById("who");
who.value = S.who; who.oninput = () => {{ S.who = who.value.trim(); save(); }};
function save() {{ localStorage.setItem(K, JSON.stringify(S)); }}
function esc(s) {{ return s.replace(/[&<>]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;"}})[c]); }}
function draw() {{
  const t = T[S.i];
  document.getElementById("page").innerHTML = `<p class="text">${{esc(t.text)}}</p>` + t.clips.map((c, k) =>
    `<div class="clip"><b>${{N ? N[c] : String.fromCharCode(65 + k)}}</b>
     <audio controls preload="none" src="clips/${{c}}.wav"></audio>` +
    C.map(([v, l]) => `<button data-c="${{c}}" data-v="${{v}}" class="${{S.v[c] === v ? "on" : ""}}"
     onclick="vote('${{c}}','${{v}}')">${{l}}</button>`).join("") + `</div>`).join("");
  document.getElementById("pos").textContent = `Sentence ${{S.i + 1}} / ${{T.length}}`;
  const n = T.reduce((a, t) => a + t.clips.length, 0);
  document.getElementById("left").textContent = `${{Object.keys(S.v).length}} / ${{n}} clips voted`;
}}
function vote(c, v) {{ S.v[c] = v; save(); draw(); }}
function go(d) {{ S.i = Math.min(T.length - 1, Math.max(0, S.i + d)); save(); draw(); window.scrollTo(0, 0); }}
function dl() {{
  if (!S.who) {{ who.focus(); who.placeholder = "please enter your name first"; return; }}
  const csv = "listener,clip,label\\n" + Object.entries(S.v).map(([c, v]) => `${{S.who.replace(/,/g, " ")}},${{c}},${{v}}`)
    .join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{type: "text/csv"}}));
  a.download = `najdi_vote_${{S.who.replace(/[^A-Za-z0-9_-]/g, "_")}}.csv`; a.click();
}}
draw();
</script></html>"""


def name(system):
    return MODEL_NAMES.get(system, system)


def copy_matched(src, dst):
    """Copy as 16-bit WAV with RMS at TARGET_RMS_DB (peak kept under 0 dBFS), so loudness is not a cue."""
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    rms = float(np.sqrt(np.mean(x**2))) or 1e-9
    x = x * min(10 ** (TARGET_RMS_DB / 20) / rms, 0.99 / (float(np.abs(x).max()) or 1e-9))
    sf.write(dst, x, sr, subtype="PCM_16")


def cmd_make(cfg, items, run_dir, systems, out, n_items, seed, named=False):
    scored = {s: {r["id"] for r in read_jsonl(run_dir / s / "scores.jsonl")} for s in systems}
    common = sorted(set(items).intersection(*scored.values()))
    if not common:
        sys.exit("No held-out item is scored for every chosen system: run the score stage first")
    rng = random.Random(seed)
    chosen = rng.sample(common, min(n_items, len(common)))
    if (out / "clips").exists():
        shutil.rmtree(out / "clips")
    (out / "clips").mkdir(parents=True)
    # Clip numbers are a random permutation, so neighbouring numbers say nothing about the system.
    numbers = iter(rng.sample(range(1, len(chosen) * len(systems) + 1), len(chosen) * len(systems)))
    key, tests = [], []
    for item in chosen:
        clips = []
        for s in systems if named else rng.sample(systems, len(systems)):
            clip = f"clip_{next(numbers):04d}"
            src = wav_for(cfg, s, item, items[item], run_dir)
            copy_matched(src, out / "clips" / f"{clip}.wav")
            key.append({"clip": clip, "system": s, "id": item, "src": str(src)})
            clips.append(clip)
        tests.append({"text": items[item]["text"], "clips": clips})
    write_jsonl(out.parent / f"{out.name}_key.jsonl", key)
    tag = html.escape(f"{cfg['name']}:{seed}:{len(chosen)}:{','.join(systems)}:{'named' if named else 'blind'}")
    page = PAGE.format(
        tests=json.dumps(tests, ensure_ascii=False).replace("</", "<\\/"),
        names=json.dumps({c["clip"]: name(c["system"]) for c in key}) if named else "null",
        choices=json.dumps(CHOICES),
        tag=tag,
    )
    (out / "index.html").write_text(page)
    print(f"{len(chosen)} sentences x {len(systems)} systems = {len(key)} clips -> {out / 'index.html'}")


def cmd_site(items, out, site, named=False):
    """Shareable copy of the blind test: page + tests.json (no system names) + MP3 clips. No key inside."""
    key = read_jsonl(out.parent / f"{out.name}_key.jsonl")
    if not key:
        sys.exit("Run make first")
    if site.exists():
        shutil.rmtree(site)
    (site / "clips").mkdir(parents=True)
    tests = {}
    for c in key:  # key rows are in page order, grouped by sentence
        tests.setdefault(c["id"], {"text": items[c["id"]]["text"], "clips": []})["clips"].append(c["clip"])
        wav = out / "clips" / f"{c['clip']}.wav"
        mp3 = site / "clips" / f"{c['clip']}.mp3"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-ac", "1", "-b:a", "96k", str(mp3)]
        subprocess.run(cmd, check=True)
    if named:  # model names on the page, in paper order; clip ids stay those of the blind key
        order = {c["clip"]: c["system"] for c in key}
        rank = {s: k for k, s in enumerate(PAPER_SYSTEMS.split(","))}
        for t in tests.values():
            t["clips"].sort(key=lambda c: rank.get(order[c], len(rank)))
            t["names"] = [name(order[c]) for c in t["clips"]]
    (site / "tests.json").write_text(json.dumps(list(tests.values()), ensure_ascii=False))
    shutil.copy(Path(__file__).with_name("najdi_vote_site.html"), site / "index.html")
    size = sum(f.stat().st_size for f in site.rglob("*") if f.is_file()) / 2**20
    print(f"{len(tests)} sentences, {len(key)} clips, {size:.1f} MiB -> {site}")


def from_db(path, out_csv):
    """Votes exported from the page's database (one JSON object per line: {who, votes}) -> listener CSV."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            d = d.get("data", d)
            rows += [(d.get("who") or "anon", c, v) for c, v in d.get("votes", {}).items()]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["listener", "clip", "label"])
        w.writerows(rows)
    print(f"{len(rows)} votes -> {out_csv}")


def boot_share(per_item, rng):
    """per_item: list of (najdi votes, decided votes) per sentence -> mean share and 95% CI over sentences."""
    a = np.array(per_item, dtype=float)
    if a[:, 1].sum() == 0:
        return None
    est = a[:, 0].sum() / a[:, 1].sum()
    idx = rng.integers(0, len(a), (B, len(a)))
    num, den = a[idx, 0].sum(1), a[idx, 1].sum(1)
    bs = num[den > 0] / den[den > 0]
    return est, *np.percentile(bs, [2.5, 97.5])


def cmd_score(cfg, run_dir, out, label_paths, ours):
    key = {c["clip"]: c for c in read_jsonl(out.parent / f"{out.name}_key.jsonl")}
    votes = []  # (listener, clip, label)
    for p in label_paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["clip"] in key and r["label"].strip().upper() in dict(CHOICES):
                    votes.append((r.get("listener") or Path(p).stem, r["clip"], r["label"].strip().upper()))
    if not votes:
        sys.exit("No usable votes in the given files")
    listeners = sorted({v[0] for v in votes})
    order = PAPER_SYSTEMS.split(",")
    systems = sorted(
        {c["system"] for c in key.values()}, key=lambda s: (s not in order, order.index(s) if s in order else 0, s)
    )
    items = sorted({c["id"] for c in key.values()})
    pdial = {}
    for s in systems:
        pdial[s] = {r["id"]: r.get("p_dialect") for r in read_jsonl(run_dir / s / "scores.jsonl")}

    # counts[system][item] = Counter of labels over listeners
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for _, clip, lab in votes:
        c = key[clip]
        counts[c["system"]][c["id"]][lab] += 1

    def ni(s, i):
        d = counts[s][i]
        return d["N"], d["N"] + d["O"] + d["M"]

    rng = np.random.default_rng(0)
    lines = [
        f"# Najdi listening vote: {cfg['name']}",
        "",
        f"{len(votes)} votes from {len(listeners)} listener(s) ({', '.join(listeners)}) on {len(key)} clips "
        f"({len(items)} sentences x {len(systems)} systems).",
        "",
        "Najdi share = Najdi / (Najdi + Other dialect + MSA); Can't tell left out. 95% CI: bootstrap over "
        f"sentences, {B} resamples.",
        "",
        "| Model | Votes | Najdi share ↑ | Other dialect | MSA | Can't tell | Mean P(dialect), same clips |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        tot = defaultdict(int)
        for i in items:
            for lab, n in counts[s][i].items():
                tot[lab] += n
        nv = sum(tot.values())
        b = boot_share([ni(s, i) for i in items], rng)
        share = f"{b[0]:.2f} ({b[1]:.2f}–{b[2]:.2f})" if b else "-"
        ps = [pdial[s].get(i) for i in items if pdial[s].get(i) is not None]
        mp = f"{np.mean(ps):.3f}" if ps else "-"
        lines.append(f"| {name(s)} | {nv} | {share} | {tot['O']} | {tot['M']} | {tot['U']} | {mp} |")

    if ours in systems:
        lines += [
            "",
            f"## Paired difference: {name(ours)} minus each model (same sentences)",
            "",
            "Difference in Najdi share (95% paired bootstrap CI over sentences); * = CI excludes 0.",
            "",
            "| Model | Difference |",
            "|---|---|",
        ]
        a = np.array([ni(ours, i) for i in items], dtype=float)
        idx = rng.integers(0, len(items), (B, len(items)))
        for s in systems:
            if s == ours:
                continue
            b = np.array([ni(s, i) for i in items], dtype=float)
            if a[:, 1].sum() == 0 or b[:, 1].sum() == 0:
                continue
            est = a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()
            da, db = a[idx, 1].sum(1), b[idx, 1].sum(1)
            ok = (da > 0) & (db > 0)
            bs = a[idx, 0].sum(1)[ok] / da[ok] - b[idx, 0].sum(1)[ok] / db[ok]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            star = " *" if lo > 0 or hi < 0 else ""
            lines.append(f"| {name(s)} | {est:+.2f} ({lo:+.2f}–{hi:+.2f}){star} |")

    # P(dialect) against the listeners: AUC of the classifier for majority "Najdi" vs majority "not Najdi".
    pos, neg = [], []
    for c in key.values():
        d = counts[c["system"]][c["id"]]
        n_yes, n_no = d["N"], d["O"] + d["M"]
        p = pdial[c["system"]].get(c["id"])
        if p is None or n_yes == n_no:
            continue
        (pos if n_yes > n_no else neg).append(p)
    lines += ["", "## Checks", ""]
    if pos and neg:
        P, N = np.array(pos)[:, None], np.array(neg)[None, :]
        auc = float((P > N).mean() + 0.5 * (P == N).mean())
        lines.append(f"- AUC of P(dialect), majority Najdi ({len(pos)}) vs not Najdi ({len(neg)}): **{auc:.3f}**")
    else:
        lines.append("- AUC of P(dialect) needs clips voted both Najdi and not Najdi.")
    if len(listeners) > 1:
        by_clip = defaultdict(dict)
        for who, clip, lab in votes:
            by_clip[clip][who] = lab
        agree = [
            (x[a] == "N") == (x[b] == "N")
            for x in by_clip.values()
            for a, b in itertools.combinations(sorted(x), 2)
            if "U" not in (x[a], x[b])
        ]
        if agree:
            lines.append(
                f"- Pairwise listener agreement on Najdi vs not Najdi: {np.mean(agree):.2f} ({len(agree)} pairs)"
            )
    (out.parent / f"{out.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "site", "score", "from-db"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--systems", default=PAPER_SYSTEMS, help=f"comma-separated (default: {PAPER_SYSTEMS})")
    ap.add_argument("--items", type=int, default=20, help="sentences in the test (make)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", nargs="+", help="one or more najdi_vote_<name>.csv files (score)")
    ap.add_argument(
        "--named",
        action="store_true",
        help="show each clip's model name, in a fixed order (for exploring; votes are then not blind)",
    )
    ap.add_argument("--db", help="JSON lines exported from the deployed page's votes collection (from-db)")
    ap.add_argument("--ours", default="xtts_2_3", help="system the paired differences are taken against")
    args = ap.parse_args()
    cfg, test, refs = load_config(args.config)
    run_dir = EVAL_OUT / cfg["name"]
    out = run_dir / ("najdi_vote_named" if args.named else "najdi_vote")
    if args.command == "make":
        systems = args.systems.split(",")
        unknown = [s for s in systems if s not in cfg["systems"]]
        if unknown:
            sys.exit(f"Not in {args.config}: {', '.join(unknown)}")
        cmd_make(cfg, item_paths(cfg, test, refs), run_dir, systems, out, args.items, args.seed, args.named)
    elif args.command == "site":
        site = run_dir / f"{out.name}_site"
        cmd_site(item_paths(cfg, test, refs), run_dir / "najdi_vote", site, args.named)
    elif args.command == "from-db":
        if not args.db:
            sys.exit("from-db needs --db")
        from_db(Path(args.db).expanduser(), run_dir / f"{out.name}_db_votes.csv")
    else:
        if not args.labels:
            sys.exit("score needs --labels")
        cmd_score(cfg, run_dir, out, [Path(p).expanduser() for p in args.labels], args.ours)


if __name__ == "__main__":
    main()
