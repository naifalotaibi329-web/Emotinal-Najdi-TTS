"""Task 3.1: evaluate TTS systems on one test set with the same metrics (docs/architecture.md, sections 4 and 7).

  python eval/run.py --config eval/configs/smoke.json                     # synth + score + report
  python eval/run.py --config eval/configs/smoke.json --stage synth --systems f5tts
  python eval/run.py --config eval/configs/smoke.json --stage report

Stages (each resumable; finished clips and scores are skipped):
  synth   every system speaks every test item with that item's fixed reference clip. Each model runs
          in its own venv: `<system.python> models/<adapter>/infer.py` (see models/runner.py).
  score   UTMOS, CER/WER (via the STT model in the config) and speaker similarity per clip.
  report  summary.json + results.md: one row per system with 95% bootstrap CIs over test items, paired
          differences between systems (same items resampled for both), plus run metadata (code commit,
          config, test-set and reference hashes, metric models) so every number can be traced.
The "groundtruth" adapter scores the real test recordings: the STT error floor and an upper reference.
Outputs (git-ignored): outputs/eval/<config name>/<system>/{wavs/,jobs.jsonl,synth_log.jsonl,scores.jsonl}.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, ROOT, append_jsonl, git_commit, read_jsonl, resolve, sha256, write_jsonl  # noqa: E402


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    test = read_jsonl(resolve(cfg["test_manifest"]))
    refs = {r["id"]: r for r in read_jsonl(resolve(cfg["references"]))}
    if not test:
        sys.exit(f"Empty or missing test manifest: {cfg['test_manifest']}")
    missing = [t["id"] for t in test if t["id"] not in refs]
    if missing:
        sys.exit(f"{len(missing)} test items have no reference clip, e.g. {missing[:3]}")
    if len({t["id"] for t in test}) != len(test):
        sys.exit("Duplicate ids in the test manifest")
    if cfg.get("reportable") and any(t.get("split") != "test_heldout" for t in test):
        sys.exit("reportable=true needs a test manifest where every row has split=test_heldout (task 0.4)")
    return cfg, test, refs


def item_paths(cfg, test, refs):
    """Absolute audio, reference and target text per test item."""
    root = resolve(cfg["audio_root"])
    ref_root = resolve(cfg.get("ref_audio_root", cfg["audio_root"]))
    out = {}
    for t in test:
        r = refs[t["id"]]
        out[t["id"]] = {
            "audio": root / t["audio_path"] if t.get("audio_path") else None,  # text-only sets have none
            "text": t.get("text_norm") or t["text"],
            "ref_audio": ref_root / r["ref_audio"],
            "ref_text": r["ref_text"],
            "ref_extra": [ref_root / x for x in r.get("ref_extra", [])],
            "phonemes": t.get("phonemes"),
        }
    return out


def synth(cfg, items, run_dir, systems, device):
    for name in systems:
        sysc = cfg["systems"][name]
        if sysc["adapter"] == "groundtruth":
            continue
        d = run_dir / name
        jobs = [
            {
                "id": i,
                "text": p["text"],
                "ref_audio": str(p["ref_audio"]),
                "ref_text": p["ref_text"],
                "ref_extra": [str(x) for x in p["ref_extra"]],
                "out": str(d / "wavs" / f"{i}.wav"),
            }
            for i, p in items.items()
        ]
        write_jsonl(d / "jobs.jsonl", jobs)
        python = resolve(sysc["python"])
        if not python.exists():
            print(f"[{name}] skipped: {python} not found (see models/{sysc['adapter']}/infer.py for setup)")
            continue
        cmd = [
            str(python),
            str(ROOT / "models" / sysc["adapter"] / "infer.py"),
            "--jobs",
            str(d / "jobs.jsonl"),
            "--log",
            str(d / "synth_log.jsonl"),
            "--device",
            device,
            "--options",
            json.dumps(sysc.get("options", {})),
        ]
        print(f"[{name}] synthesizing {len(jobs)} items", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=ROOT)
        print(f"[{name}] exit {res.returncode} after {time.perf_counter() - t0:.0f} s", flush=True)


def wav_for(cfg, name, item_id, p, run_dir):
    if cfg["systems"][name]["adapter"] == "groundtruth":
        return p["audio"]
    return run_dir / name / "wavs" / f"{item_id}.wav"


def score(cfg, items, run_dir, systems, device, rescore, only=None):
    from metrics import Metrics

    m = Metrics(cfg["metrics"], device)
    if only:  # add or refresh these metrics in existing score rows, without recomputing the others
        sub = Metrics({k: (v if k in only else None) for k, v in cfg["metrics"].items()}, device)
        for name in systems:
            path = run_dir / name / "scores.jsonl"
            old = read_jsonl(path)
            print(f"[{name}] updating {', '.join(only)} for {len(old)} scored clips", flush=True)
            new = []
            for r in old:
                p = items.get(r["id"])
                if p is not None:
                    fresh = sub.score(
                        wav_for(cfg, name, r["id"], p, run_dir),
                        p["text"],
                        p["ref_audio"],
                        p["phonemes"],
                        r.get("asr_text"),
                    )  # keep the existing transcript for the dialect text side
                    r |= {k: v for k, v in fresh.items() if k != "duration_s"}
                new.append(r)
            write_jsonl(path, new)
        return m.describe()
    for name in systems:
        path = run_dir / name / "scores.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if rescore and path.exists():
            path.unlink()
        done = {r["id"] for r in read_jsonl(path)}
        todo = [
            (i, p)
            for i, p in items.items()
            if i not in done and (w := wav_for(cfg, name, i, p, run_dir)) is not None and w.exists()
        ]
        print(f"[{name}] scoring {len(todo)} clips ({len(done)} already scored)", flush=True)
        for k, (i, p) in enumerate(todo, 1):
            row = {"id": i, **m.score(wav_for(cfg, name, i, p, run_dir), p["text"], p["ref_audio"], p["phonemes"])}
            append_jsonl(path, row)
            if k % 10 == 0 or k == len(todo):
                print(f"[{name}] {k}/{len(todo)}", flush=True)
    return m.describe()


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


BOOT = 2000  # bootstrap resamples over test items
METRICS = [  # summary key, per-item numerator field, denominator field (None = plain mean over items)
    ("utmos", "utmos", None),
    ("cer", "char_errors", "chars"),
    ("wer", "word_errors", "words"),
    ("cer_item_capped", "cer", None),
    ("speaker_sim", "speaker_sim", None),
    ("p_dialect", "p_dialect", None),
]


# pooled "Najdi markers" score: only features the native calibration validated (calibrate_markers.py native:
# ق→g separated Najdi from MSA readings with AUC 1.00; diphthongs 0.66, ك→ts 0.74 and gahawa 0.56 did not)
MARKER_MAIN = ("QAF",)
MARKER_COLS = ("QAF", "KAF", "DIPH", "GAHAWA", "THETA", "DHAL", "JIM")
MARKER_MAX_CER = 0.3  # clips above this per-item CER are left out of the marker shares and P(dialect)


def item_arrays(rows):
    """Per metric: numerator and denominator per item, so every statistic is sum(num) / sum(den) over items
    (a mean, or a corpus-level CER/WER)."""
    import numpy as np

    out = {}
    for key, num, den in METRICS:
        if rows and all(r.get(num) is not None for r in rows):
            n = np.array([r[num] for r in rows], dtype=float)
            out[key] = (
                np.minimum(n, 1.0) if key == "cer_item_capped" else n,
                np.array([r[den] for r in rows], dtype=float) if den else np.ones(len(rows)),
            )
    if "p_dialect" in out:  # garbled speech also looks "not MSA", so only clips the STT can follow count
        ok = np.array([r.get("cer") is None or r["cer"] <= MARKER_MAX_CER for r in rows], dtype=float)
        out["p_dialect"] = (out["p_dialect"][0] * ok, ok)
    if rows and all("marker_slots" in r for r in rows):  # share of slots realised the Najdi way
        groups = {f: (f,) for r in rows for f in (s["feature"] for s in r["marker_slots"])} | {
            "najdi_markers": MARKER_MAIN
        }
        # on unintelligible audio the forced choice is noise, so only clips the STT can follow count
        valid = [r.get("cer") is None or r["cer"] <= MARKER_MAX_CER for r in rows]
        for key, feats in groups.items():
            slots = [
                [s for s in r["marker_slots"] if s["feature"] in feats] if ok else []
                for r, ok in zip(rows, valid, strict=True)
            ]
            out[key if key == "najdi_markers" else f"marker_{key}"] = (
                np.array([sum(s["najdi"] for s in ss) for ss in slots], dtype=float),
                np.array([len(ss) for ss in slots], dtype=float),
            )
    return out


def bootstrap_ci(stat, n, seed=0):
    """95% percentile interval of stat(idx) over BOOT resamples of n items."""
    import numpy as np

    idx = np.random.default_rng(seed).integers(0, n, (BOOT, n))
    values = stat(idx)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def ratio(num, den):
    return lambda idx: num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-9)


def paired(items, run_dir, a, b):
    """a - b on the items scored for both, with a paired bootstrap CI (same resampled items for both)."""
    ra = {r["id"]: r for r in read_jsonl(run_dir / a / "scores.jsonl") if r["id"] in items}
    rb = {r["id"]: r for r in read_jsonl(run_dir / b / "scores.jsonl") if r["id"] in items}
    ids = [i for i in items if i in ra and i in rb]
    xa, xb = item_arrays([ra[i] for i in ids]), item_arrays([rb[i] for i in ids])
    out = {"systems": [a, b], "items": len(ids)}
    for key in xa.keys() & xb.keys():
        if not (xa[key][1].sum() and xb[key][1].sum()):  # e.g. no marker clip passed the CER gate
            continue
        fa, fb = ratio(*xa[key]), ratio(*xb[key])
        all_ = np.arange(len(ids))[None]
        out[key] = float(fa(all_)[0] - fb(all_)[0])
        out[key + "_ci"] = bootstrap_ci(lambda idx, fa=fa, fb=fb: fa(idx) - fb(idx), len(ids))
    return out


def summarize(cfg, items, run_dir, name):
    scores = {r["id"]: r for r in read_jsonl(run_dir / name / "scores.jsonl") if r["id"] in items}
    log = [r for r in read_jsonl(run_dir / name / "synth_log.jsonl") if r["ok"] and r["id"] in items]
    rows = list(scores.values())
    s = {"system": name, "items": len(items), "scored": len(rows)}
    s["utmos"], s["utmos_sd"] = mean_sd(r.get("utmos") for r in rows)
    if rows and "chars" in rows[0]:
        s["cer"] = sum(r["char_errors"] for r in rows) / max(sum(r["chars"] for r in rows), 1)
        s["wer"] = sum(r["word_errors"] for r in rows) / max(sum(r["words"] for r in rows), 1)
        # STT hallucination loops can push one item's CER far above 1; this mean caps each item at 1
        s["cer_item_capped"] = statistics.fmean(min(r["cer"], 1.0) for r in rows)
    s["speaker_sim"], s["speaker_sim_sd"] = mean_sd(r.get("speaker_sim") for r in rows)
    gated = [r for r in rows if r.get("cer") is None or r["cer"] <= MARKER_MAX_CER]
    s["p_dialect"], s["p_dialect_sd"] = mean_sd(r.get("p_dialect") for r in gated)
    s["p_dialect_items"] = sum(r.get("p_dialect") is not None for r in gated)
    ordered = [scores[i] for i in items if i in scores]
    if ordered and all("marker_slots" in r for r in ordered):  # clips that pass the CER gate
        s["marker_items"] = sum(r.get("cer") is None or r["cer"] <= MARKER_MAX_CER for r in ordered)
    for key, (num, den) in item_arrays(ordered).items():
        if not den.sum():
            continue
        s[key + "_ci"] = bootstrap_ci(ratio(num, den), len(ordered))
        if key.startswith(("marker_", "najdi_markers")):
            s[key] = float(num.sum() / den.sum()) if den.sum() else None
            s[key + "_slots"] = int(den.sum())

    s["duration_s"] = sum(r["duration_s"] for r in rows)
    if log:  # real-time factor: synthesis seconds per second of audio, model loading excluded
        s["rtf"] = sum(r["seconds"] for r in log) / max(sum(r["audio_s"] for r in log), 1e-9)
    return s


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def report(cfg, cfg_path, test, items, run_dir, systems, metrics_info):
    summary = [summarize(cfg, items, run_dir, n) for n in systems]
    pairs = [paired(items, run_dir, a, b) for k, a in enumerate(systems) for b in systems[k + 1 :]]
    meta = {
        "config": str(Path(cfg_path)),
        "config_sha256": sha256(cfg_path),
        "code_commit": git_commit(),
        "test_manifest": cfg["test_manifest"],
        "test_sha256": sha256(resolve(cfg["test_manifest"])),
        "references_sha256": sha256(resolve(cfg["references"])),
        "reportable": bool(cfg.get("reportable")),
        "metrics": metrics_info or cfg["metrics"],
        "bootstrap_resamples": BOOT,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "systems": summary, "paired": pairs}, ensure_ascii=False, indent=2)
    )

    def cell(s, key, nd=3):
        ci = s.get(key + "_ci")
        return fmt(s.get(key), nd) + (f" ({fmt(ci[0], nd)}–{fmt(ci[1], nd)})" if ci else "")

    def diff(p, key, nd=3):
        if key not in p:
            return "-"
        lo, hi = p[key + "_ci"]
        mark = " *" if lo > 0 or hi < 0 else ""  # CI excludes 0
        return f"{p[key]:+.{nd}f} ({lo:+.{nd}f}–{hi:+.{nd}f}){mark}"

    cols = [
        ("utmos", "UTMOS ↑", 2),
        ("cer", "CER ↓", 3),
        ("wer", "WER ↓", 3),
        ("cer_item_capped", "CER/item ≤1 ↓", 3),
        ("speaker_sim", "Speaker sim ↑", 3),
        ("p_dialect", "P(dialect) ↑", 3),
        ("najdi_markers", "Najdi markers ↑", 3),
    ]
    lines = [f"# Evaluation: {cfg['name']}", ""]
    if not cfg.get("reportable"):
        lines += [
            "> **Not reportable.** This test set is not the 0.4 held-out set; use these numbers only to "
            "check the pipeline.",
            "",
        ]
    lines += [
        f"{len(test)} test items · commit `{meta['code_commit']}` · test set sha256 `{meta['test_sha256'][:12]}`",
        "",
        "Mean (95% bootstrap CI over test items, " + f"{BOOT} resamples).",
        "",
        "| System | Scored | " + " | ".join(c[1] for c in cols) + " | RTF ↓ |",
        "|---|---|" + "---|" * len(cols) + "---|",
    ]
    for s in summary:
        cells = [
            cell(s, k, nd)
            + (
                f" n={s['p_dialect_items']}"
                if k == "p_dialect" and s.get("p_dialect_items", s["scored"]) < s["scored"]
                else ""
            )
            for k, _, nd in cols
        ]
        lines.append(
            f"| {s['system']} | {s['scored']}/{s['items']} | " + " | ".join(cells) + f" | {fmt(s.get('rtf'), 2)} |"
        )
    if any("najdi_markers" in s for s in summary):
        lines += [
            "",
            "## Najdi markers: share of tagged slots realised the Najdi way",
            "",
            "Validated on native Najdi vs MSA readings: ق→g (QAF; the pooled Najdi markers score). "
            "Not validated (the recognizer does not separate them): ك→ts/tʃ (KAF), ay/aw→eː/oː (DIPH), "
            "gahawa vowel (GAHAWA); diagnostics only. "
            "Controls (Najdi keeps the MSA sound; Hijazi or Khaliji would not): θ, ð, dʒ. "
            f"Only clips with CER/item ≤ {MARKER_MAX_CER} count; n = slots counted.",
            "",
            "| System | Clips counted | " + " | ".join(MARKER_COLS) + " |",
            "|---|---|" + "---|" * len(MARKER_COLS),
        ]
        for s in summary:
            lines.append(
                f"| {s['system']} | {s.get('marker_items', 0)}/{s['scored']} | "
                + " | ".join(
                    cell(s, f"marker_{f}", 2) + (f" n={s[f'marker_{f}_slots']}" if s.get(f"marker_{f}_slots") else "")
                    for f in MARKER_COLS
                )
                + " |"
            )
    if pairs:
        lines += [
            "",
            "## Paired differences (row system minus column system, same items)",
            "",
            "Difference (95% paired bootstrap CI); * = CI excludes 0. Read the arrows above for which "
            "direction is better.",
            "",
            "| A − B | Items | " + " | ".join(c[1].rstrip(" ↑↓") for c in cols) + " |",
            "|---|---|" + "---|" * len(cols),
        ]
        for p in pairs:
            lines.append(
                f"| {p['systems'][0]} − {p['systems'][1]} | {p['items']} | "
                + " | ".join(diff(p, k, nd) for k, _, nd in cols)
                + " |"
            )
    lines += [
        "",
        "UTMOS is English-trained (secondary only). CER/WER are corpus-level after the light evaluation "
        "normalizer in eval/metrics.py; they include the STT model's own errors (see the groundtruth row). "
        "CER/item ≤1 is the mean per-item CER with each item capped at 1, so one hallucinated transcript "
        "cannot dominate. "
        "Speaker sim compares each output with its reference clip. "
        "P(dialect) is the probability of spoken dialect rather than MSA (audio, fused with the STT transcript); "
        f"it does not tell Najdi from other dialects, and it counts only clips with CER/item ≤ {MARKER_MAX_CER} "
        "(n = clips counted when fewer), because garbled speech also looks 'not MSA'. "
        "Najdi markers is the share of tagged ق slots where the phoneme recognizer prefers the Najdi "
        "pronunciation (g) over the MSA one (q) (eval/markers.py); the other features did not pass native calibration. "
        "CIs cover test-item sampling only, not seeds or listeners.",
        "",
    ]
    (run_dir / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))
    incomplete = [s["system"] for s in summary if s["scored"] < s["items"]]
    if incomplete:
        print(f"Warning: not every item is scored for {', '.join(incomplete)}; systems are not comparable yet.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["synth", "score", "report", "all"], default="all")
    ap.add_argument("--systems", help="comma-separated subset of the config's systems")
    ap.add_argument("--device", default="auto", help="cuda, mps, cpu or auto")
    ap.add_argument("--rescore", action="store_true", help="drop existing scores (after changing a metric)")
    ap.add_argument("--only", help="comma-separated metrics (e.g. dialect) to add to existing scores, others kept")
    args = ap.parse_args()

    cfg, test, refs = load_config(args.config)
    systems = args.systems.split(",") if args.systems else list(cfg["systems"])
    unknown = [s for s in systems if s not in cfg["systems"]]
    if unknown:
        sys.exit(f"Unknown systems: {unknown}")
    items = item_paths(cfg, test, refs)
    absent = [i for i, p in items.items() if not p["ref_audio"].exists()]
    if absent:
        sys.exit(f"{len(absent)} reference clips not found, e.g. {items[absent[0]]['ref_audio']}")
    run_dir = EVAL_OUT / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    info = None
    if args.stage in ("synth", "all"):
        synth(cfg, items, run_dir, systems, args.device)
    if args.stage in ("score", "all"):
        info = score(
            cfg, items, run_dir, systems, args.device, args.rescore, args.only.split(",") if args.only else None
        )
    if args.stage in ("report", "all"):
        report(cfg, args.config, test, items, run_dir, systems, info)


if __name__ == "__main__":
    main()
