"""Task 3.1: check that a speaker-similarity model can tell voices apart before trusting its scores.

  eval/.venv/bin/python eval/calibrate_speaker_sim.py --config eval/configs/smoke.json --systems f5tts,xtts

1. Real clips: every same-speaker pair vs every different-speaker pair, from the 1.2 12-voice set
   (outputs/synthetic) plus the reference clips of the test set. Reports AUC and EER per backend.
2. System outputs: similarity of each output to its own reference ("target") and to clips of the other
   voices ("impostor"). A useful backend gives target well above impostor; "wins" is the share of
   items whose target beats every impostor.
Output: outputs/eval/<config name>/speaker_sim_calibration.md
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_OUT, ROOT, read_jsonl  # noqa: E402
from metrics import device_name, load_audio, load_speaker_model  # noqa: E402
from run import item_paths, load_config  # noqa: E402

BACKENDS = {
    "wavlm": {"backend": "wavlm", "model": "microsoft/wavlm-base-plus-sv"},
    "ecapa": {"backend": "ecapa", "model": "speechbrain/spkrec-ecapa-voxceleb"},
}


def auc_eer(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    best = None
    for t in np.unique(np.concatenate([pos, neg])):
        frr, far = (pos < t).mean(), (neg >= t).mean()
        if best is None or abs(frr - far) < best[0]:
            best = (abs(frr - far), (frr + far) / 2)
    return auc, float(best[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--systems", default="", help="comma-separated systems whose outputs to check")
    ap.add_argument("--voices", default="outputs/synthetic", help="multi-speaker set with manifest.jsonl")
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg, test, refs = load_config(args.config)
    items = item_paths(cfg, test, refs)
    run_dir = EVAL_OUT / cfg["name"]
    vroot = ROOT / args.voices
    clips = [(r["speaker_id"], vroot / r["audio_path"]) for r in read_jsonl(vroot / "manifest.jsonl")]
    test_spk = {t["id"]: t["speaker_id"] for t in test}
    seen = set()
    for i, p in items.items():
        if p["ref_audio"] not in seen:
            seen.add(p["ref_audio"])
            clips.append((test_spk[i], p["ref_audio"]))
    systems = [s for s in args.systems.split(",") if s]
    device = device_name(args.device)

    lines = [
        f"# Speaker-similarity calibration: {cfg['name']}",
        "",
        f"{len(clips)} real clips, {len({s for s, _ in clips})} voices ({args.voices} + test references).",
        "",
        "| Backend | Same-voice mean | Different-voice mean | AUC ↑ | EER ↓ |",
        "|---|---|---|---|---|",
    ]
    sys_lines = [
        "",
        "| Backend | System | Target mean | Impostor mean | Margin ↑ | Wins ↑ |",
        "|---|---|---|---|---|---|",
    ]
    for name in args.backends.split(","):
        model = load_speaker_model(BACKENDS[name], device)
        cache = {}

        def emb(path, model=model, cache=cache):  # bind this backend's model and cache
            if path not in cache:
                import torch

                with torch.no_grad():
                    e = model(load_audio(path)).flatten()
                cache[path] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            return cache[path]

        same, diff = [], []
        for (sa, pa), (sb, pb) in itertools.combinations(clips, 2):
            (same if sa == sb else diff).append(float(emb(pa) @ emb(pb)))
        auc, eer = auc_eer(same, diff)
        lines.append(f"| {name} | {np.mean(same):.3f} | {np.mean(diff):.3f} | {auc:.3f} | {eer:.3f} |")
        print(lines[-1], flush=True)

        for s in systems:
            tgt, imp, wins = [], [], 0
            for i, p in items.items():
                out = run_dir / s / "wavs" / f"{i}.wav"
                if not out.exists():
                    continue
                t = float(emb(out) @ emb(p["ref_audio"]))
                others = [float(emb(out) @ emb(c)) for spk, c in clips if spk != test_spk[i]]
                tgt.append(t)
                imp.extend(others)
                wins += t > max(others)
            if tgt:
                sys_lines.append(
                    f"| {name} | {s} | {np.mean(tgt):.3f} | {np.mean(imp):.3f} | "
                    f"{np.mean(tgt) - np.mean(imp):.3f} | {wins}/{len(tgt)} |"
                )
                print(sys_lines[-1], flush=True)

    text = "\n".join(lines + sys_lines) + "\n"
    out = run_dir / "speaker_sim_calibration.md"
    out.write_text(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
