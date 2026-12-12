"""Tasks 2.2 / 2.3: listen to a Habibi checkpoint after a training stage.

  python train/habibi_check.py --run <run_dir> [--ckpt model_last.pt] [--weights ema|model] [--n 3]
  python train/habibi_check.py --run <run_dir> --ckpt base        # the untrained Habibi SAU, for comparison
  python train/habibi_check.py --run <run_dir> --ids drm_001508,drm_005074   # plus chosen clips

Synthesizes --n training sentences (memorization: after the overfit stage they should sound like the
originals) and --n dev sentences (never trained on: generalization) with one fixed reference clip from
the run's training split. Each output gets the original clip's length (fix_duration), so it lines up with
the original for listening. Writes <run_dir>/check/<ckpt>_<weights>/*.wav and index.json (text, original,
output). --weights model uses the raw trained weights; ema (default) is what inference normally loads.
"""

import argparse
import json
from importlib.resources import files
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def pick_reference(train_ids, clips):
    """A fixed training clip of 4-8 s (the first by id), with its transcript."""
    for i in train_ids:
        if 4.0 <= clips[i]["duration_s"] <= 8.0:
            return clips[i]
    return clips[train_ids[0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", default="model_last.pt", help="a file in <run>/habibi/ckpts, or 'base'")
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--config", default=HERE / "base.yaml", type=Path)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--ids", default="", help="extra clip ids, comma-separated")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from cached_path import cached_path
    from f5_tts.infer.utils_infer import load_model, load_vocoder
    from f5_tts.model import DiT
    from habibi_tts.infer.utils_infer import infer_process
    from omegaconf import OmegaConf

    cfg = yaml.safe_load(args.config.read_text())
    split = json.loads((args.run / "data" / "split.json").read_text())
    clips = json.loads((args.run / "data" / "clips.json").read_text())
    ref = pick_reference(split["train"], clips)
    items = [("train", i) for i in split["train"] if i != ref["id"]][: args.n] + [("dev", i) for i in split["dev"]][
        : args.n
    ]
    for i in filter(None, args.ids.split(",")):
        items.append(("train" if i in split["train"] else "dev", i))

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ckpt = (
        str(cached_path(cfg["habibi"]["init"]))
        if args.ckpt == "base"
        else str(args.run / "habibi" / "ckpts" / args.ckpt)
    )
    f5 = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    model = load_model(
        DiT,
        OmegaConf.to_container(f5.model.arch),
        ckpt,
        mel_spec_type="vocos",
        vocab_file=str(cached_path(cfg["habibi"]["vocab"])),
        use_ema=args.weights == "ema" or args.ckpt == "base",
        device=device,
    )
    vocoder = load_vocoder(vocoder_name="vocos", device=device)

    name = "base" if args.ckpt == "base" else f"{Path(args.ckpt).stem}_{args.weights}"
    out = args.run / "check" / name
    out.mkdir(parents=True, exist_ok=True)
    index = {"ckpt": args.ckpt, "weights": args.weights, "reference": ref, "items": []}
    # F5's preprocess_ref_audio_text rule: the reference text ends with ". " so the generated text starts cleanly
    ref_text = ref["text"].strip()
    ref_text = ref_text + " " if ref_text.endswith(".") else ref_text + ". "
    torch.manual_seed(cfg["seed"])
    for split_name, i in items:
        c = clips[i]
        wav, sr, _ = infer_process(
            ref["audio"],
            ref_text,
            c["text"],
            model,
            vocoder,
            mel_spec_type="vocos",
            show_info=lambda *a: None,
            nfe_step=args.nfe,
            fix_duration=ref["duration_s"] + c["duration_s"],
            device=device,
        )
        path = out / f"{split_name}_{i}.wav"
        sf.write(str(path), wav, sr)
        index["items"].append(
            {"split": split_name, "id": i, "text": c["text"], "original": c["audio"], "output": str(path)}
        )
        print(f"{split_name:5} {i}: {c['text']}", flush=True)
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
