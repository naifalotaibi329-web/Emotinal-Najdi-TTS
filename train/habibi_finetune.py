"""Tasks 2.2 / 2.3: fine-tune Habibi-TTS (Specialized SAU, F5-TTS v1 Base) on a prepared run directory.

  python train/habibi_finetune.py --run <run_dir> --stage overfit|small|full    # after prepare_data.py
  python train/habibi_finetune.py --run <run_dir> --stage full --dry-run        # build only, print the plan

Uses F5-TTS's own model (CFM + DiT) and Trainer. Settings: train/base.yaml `habibi`, with the overrides of
the chosen `stages` entry (overfit and small are development checks; `full` is the RQ2 run, the same for
2.2 and 2.3). The Habibi checkpoint is copied into <run_dir>/habibi/ckpts as pretrained_*.safetensors,
which F5's Trainer loads at the start (the f5-tts_finetune-cli mechanism). Rerunning resumes from
model_last.pt. The Trainer counts epochs, so epochs = max_updates / batches per epoch; the learning rate
warms up, then decays linearly to 0 at the last update.

EMA: the released checkpoint carries its EMA step counter (1.6 M), so F5 would fine-tune with the EMA decay
already at its maximum (0.9999, updated every 10 steps) and the EMA weights, which inference uses, would
stay close to the base model for tens of thousands of updates. The copy resets that counter to 0, so the
EMA warms up as in a fresh run.
Text: raw characters, Habibi's vocab.txt (prepare_data.py reports its coverage); the Specialized model takes
no dialect tag, the same as models/habibi/infer.py at inference time.
"""

import argparse
import json
import math
from importlib.resources import files
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def settings(cfg, stage):
    if stage not in cfg["stages"]:
        raise SystemExit(f"unknown stage {stage!r}; base.yaml has {list(cfg['stages'])}")
    overrides = {k: v for k, v in cfg["stages"][stage].items() if k not in ("clips", "hours")}
    unknown = set(overrides) - set(cfg["habibi"])
    if unknown:
        raise SystemExit(f"stage {stage!r} overrides unknown settings {sorted(unknown)}")
    return {**cfg["habibi"], **overrides}


def copy_init(src, dest):
    """The starting checkpoint with the EMA step counter reset (see the module docstring)."""
    import torch
    from safetensors.torch import load_file, save_file

    state = load_file(str(src))
    old = int(state["step"]) if "step" in state else None
    state["step"] = torch.zeros_like(state["step"]) if "step" in state else torch.tensor(0)
    save_file(state, str(dest))
    print(f"starting checkpoint {src.name}: EMA step {old} -> 0", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--stage", required=True, help="overfit | small | full (base.yaml `stages`)")
    ap.add_argument("--config", default=HERE / "base.yaml", type=Path)
    ap.add_argument("--keep-last", type=int, help="numbered checkpoints to keep (storage only, not a training setting)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--logger", default="tensorboard", choices=["tensorboard", "none"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.run = args.run.resolve()

    import os

    import torch
    from cached_path import cached_path
    from datasets import Dataset as ArrowDataset
    from f5_tts.model import CFM, DiT, Trainer
    from f5_tts.model.dataset import CustomDataset, DynamicBatchSampler
    from f5_tts.model.utils import get_tokenizer
    from omegaconf import OmegaConf
    from torch.utils.data import SequentialSampler

    cfg = yaml.safe_load(args.config.read_text())
    h = settings(cfg, args.stage)
    summary = json.loads((args.run / "data" / "summary.json").read_text())
    if summary["stage"] != args.stage:
        raise SystemExit(f"{args.run} was prepared for stage {summary['stage']!r}, not {args.stage!r}")
    plan_path = args.run / "habibi" / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text())["settings"] != h:
        raise SystemExit(f"{plan_path} has different settings: a resumed run must keep them (use a new run dir)")

    f5 = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    mel = OmegaConf.to_container(f5.model.mel_spec)
    mel_kwargs = {k: mel[k] for k in ("n_fft", "hop_length", "win_length", "n_mel_channels", "target_sample_rate")}
    mel_kwargs["mel_spec_type"] = mel["mel_spec_type"]

    vocab_map, vocab_size = get_tokenizer(str(cached_path(h["vocab"])), "custom")
    model = CFM(
        transformer=DiT(
            **OmegaConf.to_container(f5.model.arch), text_num_embeds=vocab_size, mel_dim=mel["n_mel_channels"]
        ),
        mel_spec_kwargs=mel_kwargs,
        vocab_char_map=vocab_map,
    )

    data_dir = args.run / "data" / "habibi"
    # f5-tts 1.1.22 load_dataset(dataset_type="CustomDatasetPath") references an unset variable; build it directly
    durations = json.loads((data_dir / "duration.json").read_text())["duration"]
    dataset = CustomDataset(
        ArrowDataset.from_file(str(data_dir / "raw.arrow")), durations=durations, preprocessed_mel=False, **mel_kwargs
    )
    n_batches = len(DynamicBatchSampler(SequentialSampler(dataset), h["batch_frames"], max_samples=h["max_samples"]))
    per_epoch = math.ceil(n_batches / h["grad_accumulation"])
    epochs = math.ceil(h["max_updates"] / per_epoch)
    plan = {
        "stage": args.stage,
        "train_clips": summary["train_clips"],
        "train_hours": summary["train_hours"],
        "updates_per_epoch": per_epoch,
        "epochs": epochs,
        "total_updates": per_epoch * epochs,
        "device": "cuda" if torch.cuda.is_available() else "cpu/mps",
    }
    print(json.dumps(plan, indent=1), flush=True)

    ckpts = args.run / "habibi" / "ckpts"
    ckpts.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({**plan, "settings": h}, indent=1))
    if not any(p.suffix in (".pt", ".safetensors") for p in ckpts.iterdir()):
        src = Path(cached_path(h["init"]))
        copy_init(src, ckpts / f"pretrained_{src.name}")
    if args.dry_run:
        return

    cuda = torch.cuda.is_available()
    os.chdir(args.run / "habibi")  # F5's Trainer writes TensorBoard logs to ./runs/<run name>
    trainer = Trainer(
        model,
        epochs,
        h["learning_rate"],
        num_warmup_updates=h["warmup_updates"],
        save_per_updates=h["save_every"],
        keep_last_n_checkpoints=args.keep_last if args.keep_last is not None else h["keep_last"],
        checkpoint_path=str(ckpts),
        batch_size_per_gpu=h["batch_frames"],
        batch_size_type="frame",
        max_samples=h["max_samples"],
        grad_accumulation_steps=h["grad_accumulation"],
        max_grad_norm=h["max_grad_norm"],
        logger=None if args.logger == "none" else args.logger,
        log_samples=cuda,  # a sample per saved checkpoint (needs the vocoder)
        last_per_updates=h["last_every"],
        accelerate_kwargs={"mixed_precision": h["precision"]} if cuda else {},
        mel_spec_type=mel["mel_spec_type"],
        wandb_run_name="habibi",
    )
    trainer.train(dataset, num_workers=args.workers, resumable_with_seed=cfg["seed"])


if __name__ == "__main__":
    main()
