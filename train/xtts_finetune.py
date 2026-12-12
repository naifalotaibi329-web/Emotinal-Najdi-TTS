"""Task 2.3 side experiment: fine-tune the XTTS-v2 GPT on a prepared run directory (Coqui recipe).

  python train/prepare_data.py --manifest <metadata.jsonl> --out <run_dir> --target xtts
  COQUI_TOS_AGREED=1 <xtts venv>/bin/python train/xtts_finetune.py --run <run_dir> --stage smoke|full

XTTS-v2 weights are under the Coqui Public Model License (non-commercial): read https://coqui.ai/cpml and
set COQUI_TOS_AGREED=1 yourself. Follows TTS/demos/xtts_ft_demo/utils/gpt_train.py (coqui-tts 0.28) with
the settings in train/xtts.yaml (stages: smoke = a few clips for one epoch, full = all clips). Only the GPT
is trained; the DVAE and HiFi-GAN decoder stay as released. Writes <run_dir>/xtts/training/<run>/
(checkpoints, best_model.pth by eval loss, TensorBoard logs) and the original files it started from
(config.json, vocab.json) for inference with models/xtts/infer.py (options model_path / config_path).
Eval loss is computed on the run's dev clips (prepare_data.py).
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FILES = ("dvae.pth", "mel_stats.pth", "vocab.json", "model.pth", "config.json")


class StopTraining(Exception):
    pass


class EarlyStop:
    """Count epochs whose dev loss did not beat the best so far (Trainer.best_loss, as for best_model.pth)."""

    def __init__(self, patience):
        self.patience, self.before, self.bad = patience, None, 0

    def start(self, trainer):
        self.before = trainer.best_loss["eval_loss"] if isinstance(trainer.best_loss, dict) else None

    def end(self, trainer):
        after = trainer.best_loss["eval_loss"]
        self.bad = 0 if self.before is None or after < self.before else self.bad + 1
        print(f"early stop: dev loss best {after:.4f}, {self.bad} epoch(s) without improvement", flush=True)
        if self.patience and self.bad >= self.patience:
            raise StopTraining(f"early stop: no better dev loss for {self.bad} epochs (epoch {trainer.epochs_done})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--config", default=HERE / "xtts.yaml", type=Path)
    ap.add_argument("--stage", default="full", help="a key of xtts.yaml `stages`")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--continue", dest="cont", action="store_true", help="resume the stage's latest run folder")
    args = ap.parse_args()
    args.run = args.run.resolve()

    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.configs.xtts_config import XttsAudioConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig
    from TTS.utils.manage import ModelManager

    x = yaml.safe_load(args.config.read_text())
    seed = yaml.safe_load((HERE / "base.yaml").read_text())["seed"]
    stage = x["stages"][args.stage]
    epochs, batch, accum = stage["epochs"], x["batch_size"], x["grad_accumulation"]
    patience = stage.get("patience")  # stop after this many epochs without a better dev loss

    out = args.run / "xtts" / args.stage
    base = args.run / "xtts" / "original"  # the released XTTS-v2 files, shared by all stages
    base.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    todo = [x["init"] + f for f in FILES if not (base / f).exists()]
    if todo:
        ModelManager._download_model_files(todo, str(base), progress_bar=True)

    data = args.run / "data" / "xtts"
    train_csv = "metadata_train.csv"
    if "clips" in stage:  # smoke: the first N training clips (the split is already shuffled by id order)
        lines = (data / train_csv).read_text(encoding="utf-8").splitlines()
        train_csv = f"metadata_train_{args.stage}.csv"
        (data / train_csv).write_text("\n".join(lines[: stage["clips"] + 1]) + "\n", encoding="utf-8")
    dataset = BaseDatasetConfig(  # audio paths in the CSVs are relative to the dataset root
        formatter="coqui",
        dataset_name="najdi",
        path=(data / "audio_root.txt").read_text().strip(),
        meta_file_train=str(data / train_csv),
        meta_file_val=str(data / "metadata_eval.csv"),
        language=x["language"],
    )
    model_args = GPTArgs(
        max_conditioning_length=132300,  # 6 s
        min_conditioning_length=66150,  # 3 s
        debug_loading_failures=False,
        max_wav_length=int(x["max_wav_s"] * 22050),
        max_text_length=x["max_text_tokens"],
        mel_norm_file=str(base / "mel_stats.pth"),
        dvae_checkpoint=str(base / "dvae.pth"),
        xtts_checkpoint=str(base / "model.pth"),
        tokenizer_file=str(base / "vocab.json"),
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    config = GPTTrainerConfig(
        epochs=epochs,
        output_path=str(out / "training"),
        model_args=model_args,
        run_name="xtts_gpt",
        project_name="najdi_tts",
        dashboard_logger="tensorboard",
        audio=XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000),
        datasets=[dataset],
        batch_size=batch,
        batch_group_size=48,
        eval_batch_size=batch,
        num_loader_workers=args.workers,
        eval_split_max_size=256,
        print_step=50,
        plot_step=100,
        log_model_step=100,
        save_step=x["save_step"],
        save_n_checkpoints=x["keep_last"],
        save_checkpoints=True,
        save_best_after=0,
        print_eval=False,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=x["learning_rate"],
        lr_scheduler="MultiStepLR",
        lr_scheduler_params={"milestones": [50000 * 18, 150000 * 18, 300000 * 18], "gamma": 0.5, "last_epoch": -1},
        test_sentences=[],
        training_seed=seed,
    )
    model = GPTTrainer(config)
    train_samples, eval_samples = load_tts_samples(config, eval_split=True)  # eval = metadata_eval.csv (dev clips)
    (out / "plan.json").write_text(
        json.dumps(
            {"epochs": epochs, "batch_size": batch, "grad_accumulation": accum, "train_clips": len(train_samples),
             "eval_clips": len(eval_samples), "stage": args.stage, "config": x},
            indent=1,
        )
    )  # fmt: skip
    print(f"XTTS: {len(train_samples)} train / {len(eval_samples)} eval clips, {epochs} epochs", flush=True)
    runs = sorted((out / "training").glob("xtts_gpt-*")) if args.cont else []
    if args.cont and not runs:
        sys.exit(f"--continue: no run folder in {out / 'training'}")
    stop = EarlyStop(patience)
    trainer = Trainer(
        TrainerArgs(
            continue_path=str(runs[-1]) if runs else "",
            skip_train_epoch=False,
            start_with_eval=False,
            grad_accum_steps=accum,
        ),
        config,
        output_path=str(out / "training"),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
        callbacks={"on_epoch_start": stop.start, "on_epoch_end": stop.end},
        parse_command_line_args=False,  # the Trainer would otherwise read this script's own flags (--continue)
    )
    trainer.config.epochs = epochs  # a continued run reads the old config.json; the cap comes from xtts.yaml
    try:
        trainer._fit()  # Trainer.fit() without its catch-all, so the early stop ends cleanly
    except StopTraining as e:
        print(e, flush=True)
    trainer.dashboard_logger.finish()


if __name__ == "__main__":
    main()
