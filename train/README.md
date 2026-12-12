# train/: Habibi-TTS fine-tuning for Training #1 (2.2, natural) and Training #2 (2.3, synthetic)

RQ2 rule (`docs/architecture.md` §5): both runs use `base.yaml` unchanged; only the training manifest
differs. Change a value in `base.yaml` only before both runs, and log why in the worklog.

| File | What |
|---|---|
| `base.yaml` | The shared config: seed, dev split, Habibi settings (the `full` RQ2 run) and the `stages` ladder |
| `prepare_data.py` | Manifest → run directory for a stage: fixed-seed subset, dev split, F5-TTS arrow files, summary |
| `habibi_finetune.py` | Habibi-TTS Specialized SAU (F5-TTS v1 Base) fine-tune with F5's Trainer, per stage; resumes from `model_last.pt` |
| `habibi_check.py` | After a stage: synthesizes training and dev sentences from a checkpoint (EMA or raw weights, or base Habibi) |
| `habibi_colab.ipynb` | Self-contained Colab notebook: settings → download → discovery → train a stage → check it → export |
| `vast_setup.sh` | One-time setup of a rented GPU machine (vast.ai): venv with the pinned packages, dataset, Habibi checkpoint |
| `vast_stage.sh` | Runs one stage in the background on that machine (`overfit` / `small` / `full`), or `--check` after it |
| `build_colab.py` | Generates `habibi_colab.ipynb` from the four files above; rebuild after changing any of them |

## The ladder: overfit → small → full

| Stage | Data | Updates | Purpose |
|---|---|---|---|
| `overfit` | 32 clips | 1,500 (LR 5e-5) | The pipeline can learn: training sentences come out like the originals |
| `small` | ~2 h | 4,000 (full-run LR) | The settings improve the voice on unseen dev sentences |
| `full` | all (28.7 h for 2.3) | 40,000 | The RQ2 run; 2.2 uses exactly the same settings |

Only `full` counts for RQ2. The stages share `base.yaml`, so its fingerprint covers them all.

## Habibi on vast.ai (the way we run it)

```bash
scp -P <port> -r train root@<host>:/workspace/najdi/                # from the repo root on the Mac
ssh -p <port> root@<host>
/workspace/venv/bin/hf auth login     # after vast_setup.sh made the venv; yourself, read access
bash /workspace/najdi/train/vast_setup.sh                           # once
bash /workspace/najdi/train/vast_stage.sh overfit                   # then: tail -f /workspace/runs/overfit/train.log
bash /workspace/najdi/train/vast_stage.sh overfit --check           # samples in /workspace/runs/overfit/check/
scp -P <port> -r root@<host>:/workspace/runs/overfit/check outputs/train-checks/overfit   # listen on the Mac
```

Then `small` and `full` the same way. Rent an 80 GB GPU (H100 / A100 80 GB): `batch_frames` is sized for it.

## Habibi on Colab (alternative)

The notebook is self-contained: the **Settings** cell holds `base.yaml`, and the training code is
embedded, so nothing is cloned on Colab. Upload `train/habibi_colab.ipynb` to Colab, set the runtime to
H100, add the secret `HF_TOKEN` (read access to the dataset), and run all cells. Checkpoints go to Google
Drive (`MyDrive/najdi-tts/2.3-synthetic-habibi`); after a disconnect, run all cells again and training
resumes. Record the **settings fingerprint** the notebook prints (sha256 of `base.yaml`; the repo's
current one starts `d3bec36c390fc961`): 2.2 must train with the same one.

Never edit the notebook's code by hand: change the repo files, then rebuild:

```bash
najdi-classifier/.venv/bin/python train/build_colab.py train/habibi_colab.ipynb   # any Python with nbformat
```

## Try the trained model (Colab)

`habibi_try.ipynb` speaks any phrases with the 2.3 model (private HF repo
`nsa01n/habibi-tts-najdi-synthetic`, update 40,290 EMA), optionally next to the untrained Habibi SAU.
Upload it to Colab (File → Upload notebook), pick a T4 GPU, run the cells in order, and log in with
your own Hugging Face token. Edit the phrase list in section 6. Rebuild after changing the builder:
`najdi-classifier/.venv/bin/python train/build_try_colab.py train/habibi_try.ipynb`.

## Elsewhere (a GPU machine with the repo)

```bash
python train/prepare_data.py --manifest <manifest.jsonl> --out <run_dir> --stage overfit
python train/habibi_finetune.py --run <run_dir> --stage overfit          # add --dry-run to see the plan only
python train/habibi_check.py --run <run_dir> --weights model             # listen in <run_dir>/check/
```

Environment: `models/habibi/.venv` plus `tensorboard`. Checkpoints, logs and exports stay out of git
(link them in the worklog).
