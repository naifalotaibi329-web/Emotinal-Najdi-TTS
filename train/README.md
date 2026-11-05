# train/: fine-tuning for Training #1 (2.2, natural) and Training #2 (2.3, synthetic)

RQ2 rule (`docs/architecture.md` §5): both runs use `base.yaml` unchanged; only the training manifest
differs. Change a value in `base.yaml` only before both runs, and log why in the worklog.

| File | What |
|---|---|
| `base.yaml` | The shared config: seed, dev split, Habibi and XTTS hyperparameters |
| `prepare_data.py` | Manifest → run directory: fixed-seed dev split, F5-TTS arrow files, XTTS CSVs, summary (hours, vocab coverage) |
| `habibi_finetune.py` | Habibi-TTS Specialized SAU (F5-TTS v1 Base) fine-tune with F5's Trainer; resumes from `model_last.pt` |
| `xtts_finetune.py` | XTTS-v2 GPT fine-tune (Coqui recipe); **not tested yet** |
| `habibi_colab.ipynb` | Self-contained Colab notebook (H100 / A100): settings → download the data → discovery → prepare → smoke run → training → export |
| `build_colab.py` | Generates `habibi_colab.ipynb` from `base.yaml`, `prepare_data.py` and `habibi_finetune.py`; rebuild after changing them |

## Habibi on Colab

The notebook is self-contained: the **Settings** cell holds `base.yaml`, and the training code is
embedded, so nothing is cloned on Colab. Upload `train/habibi_colab.ipynb` to Colab, set the runtime to
H100, add the secret `HF_TOKEN` (read access to the dataset), and run all cells. Checkpoints go to Google
Drive (`MyDrive/najdi-tts/2.3-synthetic-habibi`); after a disconnect, run all cells again and training
resumes. Record the **settings fingerprint** the notebook prints (sha256 of `base.yaml`; the repo's
current one starts `a64cf43bc8abe9dd`): 2.2 must train with the same one.

Never edit the notebook's code by hand: change the repo files, then rebuild:

```bash
najdi-classifier/.venv/bin/python train/build_colab.py train/habibi_colab.ipynb   # any Python with nbformat
```

## Elsewhere (a GPU machine with the repo)

```bash
python train/prepare_data.py --manifest <manifest.jsonl> --out <run_dir>
python train/habibi_finetune.py --run <run_dir>                     # add --dry-run to see the plan only
COQUI_TOS_AGREED=1 python train/xtts_finetune.py --run <run_dir>    # after reading https://coqui.ai/cpml
```

Environments: `models/habibi/.venv` (Habibi) and `models/xtts/.venv` (XTTS), plus `tensorboard` for logs.
Checkpoints, logs and exports stay out of git (link them in the worklog).
