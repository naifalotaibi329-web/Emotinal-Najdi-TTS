# train/: fine-tuning for Training #1 (2.2, natural) and Training #2 (2.3, synthetic)

RQ2 rule (`docs/architecture.md` §5): both runs use `base.yaml` unchanged; only the training manifest
differs. Change a value in `base.yaml` only before both runs, and log why in the worklog.

| File | What |
|---|---|
| `base.yaml` | The shared config: seed, dev split, Habibi and XTTS hyperparameters |
| `prepare_data.py` | Manifest → run directory: fixed-seed dev split, F5-TTS arrow files, XTTS CSVs, summary (hours, vocab coverage) |
| `habibi_finetune.py` | Habibi-TTS Specialized SAU (F5-TTS v1 Base) fine-tune with F5's Trainer; resumes from `model_last.pt` |
| `xtts_finetune.py` | XTTS-v2 GPT fine-tune (Coqui recipe); **not tested yet** |
| `habibi_colab.ipynb` | Colab (H100 / A100): download the data → discovery → prepare → smoke run → training → export |

## Habibi on Colab

Open `train/habibi_colab.ipynb` in Colab (*File → Open notebook → GitHub*, branch
`naif/2.3-synthetic-training`), set the runtime to H100, add the secrets `HF_TOKEN` and `GITHUB_TOKEN`,
and run all cells. Checkpoints go to Google Drive (`MyDrive/najdi-tts/2.3-synthetic-habibi`); after a
disconnect, run all cells again and training resumes.

## Elsewhere (a GPU machine with the repo)

```bash
python train/prepare_data.py --manifest <manifest.jsonl> --out <run_dir>
python train/habibi_finetune.py --run <run_dir>                     # add --dry-run to see the plan only
COQUI_TOS_AGREED=1 python train/xtts_finetune.py --run <run_dir>    # after reading https://coqui.ai/cpml
```

Environments: `models/habibi/.venv` (Habibi) and `models/xtts/.venv` (XTTS), plus `tensorboard` for logs.
Checkpoints, logs and exports stay out of git (link them in the worklog).
