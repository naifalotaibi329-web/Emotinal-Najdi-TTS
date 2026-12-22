# Najdi TTS: fine-tuning XTTS-v2 on single-speaker synthetic speech

Text-to-speech that speaks the **Najdi dialect** of central Saudi Arabia. We generated a 28.7-hour
synthetic Najdi corpus in one voice, fine-tuned the GPT part of XTTS-v2 on it, and evaluated the result
on natural Najdi recordings against the pretrained model and four public Najdi and Saudi TTS models.
MSc AI project, Group 3, Imam Mohammad Ibn Saud Islamic University.

Paper: *Fine-Tuning XTTS-v2 on Single-Speaker Synthetic Speech for Najdi Arabic Text-to-Speech*
(Alotaibi, Aldekhiyl, Almutairi, Almutairi, AlHumoud).

## Research question

> Can synthetic Najdi speech from a single speaker fine-tune a pretrained zero-shot TTS model to produce
> good-quality Najdi speech, also in the voices of other speakers?

Quality is judged on four criteria, each against the pretrained model and natural Najdi recordings:
intelligibility (CER/WER of an Arabic recognizer), dialect (a dialect-vs-MSA classifier), naturalness
(UTMOS, secondary) and voice cloning (speaker similarity to the reference, and to the training voice).

## What was built

```
Claude-written Najdi text ──► one cloned Saudi voice ──► 28.7 h synthetic corpus ──► XTTS-v2 GPT fine-tune
   (20,485 sentences)          (commercial TTS service)     (24 kHz, 1.4–8.9 s clips)        │
                                                                                            ▼
                               173 natural Najdi clips from 13 SADA TV shows, each read in the voice
                               of an unseen reference speaker: CER/WER, P(dialect), UTMOS, speaker sim
```

1. **Synthetic corpus** (`synth/`). 20,485 everyday Najdi sentences (no diacritics, digits or Latin
   letters), each read once in one consented, cloned male Saudi voice: 28.7 h. Automatic checks: one
   clip per sentence, speaking rate 7–18 chars/s (median 12.1). 200 clips (seed 7) form the dev set.
   Available on request for non-commercial research.
2. **Fine-tuning** (`train/xtts_finetune.py`, `train/xtts.yaml`). Coqui recipe (coqui-tts 0.28), GPT
   part only (441 M of 518 M parameters); DVAE and HiFi-GAN frozen. AdamW, LR 5e-6, batch 4 × 63
   accumulation, early stop on dev loss with a 40-epoch cap, best dev-loss checkpoint kept.
3. **Held-out test set** (`testset/`). 245 SADA clips reviewed by a native Najdi speaker, 173 kept and
   frozen by file hash. Each item has a fixed reference clip of the same speaker. No test speaker or
   sentence is in the corpus.
4. **Evaluation pipeline** (`eval/`, `models/`, `najdi-classifier/`). Every system reads the 173
   sentences with seed 0. Metrics: CER/WER with Cohere Transcribe Arabic, P(dialect) from our SADA-trained
   classifier (test AUC 0.945; 0.896 against a native listener), UTMOS, ECAPA-TDNN speaker similarity.
   Means with 95% bootstrap CIs (2,000 resamples), paired bootstrap for every difference.
5. **Native Najdi speaker test** (`eval/najdi_vote.py`). Clips of 20 test sentences per system, marked
   Najdi / other dialect / MSA by three native Najdi listeners from the team.

## Results (173 held-out items)

| System | Training data | CER ↓ | WER ↓ | P(dialect) ↑ | UTMOS ↑ | Speaker sim ↑ | Heard as Najdi ↑ |
|---|---|---|---|---|---|---|---|
| Natural recordings (SADA) | – | 0.105 | 0.246 | 0.819 | 1.84 | – | 0.67 |
| XTTS-v2, pretrained | – | 0.083 | 0.162 | 0.453 | 2.21 | 0.576 | 0.04 |
| **XTTS-v2, fine-tuned (ours)** | 28.7 h synthetic, 1 voice | **0.030** | **0.109** | 0.761 | 2.81 | 0.493 | 0.83 |
| Habibi SAU | natural, incl. SADA | 0.071 | 0.149 | 0.745 | 1.73 | 0.717 | 0.61 |
| NAMAA-Saudi-TTS-V2 | ~18.4 h natural + Habibi SAU | 0.084 | 0.164 | 0.743 | 1.72 | **0.720** | 0.60 |
| Fasee7-Najdi-Small | in-house Najdi (LoRA) | 0.084 | 0.212 | 0.779 | 2.06 | 0.541 | 0.57 |
| OmniVoice-Najdi | ~85.6 h podcast, 1 speaker | 0.091 | 0.192 | 0.731 | 2.43 | 0.543 | 0.71 |
| Magpie-TTS-Saudi-Arabic (no cloning) | Saudi, 1 female voice | 0.033 | 0.131 | **0.812** | 2.80 | 0.132 | **0.84** |

- Fine-tuning lowered CER from 0.083 to 0.030, raised P(dialect) from 0.453 to 0.761 and UTMOS from
  2.21 to 2.81 (all significant in the paired bootstrap).
- Similarity to the requested speaker fell from 0.576 to 0.493, while similarity to the synthetic
  training voice rose from 0.170 to 0.332: the dialect came with a pull toward the training voice.
- Against the public models, ours had the lowest WER; its dialect score was level with the cloning
  models, but it kept the reference voice less well than any of them.
- Three native Najdi listeners (158, 143 and 160 of the 160 clips) heard 83% of our clips as Najdi, against
  4% before fine-tuning (+0.79, 95% CI 0.67 to 0.90); each of the three heard the gain. The first two agreed
  on 82% of the clips both labelled (kappa 0.47), the third with them on 50% and 48% (kappa 0.15 and 0.16).
  They could see the model names, so the test supports, but does not replace, the automatic dialect score.

Full tables with CIs: `outputs/eval/heldout/results.md` (git-ignored), summarised in
[`docs/worklog/2.3.md`](docs/worklog/2.3.md).

## Repository map

| Folder | What |
|---|---|
| [`synth/`](synth) | Synthetic corpus: sentence generation, synthesis, merging, manifests |
| [`train/`](train/README.md) | Data preparation and the XTTS-v2 fine-tuning recipe (`prepare_data.py`, `xtts_finetune.py`, `xtts.yaml`) |
| [`testset/`](testset/README.md) | Builds the 173-item held-out Najdi test set from SADA |
| [`models/`](models) | One inference adapter per TTS system, all called the same way by the pipeline |
| [`eval/`](eval/README.md) | Evaluation pipeline (synthesize, score, report) and listening tools (`review_app/`, `najdi_vote.py`) |
| [`najdi-classifier/`](najdi-classifier/README.md) | Dialect-vs-MSA speech classifier behind P(dialect) |
| [`docs/`](docs) | Architecture, evaluation plan, and one worklog per task in `docs/worklog/` |

Datasets, audio and model weights are not in git. The fine-tuned model is on Hugging Face
(`nsa01n/xtts-v2-najdi-synthetic`, private; access on request).

## Quick start

```bash
# fine-tune (GPU server)
python3 train/prepare_data.py --manifest <dataset>/data/train/metadata.jsonl --out runs/xtts --target xtts
COQUI_TOS_AGREED=1 xtts-venv/bin/python train/xtts_finetune.py --run runs/xtts --stage full

# score and report on the held-out set (each model adapter has its own venv under models/<name>/.venv)
uv venv eval/.venv --python 3.11
uv pip install --python eval/.venv/bin/python -r eval/requirements.txt
eval/.venv/bin/python eval/run.py --config eval/configs/heldout.json --stage score --systems xtts_2_3
eval/.venv/bin/python eval/run.py --config eval/configs/heldout.json --stage report

# native speaker test
eval/.venv/bin/python eval/najdi_vote.py make  --config eval/configs/heldout.json --items 20
eval/.venv/bin/python eval/najdi_vote.py score --config eval/configs/heldout.json --labels votes/*.csv
```

Details: [`eval/README.md`](eval/README.md).

## Limitations

One synthetic training voice (no multi-speaker comparison); three non-blind listeners; the dialect
classifier separates dialect from MSA, not Najdi from other Saudi dialects; recognizer errors are mixed
into CER/WER; no diacritics, so ambiguous words follow the generator's reading; test set from SADA TV
only, which some public models may have seen; one seed per system.

## Licensing

Research use only. SADA is CC BY-NC-SA 4.0; the Habibi Saudi checkpoints are CC BY-NC-SA 4.0. Model and
data licences are recorded in [`docs/worklog/0.5.md`](docs/worklog/0.5.md).

## Team

Naif Alotaibi, Mohammed Aldekhiyl (project manager), Mohammed Alasiri, Meshal Almutairi, Waleed
Almutairi. Supervisor: Sarah AlHumoud.

### Contributing

```bash
bash .agents/skills/najdi-commit/scripts/install-hooks.sh   # hooks + lint/spacing checks
```

Work goes through the agent skills in `.agents/skills/` (`najdi-start`, `najdi-commit`, `najdi-pr`):
every commit carries a task ID, is documented in `docs/worklog/<task-id>.md` and pushed; nobody commits
directly to `main`. Code style: ruff (`ruff.toml`) and the checks in `.pre-commit-config.yaml`.
