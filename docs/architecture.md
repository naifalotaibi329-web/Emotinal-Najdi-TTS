# System architecture

Task 0.2 · Owners: Mohammed Aldekhiyl, Naif Alotaibi · Reviewer: Mohammed Alasiri
Status: **Draft**. Model-specific choices stay open until the related work review (0.1) and model
selection (2.1) are finished. Each choice still open is marked *open* and listed in
[Open decisions](#8-open-decisions).

This document describes the components of the Emotional Najdi TTS system, the artifacts that pass
between them, and the task that owns each one. Its purpose is to let every task in the plan start
from agreed inputs and outputs.

## 1. Goal and scope

- **Input:** Arabic text (Najdi wording) plus an emotion: neutral, happy, sad or angry.
- **Output:** Najdi-dialect speech in that emotion.
- **Approach:** fine-tune one pretrained open-source TTS model (F5-TTS, XTTS or CosyVoice; chosen in
  2.1). We do not train from scratch.
- **Research questions:**
  - RQ1: Najdi fine-tuning compared with the pretrained baseline.
  - RQ2: natural compared with synthetic training data.
  - RQ3: reference-audio emotion prompting compared with trained emotion control.
- **Out of scope:** other dialects or MSA as output, extra emotions or intensity control,
  speech-to-speech, real-time use.

## 2. Overview

```mermaid
flowchart LR
  subgraph DATA["A. Data pipeline"]
    SADA[(SADA)] --> F11["1.1 SADA filter<br/>20–30 h Najdi"]
    F11 --> E13["1.3 Manual emotion labels"]
    E13 --> C35["3.5 Emotion classifier"]
    C35 --> E14["1.4 Semi-supervised<br/>emotion labels"]
    E13 --> E14
    POD[(Podcasts)] --> G15["1.5 STT transcripts +<br/>TTS-generated data"]
    G15 --> S12["1.2 Synthetic Najdi set"]
    F11 --> S12
    F11 --> N16["1.6 Text normalization"]
    G15 --> N16
  end

  subgraph TEST["Held-out (never trained on)"]
    T04["0.4 Najdi test set"]
  end

  subgraph MODEL["B–D. Model"]
    SEL["2.1 Model selection"] --> BASE["3.3 Baseline<br/>(pretrained)"]
    SEL --> TR1["2.2 Training #1<br/>natural data"]
    SEL --> TR2["2.3 Training #2<br/>synthetic data"]
    TR1 --> ZS["2.4 Zero-shot<br/>reference prompting"]
    TR1 --> EM["2.5 Trained<br/>emotion control"]
  end

  subgraph EVAL["E. Evaluation"]
    P31["3.1 TTS eval pipeline<br/>UTMOS · CER/WER · emotion acc."]
    P36["3.6 Listening test"]
    P37["3.7 Analysis per RQ"]
  end

  N16 --> TR1
  S12 --> TR2
  E13 --> ZS
  E14 --> EM
  P31 --> SEL
  T04 --> P31
  BASE & TR1 & TR2 & ZS & EM --> P31
  TR1 & TR2 & ZS --> P36
  P31 & P36 --> P37
  P37 --> IMP["2.6 Improve"]
```

## 3. Data pipeline (A)

### 3.1 Common manifest format

All datasets are described by **manifest files** (one JSONL row per clip). Audio stays outside git,
on Hugging Face Hub or the shared drive. Training, evaluation and labeling code read only manifests,
so every source plugs into the same loaders.

| Field | Example | Notes |
|---|---|---|
| `id` | `sada_000123_04` | unique across all sources |
| `audio_path` | `sada/000123_04.wav` | relative to the dataset root |
| `text` | raw transcript | as provided by the source or by STT |
| `text_norm` | normalized text | filled by 1.6 |
| `speaker_id` | `sada_spk_57` | used for speaker-disjoint splits |
| `source` | `sada` · `synthetic` · `podcast` | |
| `duration_s` | `6.4` | |
| `emotion` | `neutral` · `happy` · `sad` · `angry` · null | |
| `emotion_src` | `manual` · `pseudo` · null | `pseudo` = from 1.4; keep the confidence in `emotion_conf` |
| `split` | `train` · `dev` · `test_heldout` | `test_heldout` exists only in the 0.4 manifest |

Audio is stored as mono 16-bit WAV at the source sample rate (at least 16 kHz). Each model's loader
resamples to that model's rate, so data does not need to be re-exported when 2.1 picks a model.

### 3.2 Components

| Task | Component | Input | Output |
|---|---|---|---|
| 1.1 | SADA filter | SADA + metadata | 20–30 h Najdi manifest. Filters: dialect label, clip length, audio quality, single speaker per clip (thresholds are set and recorded in 1.1). |
| 1.5 | Podcast/STT generation | Najdi podcasts, the STT chosen in 3.2, the TTS chosen in 3.1 | Transcribed podcast clips and TTS-generated clips |
| 1.2 | Synthetic Najdi set | Outputs of 1.5 | Synthetic manifest **matched in hours** to the natural set (needed for RQ2) |
| 1.3 | Manual emotion labels | Selected 1.1 clips | Emotion-labelled clips plus the **emotion reference set** for 2.4 |
| 3.5 | Speech emotion classifier | 1.3 labels | Classifier used for 1.4 labeling and for evaluation |
| 1.4 | Semi-supervised labels | 1.1 clips, 3.5 classifier | `emotion_src=pseudo` labels above a confidence threshold |
| 1.6 | Text normalization | `text` of the 1.1 and 1.5 manifests | `text_norm`. The same normalizer runs at inference time. |
| 0.4 | Held-out test set | Najdi clips (+ emotion labels) | `test_heldout` manifest |

**Test-set isolation.** The 0.4 manifest is fixed before any training starts. Every training manifest
is checked against it in code: no shared clip IDs and no shared speakers. Speaker-disjointness is
proposed; it needs agreement with 0.3. If a test clip is found in training, that training run is
invalid.

## 4. Model selection and baseline (B)

- **3.1** runs every candidate (F5-TTS, XTTS, CosyVoice) **without fine-tuning** on the 0.4 test set,
  using the same metrics as the experiments (section 7).
- **2.1** picks one model from those results. Licensing (0.5), GPU memory and fine-tuning support also
  count.
- **3.3** is the selected model's pretrained score, which is the RQ1 baseline. It comes from the 3.1
  run and needs no extra work.

Every later experiment uses the selected model. A separate adapter (`models/<name>/`) maps the common
manifest format to that model's training and inference format.

## 5. Fine-tuning (C)

| Run | Data | Answers |
|---|---|---|
| 2.2 Training #1 | Natural Najdi (1.1 → 1.6), neutral and unlabelled clips | RQ1 (compared with the 3.3 baseline) |
| 2.3 Training #2 | Synthetic Najdi (1.2), **same hours** as 2.2 | RQ2 (compared with 2.2) |

RQ2 fairness: 2.2 and 2.3 share one config file. Only the training manifest path changes, so the
model, hyperparameters, steps, seed and number of hours are identical. Both runs log their config,
code commit and data manifest hash with the checkpoint.

## 6. Emotion control (D)

Both methods start from the **2.2 checkpoint**, so RQ3 compares only the emotion method.

| Method | How emotion is given | Data |
|---|---|---|
| 2.4 Zero-shot reference prompting | A short reference clip in the target emotion, from the 1.3 reference set. The model's own audio prompt is used and no training happens. | 1.3 reference set |
| 2.5 Trained emotion control | Further fine-tuning on emotion-labelled clips. The conditioning mechanism (emotion token or label embedding, or emotion-matched reference during training) depends on the model chosen in 2.1 (*open*). | 1.3 manual labels + 1.4 pseudo labels |

Inference interface, shared by both methods:
`synthesize(text, emotion, method={"prompt","trained"}) -> wav`.
The interface normalizes the text with the 1.6 normalizer first.

## 7. Evaluation (E)

The same pipeline (3.1) scores every system on the 0.4 test set:

| Metric | Task | Measures |
|---|---|---|
| UTMOS | 3.1 | Naturalness. Secondary only, because the predictor is English-trained. |
| CER / WER | 3.4 | Intelligibility: the 3.2 STT model transcribes the synthesized audio, and the result is compared with `text_norm`. |
| Emotion accuracy | 3.5 | Whether the classifier recognizes the requested emotion |
| Listening test | 3.6 | Native Najdi listeners rate MOS and Najdi-ness and identify the emotion |

Experiment matrix:

| System | RQ1 | RQ2 | RQ3 |
|---|---|---|---|
| 3.3 Pretrained baseline | ✓ | | |
| 2.2 Natural fine-tune | ✓ | ✓ | |
| 2.3 Synthetic fine-tune | | ✓ | |
| 2.4 Reference prompting (on 2.2) | | | ✓ |
| 2.5 Trained emotion (on 2.2) | | | ✓ |

**Classifier bias risk:** the 3.5 classifier produces the 1.4 training labels for 2.5 and also scores
2.5's output. That can inflate 2.5's emotion accuracy compared with 2.4. Mitigations:

- Report classifier accuracy on manually labelled 0.4 clips only.
- Treat the 3.6 listening-test emotion identification as the primary RQ3 measure.

Results go to one table per RQ (3.7). Those results feed improvements (2.6), the demo (4.1) and the
paper (4.3).

## 8. Open decisions

| # | Decision | Decided in | Notes |
|---|---|---|---|
| 1 | Base model: F5-TTS, XTTS or CosyVoice | 2.1 | Inputs: 3.1 scores, 0.5 license, GPU budget |
| 2 | Conditioning mechanism for 2.5 | 2.5, after 2.1 | Depends on what the chosen model supports |
| 3 | Speaker-disjoint test set | 0.3 / 0.4 | Proposed here, to prevent speaker leakage |
| 4 | Synthetic data recipe (which TTS, which text, how many speakers) | 1.2 / 1.5 | Must reach the same hours as 2.2 |
| 5 | Normalization rules (diacritics, numbers, English words) | 1.6 | Diacritization is not a research contribution (out of scope) |
| 6 | Storage location for audio and checkpoints | PM | Hugging Face Hub (private) or shared drive. Links go in worklogs. |

## 9. Proposed repository layout

```
data/            # manifest builders per source (1.1, 1.2, 1.5) and checks; no audio
  manifests/     # small JSONL manifests (or links if large)
text/            # Najdi normalizer (1.6), shared by training and inference
labels/          # emotion labeling (1.3 tools, 1.4 semi-supervised)
models/<name>/   # adapter per candidate model: manifest → model format, train, infer
train/           # configs for 2.2, 2.3, 2.5 (one shared base config)
emotion/         # 2.4 prompting and 2.5 trained control behind synthesize()
eval/            # 3.1 pipeline, 3.4 CER/WER, 3.5 classifier, 3.6 listening test kit
docs/            # this file, worklogs, results tables
```
