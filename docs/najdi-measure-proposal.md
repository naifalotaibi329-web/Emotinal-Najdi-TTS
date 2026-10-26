# Proposal: an automatic Najdi-ness measure

From task 3.1 (Naif Alotaibi). For decision in **0.3 evaluation plan** (Waleed Almutairi) and
**0.4 held-out test set** (Mohammed Alasiri). Status: **proposal, not agreed**.

## Problem

On the 3.1 smoke set, pretrained XTTS reached CER 4.2% (real recordings: 1.4%), but a native listener
heard **MSA, not Najdi**. UTMOS, CER/WER and speaker similarity all miss the dialect, so RQ1
("natural Najdi-dialect speech") would rest only on the 3.6 listening test. That test comes late,
is small, and cannot be rerun for every checkpoint or for the 2.1 model choice.

## Proposal: two automatic measures, validated against the listening test

### A. Najdi dialect classifier (overall score)
- A speech classifier trained on **SADA's dialect labels**: Najdi against Hijazi, Khaleeji, MSA and
  the other dialects. 1.1 should confirm the labels and speaker IDs are usable.
- Features from a pretrained multilingual speech encoder (e.g. MMS / XLS-R) with a small classifier
  on top. Split by speaker so it learns dialect, not voices.
- Metric: mean **P(Najdi)** over a system's outputs on the test set.
- Sanity anchors: real Najdi clips (high), MSA clips (low), pretrained XTTS (expected low).
- Off-the-shelf Arabic dialect-ID models are a fallback, but they work at country level ("Saudi"
  mixes Najdi and Hijazi), so a SADA-trained model fits our question better.
- **Update (2026-10-24, built in `najdi-classifier/`):** the 5-class version does not generalize to
  unseen TV shows (Najdi-vs-rest AUC ≈ 0.63; a text classifier on SADA's transcripts is no better, so
  the short segments rarely carry a usable dialect cue). **Dialect vs MSA** does generalize (test AUC
  ≈ 0.93), so A is now **P(dialect)**: it measures "sounds like dialect, not MSA", the failure heard in
  pretrained XTTS. Najdi vs Hijazi/Khaliji then rests on B and the 3.6 listening test. For 0.3 to agree.

### B. Najdi marker test set (explains the score)
- 100–200 sentences, each with tagged positions where Najdi and MSA pronunciation differ, for example:

  | Feature | Example | Najdi | MSA |
  |---|---|---|---|
  | ق → g | قال | gāl | qāl |
  | ك → ts (2nd person feminine) | عليك | ʕalēts | ʕalayki |
  | interdentals kept | ثلاثة | θalāθa | θalāθa (control: Hijazi has t) |
  | syllable pattern ("gahawa") | قهوة | gahwa / ghawa | qahwa |
  | Najdi lexicon | وش، أبي، الحين | — | ماذا، أريد، الآن |

- A phoneme recognizer transcribes each generated clip; we score the share of markers realised the
  Najdi way, per feature (e.g. "ق→g: 12% pretrained, 85% fine-tuned").
- **Text only.** The TTS systems generate the audio, so no new recordings are needed; a few native
  clips calibrate the recognizer.
- Head start: the 1.2 Dr. Mohammed script already has 911 sentences with phoneme transcriptions; 93%
  of its ق words are written as /g/, and 20 sentences contain /ts/. They need a native check and
  must not be reused as test text if a model was trained on them (2.3).
- **Update (2026-10-26, built in 3.1):** `eval/markers/build_markers.py` (80 sentences, 295 slots;
  ق, ك, diphthongs, gahawa + θ/ð/dʒ controls) and `eval/markers.py`. The recognizer scores each slot as a
  forced choice (Najdi vs MSA pronunciation) instead of free decoding. Pretrained XTTS: ق→g in 9% of
  slots, ك→ts 0%, diphthongs 71%, controls 88–94%. Needs a native text check and native recordings
  (`eval/calibrate_markers.py kit`) before 0.4 adds it as a text-only split.
- **Update (2026-10-26, native checks by Naif):** all 80 sentences judged natural Najdi. Native
  calibration (20 sentences read in Najdi and in MSA): the recognizer separates **ق→g perfectly** (Najdi
  readings 0.94, MSA 0.00, AUC 1.00) but not ك→ts (never heard, AUC 0.74), diphthongs (1.00 vs 0.88,
  AUC 0.66) or gahawa (6 slots, AUC 0.56). B's reported score is therefore **ق→g only**; the others need
  a better recognizer or the listening test. Listening check of A: P(dialect) vs Naif's labels AUC 0.85
  (groundtruth all dialect, XTTS all MSA, F5-TTS all unclear).

### Validation (what makes it citable)
- Correlate A and B with the 3.6 listening-test Najdi-ness ratings per system (and per clip if
  possible). Report the correlation in the paper; if it is weak, the automatic scores stay secondary.

## What each task would do

| Task | Work |
|---|---|
| 0.3 (Waleed) | Decide whether A and/or B enter the evaluation plan, and their weight relative to 3.6 |
| 0.4 (Mohammed Alasiri) | Add the marker sentences to the test set as a separate text-only split |
| 1.1 (Naif) | Confirm SADA dialect labels and speaker IDs; keep dialect classifier training data out of 0.4 |
| 3.1 (Naif) | Implement A and B as metrics in `eval/metrics.py`; anchors and validation script |

Scope: the proposal adds automatic metrics for the existing Najdi-only goal, so it stays inside
"automatic metrics + listening test". It does not add dialects as output.
