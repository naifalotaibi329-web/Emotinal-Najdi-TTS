# Emotional Najdi TTS: proposal goals and plan

Source of truth: the Milestone 1 proposal and the project plan (Book1.xlsx). If either changes,
update this file in the same PR.

## Project idea
Fine-tune an open-source pretrained TTS model on Saudi speech so it speaks natural Najdi dialect,
then add emotion control so the same sentence can be spoken as neutral, happy, sad, or angry.

## Objectives
1. Fine-tune a pretrained neural TTS model to generate natural Najdi-dialect speech from Arabic text.
2. Add emotion control: same sentence as happy, sad, angry, or neutral.
3. Deliver working code, audio samples, and a final paper documenting the results.

## Research questions
- **RQ1**: Can fine-tuning a pretrained TTS model on Najdi speech produce natural Najdi-dialect speech?
- **RQ2**: Which training data gives better results: natural Najdi speech or synthetic speech?
- **RQ3**: Can reference-audio emotion prompting reliably control the expressed emotion (happy, sad, angry)?

## Scope
In scope: Najdi only, from Arabic text · four styles (neutral, happy, sad, angry) · fine-tuning
F5-TTS / XTTS / CosyVoice (no training from scratch) · data from SADA, synthetic Najdi speech,
STT-transcribed podcasts, and a small emotion reference set · automatic metrics + listening test.

Out of scope: other dialects or MSA as output · emotions beyond happy/sad/angry, intensity control ·
speech-to-speech, voice conversion, real-time / on-device · diacritization as its own research
contribution · a production product.

## Experiment fairness rules
- Every experiment is scored on the same held-out Najdi test set (task 0.4); never train on it.
- RQ1 needs the baseline: the pretrained model before fine-tuning (3.3), same test set.
- RQ2: Training #1 (2.2) and #2 (2.3) use the same model, same hours, same settings; only data type changes.
- RQ3: compare reference-audio prompting (2.4) with trained emotion control (2.5).
- Metrics: UTMOS (secondary, English-trained), CER/WER via STT (3.4), emotion classifier (3.5),
  listening test with native Najdi speakers: MOS, Najdi-ness, emotion identification (3.6).

## Task list (ID · task · proposed owner · depends on)

**0 Design and Preparation (Phase 2)**
- 0.1 Review relevant work · All
- 0.2 Design system architecture · Mohammed Aldekhiyl · 0.1
- 0.3 Write evaluation plan · Mohammed Alasiri · 0.1
- 0.4 Build held-out Najdi test set · Mohammed Alasiri · 0.3
- 0.5 Check dataset licensing · Mohammed Aldekhiyl

**1 Dataset**
- 1.1 Filter 20–30 h clean single-speaker Najdi from SADA · Naif Alotaibi · 0.5
- 1.2 Synthetic dataset (same hours as 1.1) · Naif Alotaibi · 1.1
- 1.3 Label SADA clips with emotion, 20–30 per emotion, 2 annotators · Waleed Almutairi · 1.1
- 1.4 Semi-supervised emotional labeling · Waleed Almutairi · 1.3, 3.5
- 1.5 Podcast dataset via selected STT · Meshal Almutairi · 3.1, 3.2
- 1.6 Text normalization (undiacritized Najdi spelling) · Naif Alotaibi · 1.1, 1.5

**2 Training**
- 2.1 Select TTS model from 3.1 benchmark · Mohammed Alasiri · 3.1
- 2.2 Training #1: natural data (RQ1) · All · 2.1, 1.6
- 2.3 Training #2: synthetic data (RQ2) · All · 2.1, 1.2
- 2.4 Zero-shot emotion prompting (RQ3) · Waleed Almutairi · 2.2, 1.3
- 2.5 Trained emotion control, 3 categories · Waleed Almutairi · 2.2, 1.4
- 2.6 Improve based on results · All · 3.7

**3 Evaluation**
- 3.1 TTS evaluation pipeline (automatic metrics) · Mohammed Alasiri · 0.4
- 3.2 STT evaluation on podcasts, select model · Meshal Almutairi
- 3.3 Baseline before fine-tuning (RQ1) · Mohammed Alasiri · 2.1
- 3.4 Intelligibility CER/WER · Meshal Almutairi · 3.2
- 3.5 Speech emotion classifier · Waleed Almutairi · 1.3
- 3.6 Listening test, native Najdi speakers · All · 2.2, 2.3, 2.4
- 3.7 Results analysis per RQ · Mohammed Aldekhiyl · 3.3–3.6

**4 Final Submission and Presentation (Phase 4)**
- 4.1 Demo · Mohammed Alasiri · 2.6
- 4.2 Code and system documentation · Naif Alotaibi · 2.6
- 4.3 Final paper · All · 3.7
- 4.4 Presentation · All · 4.1, 4.3

Use task ID `0.0` only for repo housekeeping that belongs to no task (CI, .gitignore, this skill).
