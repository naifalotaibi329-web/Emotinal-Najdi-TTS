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

## Task list (from Book1.xlsx and Appendix A of the proposal)

| ID | Task | Assignee | Reviewer | Depends on | Phase |
|---|---|---|---|---|---|
| 0.1 | Review relevant work | All | All | - | Phase 2 |
| 0.2 | Design system architecture | Mohammed Aldekhiyl, Naif Alotaibi | Mohammed Alasiri | 0.1 | Phase 2 |
| 0.3 | Write evaluation plan | Mohammed Alasiri | Meshal Almutairi | 0.1 | Phase 2 |
| 0.4 | Build held-out Najdi test set | Mohammed Alasiri | Meshal Almutairi | 0.3 | Phase 2 |
| 0.5 | Check dataset licensing | Mohammed Aldekhiyl | - | - | Phase 2 |
| 1.1 | Filter 20–30 hours from the SADA dataset | Naif Alotaibi | Mohammed Alasiri | 0.5 | Phase 2 |
| 1.2 | Synthetically generated dataset | Naif Alotaibi | Mohammed Alasiri | 1.1 | Phase 2 |
| 1.3 | Label selected SADA clips with emotion (happy, sad, anger) | Waleed Almutairi, Mohammed Aldekhiyl | Meshal Almutairi | 1.1 | Phase 2 |
| 1.4 | Semi-supervised SADA emotional labeling | Waleed Almutairi, Mohammed Aldekhiyl | Meshal Almutairi | 1.3, 3.5 | Phase 3 |
| 1.5 | Generate dataset using the TTS and STT selected in 3.1 & 3.2 | Meshal Almutairi | Naif Alotaibi | 3.1, 3.2 | Phase 2 |
| 1.6 | Text normalization | Naif Alotaibi | Mohammed Alasiri | 1.1, 1.5 | Phase 2 |
| 2.1 | Select TTS from the output of the evaluation pipeline in 3.1 | Mohammed Alasiri | Meshal Almutairi | 3.1 | Phase 2 |
| 2.2 | TTS Training #1: natural Najdi data (RQ1) | All | All | 2.1, 1.6 | Phase 3 |
| 2.3 | TTS Training #2: synthetic Najdi data (RQ2) | All | All | 2.1, 1.2 | Phase 3 |
| 2.4 | Zero-shot emotion prompting with the emotional reference set (RQ3) | Waleed Almutairi, Mohammed Aldekhiyl | Meshal Almutairi | 2.2, 1.3 | Phase 3 |
| 2.5 | Train emotional system in 3 categories (happy, sad, anger) | Waleed Almutairi, Mohammed Aldekhiyl | Meshal Almutairi | 2.2, 1.4 | Phase 3 |
| 2.6 | Improve based on results | All | All | 3.7 | Phase 3 |
| 3.1 | Build evaluation pipeline with automated metric evaluation for different TTS models | Mohammed Alasiri | Meshal Almutairi | 0.4 | Phase 2 |
| 3.2 | Build evaluation pipeline for STT on podcasts and select the best model | Meshal Almutairi | Naif Alotaibi | - | Phase 2 |
| 3.3 | Baseline: pretrained model before fine-tuning (RQ1) | Mohammed Alasiri | Meshal Almutairi | 2.1 | Phase 3 |
| 3.4 | Intelligibility metric (CER/WER) | Meshal Almutairi | Naif Alotaibi | 3.2 | Phase 3 |
| 3.5 | Speech emotion classifier | Waleed Almutairi | Meshal Almutairi | 1.3 | Phase 3 |
| 3.6 | Listening test with native Najdi speakers | All | All | 2.2, 2.3, 2.4 | Phase 3 |
| 3.7 | Results analysis per research question | Mohammed Aldekhiyl | - | 3.3–3.6 | Phase 3 |
| 4.1 | Demo | Mohammed Alasiri | Meshal Almutairi | 2.6 | Phase 4 |
| 4.2 | Code and system documentation | Naif Alotaibi | Mohammed Alasiri | 2.6 | Phase 4 |
| 4.3 | Final paper | All | All | 3.7 | Phase 4 |
| 4.4 | Presentation | All | All | 4.1, 4.3 | Phase 4 |

## Who works on what

Mohammed Aldekhiyl is the project manager (PM). Use this section when a member gives only their name.

- **Mohammed Aldekhiyl**: owns 0.2, 0.5, 1.3, 1.4, 2.4, 2.5, 3.7 · shared with everyone: 0.1, 2.2, 2.3, 2.6, 3.6, 4.3, 4.4 · reviews -
- **Naif Alotaibi**: owns 0.2, 1.1, 1.2, 1.6, 4.2 · shared with everyone: 0.1, 2.2, 2.3, 2.6, 3.6, 4.3, 4.4 · reviews 1.5, 3.2, 3.4
- **Mohammed Alasiri**: owns 0.3, 0.4, 2.1, 3.1, 3.3, 4.1 · shared with everyone: 0.1, 2.2, 2.3, 2.6, 3.6, 4.3, 4.4 · reviews 0.2, 1.1, 1.2, 1.6, 4.2
- **Meshal Almutairi**: owns 1.5, 3.2, 3.4 · shared with everyone: 0.1, 2.2, 2.3, 2.6, 3.6, 4.3, 4.4 · reviews 0.3, 0.4, 1.3, 1.4, 2.1, 2.4, 2.5, 3.1, 3.3, 3.5, 4.1
- **Waleed Almutairi**: owns 1.3, 1.4, 2.4, 2.5, 3.5 · shared with everyone: 0.1, 2.2, 2.3, 2.6, 3.6, 4.3, 4.4 · reviews -

"All" tasks are shared by the whole team; any other member can approve their PR.
Tasks with reviewer "-" are reviewed by any member the PM picks.
Use task ID `0.0` only for repo housekeeping that belongs to no task (CI, .gitignore, these skills).
