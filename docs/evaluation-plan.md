# Evaluation plan

Task 0.3 · Owner: Waleed Almutairi · Reviewer: Meshal Almutairi · Depends on: 0.1

## Purpose

This plan defines how we will evaluate Najdi speech generation for the three research questions. Every system will be evaluated with the same text items from the held-out Najdi test set (task 0.4). The set must be fixed before training, excluded from all training and tuning, and protected against speaker leakage. No test-set results are available yet; the exact item and listener counts depend on the completed 0.4 set and the listening-test recruitment.

## Research questions and comparisons

| Question | Comparison | Interpretation |
|---|---|---|
| RQ1: Does fine-tuning improve Najdi speech? | Pretrained baseline (3.3) vs natural-data fine-tune (2.2) | Change in naturalness, intelligibility, Najdi-ness, and perceived quality after fine-tuning. |
| RQ2: How does synthetic training data compare with natural Najdi data? | Natural-data fine-tune (2.2) vs synthetic-data fine-tune (2.3) | Difference attributable to data type only if model, training settings, and hours match. The speaker-count mismatch in the current data is a confound and must be resolved or explicitly reported before interpreting this comparison. |
| RQ3: Can emotion be controlled? | Reference-audio prompting (2.4) vs trained emotion control (2.5), both based on the 2.2 checkpoint | Whether the requested emotion is recognized, while monitoring intelligibility, voice consistency, naturalness, and Najdi-ness. |

For RQ3, neutral is included as a control condition where the system supports it. The project’s four output styles are neutral, happy, sad, and angry; the 2.5 task currently names the three non-neutral categories. The final set of generated conditions must be recorded with the experiment before scoring.

## Test material and controls

- Use only the frozen `test_heldout` items from task 0.4 for final comparisons. Record the test-manifest version or hash with each evaluation run.
- Do not train, fine-tune, select checkpoints, tune prompts, or set thresholds using held-out test audio or labels. Development decisions must use separate training/development data.
- Use the same normalized Arabic text for each compared system. Apply the task 1.6 normalizer consistently and retain the original text for traceability.
- Use the same text items, decoding settings where applicable, and fixed voice-reference protocol across systems. For 2.4, change the reference only to supply the target emotion; use same-speaker references when the task 1.3 reference set permits it.
- Task 0.4 and task 1.1 should prevent speaker overlap between the held-out set and training material. Prefer speaker-disjoint splits when reliable speaker IDs are available. If they are unavailable, document the agreed show/episode split and its limitations. Verify clip and speaker overlap before accepting a training run.
- For RQ2, use the same selected model, training code/configuration, seed, step budget, and matched audio hours for 2.2 and 2.3. Record data-manifest hashes and the speaker-count confound decision. If the confound cannot be controlled, present it as a limitation and do not attribute all differences to naturalness versus synthetic origin.
- Generate and retain system labels separately from the audio presented to listeners. Randomize presentation order and hide system identity in the listening test.

## Measures

| Measure | Method and use | Limitation / reporting |
|---|---|---|
| UTMOS | Score generated audio for predicted naturalness; report for each system and paired differences. | Secondary evidence only because the predictor is English-trained; do not use it alone to claim Najdi quality. |
| CER and WER | Transcribe each generated clip with the task 3.2 STT system and compare the transcript with normalized target text. | Report the STT model/version and normalization. Also score the real recordings from the same held-out set with the same STT system as an error-floor reference. |
| Emotion recognition | Score requested emotion with a classifier that did not generate task 1.4 pseudo-labels. Report per-class results and confusion matrix for happy, sad, angry, and neutral when available. | Report the classifier’s performance on manually labeled held-out recordings. Do not rely on the 3.5 classifier for 2.5 if it trained on 2.5’s pseudo-labels. |
| MOS | Native Najdi listeners rate perceived speech quality/naturalness on a consistent five-point scale. | Report number of listeners and rated clips, scale anchors, aggregation method, and uncertainty. |
| Najdi-ness | Native Najdi listeners rate how naturally the speech sounds Najdi on a consistent five-point scale. | Keep separate from MOS; do not infer dialect quality from UTMOS. |
| Emotion identification | Listeners select the emotion they hear from neutral, happy, sad, angry, or “unclear.” | Use as the primary RQ3 outcome because classifier scores can be biased. Report accuracy and per-class confusion. |
| Speaker similarity (RQ3 diagnostic) | Where the reference set permits, listeners or a validated measure assess whether emotion prompting changes perceived speaker identity. | Report as a diagnostic alongside emotion, not as a substitute for emotion success. State the method used. |

## Listening-test procedure

Recruit listeners who self-report fluency in Najdi Arabic. Present clips in randomized order with system identity hidden; avoid showing the requested emotion before the listener identifies it. Collect MOS, Najdi-ness, and emotion identification for each assigned clip. Use the same target texts across systems and keep listener workload practical by using a balanced assignment if the complete set is too large. Record recruitment criteria, exclusions, scale wording, assignment method, and the number of ratings per clip before collecting responses. Do not set a sample size or claim statistical power until the size of the test set and available listener pool are known.

## Analysis and reporting

- Report results by research question and system, with per-class breakdowns for emotion measures. Include the number of clips, speakers, listeners, and ratings behind each result.
- Compare systems on matched test items. Report paired differences and uncertainty intervals; use a bootstrap over test items for automatic measures and account for repeated ratings by listener and item for listening-test measures when the final sample supports it.
- Show raw distributions or confusion matrices where averages hide failures, especially for emotion classes and CER/WER.
- Keep automatic metrics and listener judgments distinct. Discuss UTMOS’s English-training limitation, STT error floor, classifier-label leakage risk, and any unresolved RQ2 speaker confound alongside the results.
- Store evaluation configuration, model/checkpoint identifier, code revision, test-manifest hash, prompt/reference identifiers, and metric/model versions with outputs so runs can be reproduced. Audio and checkpoints remain outside Git; link their storage locations from the relevant worklog.

## Dependencies and open decisions

- Task 0.1 related-work review is the formal dependency for this plan; update the protocol if that review changes metric choices or evaluation practice.
- Task 0.4 must establish the held-out items, labels, speaker or episode separation, and final test-set size before final runs.
- Task 3.1 owns the automated TTS evaluation pipeline and should implement the shared test inputs, UTMOS, and emotion scoring configuration described here.
- Task 3.2 selects the STT model; task 3.4 applies it consistently to synthesized speech and the real-recording error-floor reference.
- Task 3.5 supplies the emotion classifier, with an independent evaluation path required for 2.5.
- Task 3.6 implements listener recruitment and the blinded listening protocol. Confirm final scale anchors and listener assignment details with the reviewer before data collection.
- Resolve the RQ2 speaker-count confound before training tasks 2.2 and 2.3, and verify the test-set separation rule with tasks 0.4 and 1.1.

## Current status

This is the evaluation protocol, not a results report. Final sample counts, chosen model versions, metric versions, listener recruitment details, and scores remain pending their owning tasks.
