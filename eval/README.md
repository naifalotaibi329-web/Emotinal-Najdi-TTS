# eval/: TTS evaluation pipeline (task 3.1)

Scores every TTS system on the same test set with the same metrics and the same fixed voice prompt
per item (docs/architecture.md, sections 4 and 7). Used to compare the pretrained candidates for 2.1
(F5-TTS, XTTS, CosyVoice), the 3.3 baseline, and later the 2.2 / 2.3 / 2.4 / 2.5 systems.

## Setup

```bash
# scoring environment (UTMOS, Cohere Transcribe Arabic, ECAPA)
uv venv eval/.venv --python 3.11
uv pip install --python eval/.venv/bin/python -r eval/requirements.txt

# one environment per model; setup notes are at the top of each models/<name>/infer.py
uv venv models/f5tts/.venv --python 3.11
uv pip install --python models/f5tts/.venv/bin/python -r models/f5tts/requirements.txt
```

## Run

```bash
python eval/make_smoke_set.py                                         # 20-item smoke set (pipeline check only)
eval/.venv/bin/python eval/run.py --config eval/configs/smoke.json    # synth + score + report
eval/.venv/bin/python eval/run.py --config eval/configs/smoke.json --stage synth --systems f5tts
eval/.venv/bin/python eval/calibrate_speaker_sim.py --config eval/configs/smoke.json --systems f5tts,xtts
eval/.venv/bin/python eval/run.py --config eval/configs/smoke.json --stage score --only dialect   # add one metric
eval/.venv/bin/python eval/listen_check.py make  --config eval/configs/smoke.json    # blind listening page
python3 eval/markers/build_markers.py                                                   # Najdi marker set
COQUI_TOS_AGREED=1 eval/.venv/bin/python eval/run.py --config eval/configs/markers.json  # synth + score + report
eval/.venv/bin/python eval/calibrate_markers.py                                         # scorer check on 1.2 audio
eval/.venv/bin/python eval/calibrate_markers.py kit                                     # native recording sheet
eval/.venv/bin/python eval/calibrate_markers.py native --dir outputs/eval/markers/native
python3 eval/review_app/server.py      # native check app: review sentences, record the kit, label clips
eval/.venv/bin/python eval/listen_check.py score --config eval/configs/smoke.json --labels ~/Downloads/labels.csv
eval/.venv/bin/python eval/najdi_vote.py make  --config eval/configs/heldout.json --items 20  # "is it Najdi?" page
eval/.venv/bin/python eval/najdi_vote.py score --config eval/configs/heldout.json --labels ~/Downloads/najdi_vote_*.csv
```

Results: `outputs/eval/<config name>/results.md` and `summary.json` (git-ignored; copy the table
into the worklog). Every metric has a 95% bootstrap CI over test items (2,000 resamples), and the
report adds paired differences for every pair of systems (same resampled items for both; `*` = CI
excludes 0). Claim "A beats B" only where the paired CI excludes 0. The CIs cover test-item sampling,
not training seeds or listeners.

`listen_check.py` checks P(dialect) against a native listener: it copies every scored clip under a blind
shuffled name, makes a local page to label each clip D (dialect) / M (MSA) / U (unclear), and reports the
AUC of P(dialect) against those labels. A small early check, not the 3.6 listening test. A system whose venv does not exist is skipped with a message.

`najdi_vote.py` lets native listeners decide "Najdi or not" for the systems compared in the paper (real
recordings, XTTS before/after fine-tuning, Habibi SAU, NAMAA, Fasee7, OmniVoice, Magpie; `--systems` to change).
It picks `--items` held-out sentences, loudness-matches each system's clip for them, and makes a page that
shows one sentence at a time with its clips in random order; each clip gets Najdi / Other dialect / MSA /
Can't tell. Each listener downloads `najdi_vote_<name>.csv`. `score` merges any number of these files
and reports per system the share heard as Najdi, with a 95% bootstrap CI over sentences, next to mean P(dialect)
on the same clips. It also reports paired differences against `--ours` (default `xtts_2_3`), the AUC of
P(dialect) against the majority vote, and listener agreement. Unlike P(dialect), it separates Najdi from other
dialects. To send the test, zip `outputs/eval/heldout/najdi_vote/`. The key stays outside it, in `najdi_vote_key.jsonl`.
`--named` makes a second, non-blind page (`najdi_vote_named/`) with each model's name on its clip, for
exploring the models side by side. Only the blind page's votes go in the paper.
To collect votes online, `najdi_vote.py site` builds `najdi_vote_site/` from the blind test: the page
`eval/najdi_vote_site.html`, `tests.json` and the clips as MP3, with no key. It is published as a private
claude.ai page with a database that holds one record per listener, `votes/<id>` = {who, votes}. Only the owner can
read all records. Peers need edit (Contributor) access to save. Export the records as JSON lines,
then run `najdi_vote.py from-db --db votes.jsonl` to get `najdi_vote_db_votes.csv` for `score`.
`site --named` lists the clips in paper order with each model's name in place of A, B, C ... (same clip ids,
so the blind key still scores them). Those votes are not blind: say so wherever they are reported.

## Config (`eval/configs/*.json`)

| Key | Meaning |
|---|---|
| `name` | run folder under `outputs/eval/` |
| `reportable` | `true` only for the 0.4 held-out set; then every row must have `split=test_heldout` |
| `test_manifest` | JSONL in the common manifest format; `text_norm` is used as the target if present, else `text` |
| `references` | JSONL `{id, ref_id, ref_audio, ref_text, ref_extra}`: the fixed reference clip for each test item; `ref_extra` (optional) lists more clips of the voice, used only by systems with `extra_refs` |
| `audio_root` / `ref_audio_root` | folders that `audio_path` / `ref_audio` are relative to |
| `systems` | name → `{adapter, python, options}`; `adapter` is a folder in `models/` or `groundtruth` |
| `metrics` | `utmos`, `asr` (STT model for CER/WER), `speaker_sim`, `emotion`; `null` turns one off |

To score a fine-tuned checkpoint, add a system with the same adapter and `ckpt_file` (F5-TTS) or
`model_path` / `config_path` (XTTS) in `options`.

## Metrics

| Metric | How | Notes |
|---|---|---|
| UTMOS | UTMOS22 strong (SpeechMOS) | English-trained: secondary only |
| CER / WER | STT transcript vs target text, after a light Arabic normalizer (diacritics, alef/ya/ta-marbuta forms, punctuation) | STT: **Cohere Transcribe Arabic** (`CohereLabs/cohere-transcribe-arabic-07-2026`, gated: accept its terms on Hugging Face), chosen by Naif for the project; corpus-level. It sometimes writes dialect in MSA spelling and digits for number words |
| CER/item ≤1 | mean per-item CER, each item capped at 1 | an STT hallucination loop can push one item far above 1 |
| Speaker sim | cosine of ECAPA-TDNN embeddings (SpeechBrain, VoxCeleb), output vs reference clip | measures voice timbre, not language; `eval/calibrate_speaker_sim.py` checks a backend separates voices (ECAPA: AUC 0.988, EER 4.8%) |
| RTF | synthesis seconds / audio seconds, model loading excluded | for the 2.1 GPU budget |
| P(dialect) | SADA-trained dialect-vs-MSA classifier (`najdi-classifier/`) on each output | proposal, pending 0.3; does **not** separate Najdi from Hijazi/Khaliji (that needs the marker test set or the 3.6 listening test), and unintelligible speech also scores as dialect, so read it with CER; needs `outputs/najdi-classifier/model.joblib` |
| Najdi markers | share of tagged ق slots where a phoneme recognizer (wav2vec2 XLSR-53 espeak) prefers Najdi /g/ over MSA /q/, as a forced choice per slot (`eval/markers.py`); per-feature table adds ك, diphthongs, gahawa (diagnostics) and θ/ð/dʒ controls | text-only marker set (`eval/markers/build_markers.py`, 80 sentences, natively checked); clips with CER/item > 0.3 left out; native calibration: ق AUC 1.00, other features not separated (`eval/calibrate_markers.py native`) |
| Emotion accuracy | not yet | needs the 3.5 classifier |

The `groundtruth` system scores the real test recordings: its CER/WER is the STT error floor, and
its UTMOS is the upper reference.

## Adding a model

Create `models/<name>/infer.py` with `load(device, **options)` and `synthesize(model, job) -> (waveform, sr)`,
and call `runner.main(load, synthesize)`. See `models/runner.py` for the job format.
