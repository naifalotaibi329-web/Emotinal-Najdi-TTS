# eval/: TTS evaluation pipeline (task 3.1)

Scores every TTS system on the same test set with the same metrics and the same fixed voice prompt
per item (docs/architecture.md, sections 4 and 7). Used to compare the pretrained candidates for 2.1
(F5-TTS, XTTS, CosyVoice), the 3.3 baseline, and later the 2.2 / 2.3 / 2.4 / 2.5 systems.

## Setup

```bash
# scoring environment (UTMOS, Whisper, WavLM)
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
```

Results: `outputs/eval/<config name>/results.md` and `summary.json` (git-ignored; copy the table
into the worklog). A system whose venv does not exist is skipped with a message.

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
| CER / WER | STT transcript vs target text, after a light Arabic normalizer (diacritics, alef/ya/ta-marbuta forms, punctuation) | Whisper is a placeholder until 3.2 selects the STT model; corpus-level |
| CER/item ≤1 | mean per-item CER, each item capped at 1 | an STT hallucination loop can push one item far above 1 |
| Speaker sim | cosine of ECAPA-TDNN embeddings (SpeechBrain, VoxCeleb), output vs reference clip | measures voice timbre, not language; `eval/calibrate_speaker_sim.py` checks a backend separates voices (ECAPA: AUC 0.988, EER 4.8%) |
| RTF | synthesis seconds / audio seconds, model loading excluded | for the 2.1 GPU budget |
| P(dialect) | SADA-trained dialect-vs-MSA classifier (`najdi-classifier/`) on each output | proposal, pending 0.3; does **not** separate Najdi from Hijazi/Khaliji (that needs the marker test set or the 3.6 listening test); needs `outputs/najdi-classifier/model.joblib` |
| Emotion accuracy | not yet | needs the 3.5 classifier |

The `groundtruth` system scores the real test recordings: its CER/WER is the STT error floor, and
its UTMOS is the upper reference.

## Adding a model

Create `models/<name>/infer.py` with `load(device, **options)` and `synthesize(model, job) -> (waveform, sr)`,
and call `runner.main(load, synthesize)`. See `models/runner.py` for the job format.
