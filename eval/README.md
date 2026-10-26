# STT evaluation (task 3.2)

`stt.py` compares Arabic speech recognition models on a manually transcribed podcast sample. It
reports aggregate word error rate (WER), character error rate (CER), and inference time, saves every
clip's hypothesis, and ranks candidates by CER (or WER when requested). The selected model is written
to `results.json`; review the per-clip predictions before using it for task 1.5 transcripts.

## Prepare a labeled sample

Create a UTF-8 JSONL manifest with one row per clip. Keep audio outside Git and store relative paths
against `--audio-root` or against the manifest directory.

```json
{"id":"podcast_001","audio_path":"episode_01/clip_001.wav","reference_text":"هذي جملة من التسجيل"}
```

Reference transcripts should be manually checked by a Najdi speaker. Include varied speakers,
recording conditions, and topics from the podcasts intended for task 1.5. Keep the selection sample
separate from the held-out 0.4 test set. Use the same manifest and normalization for all candidate
models.

## Run candidates

Install only the backend used by each candidate in the active Python environment:

```bash
pip install faster-whisper
pip install qwen-asr
```

Then compare candidates on the same manifest (model weights download on first use):

```bash
python eval/stt.py \
  --manifest path/to/podcast_sample.jsonl \
  --audio-root path/to/audio \
  --candidate faster-whisper:large-v3 \
  --candidate qwen-asr:Qwen/Qwen3-ASR-0.6B \
  --device cuda:0 \
  --compute-type float16 \
  --output-dir outputs/stt_eval
```

For CPU use, set `--device cpu --compute-type int8` for faster-whisper. Qwen ASR supports float32,
float16, and bfloat16; use `--compute-type float32` for CPU if needed. Model backend runtime and
hardware must be recorded when comparing inference time across machines.

## Scoring and interpretation

Scoring removes Arabic diacritics and tatweel, unifies alef variants and alif maqṣūra, removes
punctuation, and collapses whitespace. It preserves hamza forms and dialect words. WER uses whitespace
tokens; CER uses characters after whitespace removal. Aggregate rates are total edit errors divided
by total reference words or characters, not an average of clip-level rates. The default selection
criterion is CER; `--selection-criterion wer` selects by WER instead. Inference time breaks ties only.

Outputs under `outputs/` are git-ignored. The manifest, audio, and model weights should remain in the
approved private dataset storage; link the data location in `docs/worklog/3.2.md` after the team
chooses it.
