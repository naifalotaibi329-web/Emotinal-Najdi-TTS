# podcast_stt/: Thmanyah podcasts → Arabic STT model comparison (task 3.2)

Downloads videos from the Thmanyah YouTube channel, cuts them into ≤28 s chunks at silences, transcribes
the same chunks with the top Arabic STT models, and compares the transcripts.

Models: the top of Elm's [Open Universal Arabic ASR Leaderboard](https://huggingface.co/spaces/elmresearchcenter/open_universal_arabic_asr_leaderboard)
(average WER over six test sets, incl. SADA; read 2026-12-12).

| Key | Model | Rank | Avg WER / SADA WER | venv | License |
|---|---|---|---|---|---|
| `sirocco` | `AI71ai/Sirocco-ASR-v1` | 1 | 19.34 / 26.26 | `sirocco` | CC BY-NC 4.0 |
| `cohere_2` | `CohereLabs/cohere-transcribe-2.0` | 2 | 19.96 / 26.89 | `cohere` | Apache-2.0 |
| `cohere_2_nano` | `CohereLabs/cohere-transcribe-2.0-nano` | 3 | 22.29 / 30.61 | `cohere` | Apache-2.0 |
| `jais` | `IFM/Jais-ASR` | 4 | 22.82 / 30.52 | `jais` | Apache-2.0 |
| `sygma` | `abedbanna/Sygma-ASR-Arabic` (decoding on cohere-arabic-07) | 5 | 23.01 / 33.63 | `sygma` | Apache-2.0 |
| `audar_turbo` | `audarai/Audar-ASR-V1-Turbo` | 6 | 23.17 / 28.92 | `audar` | AudarAI Community License |
| `cohere_arabic` | `CohereLabs/cohere-transcribe-arabic-07-2026` (gated) | 7 | 24.19 / 36.83 | `cohere` | Apache-2.0 |

`cohere_arabic` is the STT the 3.1 evaluation pipeline uses for CER/WER, kept as the link to the paper's numbers.

## Setup

Needs `yt-dlp` (`uv tool install yt-dlp`) and `ffmpeg`. One venv per model group, because the model
cards pin conflicting `transformers` versions:

```bash
for e in cohere sirocco jais audar sygma; do
  uv venv podcast_stt/.venv-$e --python 3.11
  uv pip install --python podcast_stt/.venv-$e/bin/python -r podcast_stt/requirements-$e.txt
done
git clone --depth 1 https://github.com/abedbanna/Sygma-ASR-Arabic podcast_stt/.vendor/Sygma-ASR-Arabic
hf auth login   # cohere_arabic and sygma use the gated cohere-transcribe-arabic-07-2026: accept its terms first
```

Sirocco and Jais load model code from their Hugging Face repos (`trust_remote_code=True`).

## Run

```bash
python3 podcast_stt/thmanyah.py list                                   # 409 videos, 66.6 h (2026-12-12)
python3 podcast_stt/thmanyah.py download --min-duration 120            # all videos ≥ 2 min; --limit N to cap
python3 podcast_stt/thmanyah.py segment  --min-duration 120            # same selection flags as download
for m in cohere_2 cohere_2_nano cohere_arabic; do podcast_stt/.venv-cohere/bin/python podcast_stt/transcribe.py --model $m; done
podcast_stt/.venv-sirocco/bin/python podcast_stt/transcribe.py --model sirocco
podcast_stt/.venv-jais/bin/python    podcast_stt/transcribe.py --model jais
podcast_stt/.venv-audar/bin/python   podcast_stt/transcribe.py --model audar_turbo
podcast_stt/.venv-sygma/bin/python   podcast_stt/transcribe.py --model sygma
python3 podcast_stt/thmanyah.py report                                 # report.md, report.json, side_by_side.tsv
```

Everything resumes: downloaded files, chunks and transcribed chunks are skipped on a rerun. Outputs go to
`outputs/thmanyah/` (git-ignored): `videos.jsonl`, `audio/`, `chunks/`, `segments.jsonl`,
`transcripts/<model>.jsonl`, `report.md`, `side_by_side.tsv`.

## Reading the report

The podcasts have no reference transcripts, so the report gives:
- **Mean CER vs others**: how far a model's text is from the other models' text on the same chunks
  (agreement with the consensus, not accuracy).
- **Empty / Loops**: chunks with no text, or one word repeated ≥ 6 times in a row (decoding breakdown).
- **Chars/s** (low = dropped speech) and **RTF** (processing time / audio time).

For real CER, correct a sample of chunks in `side_by_side.tsv` (listen to `audio_path`), save them as
JSONL with `id` and `reference_text`, and run `report --reference that.jsonl`.

## Notes

- Thmanyah's content is copyrighted. Downloaded audio and transcripts are for this research project only,
  stay in `outputs/`, and are never committed or redistributed.
- Thmanyah speakers use several dialects and MSA, not only Najdi.
