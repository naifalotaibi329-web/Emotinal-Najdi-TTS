# najdi-classifier/: automatic dialect-vs-MSA score (task 3.1)

A speech classifier trained on SADA dialect labels. Its P(dialect), the probability that a clip sounds
like spoken dialect rather than MSA, is the `dialect` metric of the evaluation pipeline (`eval/`).
Proposal and open decisions: `docs/najdi-measure-proposal.md` (pending agreement in 0.3 / 0.4).

A 5-class Najdi / Hijazi / Khaliji / MSA / Other classifier was tried first: on unseen shows it reaches
only macro-F1 ≈ 0.44 and Najdi-vs-rest AUC ≈ 0.63, and a text classifier on SADA's own transcripts does
no better, so SADA's short TV segments do not support a Najdi score. Dialect vs MSA does generalize.
Najdi vs other Saudi dialects needs the marker test set (proposal option B) or the 3.6 listening test.

| File | What |
|---|---|
| `sada_fetch.py` | On the storage server (standard library only): SADA metadata, selection, episode download, segment cutting |
| `najdi_classifier.ipynb` | Features, 5-class negative result, model comparison by show-grouped CV, test on unseen shows, sanity check on TTS outputs, saves the model |
| `extract_features.py` | Whisper-encoder features, cached in `features.npz`; extracts only missing clips (GPU: minutes) |
| `listen.py` | Live check: speak into the microphone (or pass audio files), prints P(dialect); `--once` for one take after a countdown |
| `najdi_score.py` | Whisper-encoder features, the `LayerWeightedMLP` neural head, `DialectScorer`; shared by the notebook and `eval/metrics.py` |

## 1. Data (storage server)

SADA is ~77 GB; only the episodes of the selected segments are downloaded (~16 GB). Kaggle limits each
connection to ~0.5–1 MB/s, so use many workers.

```bash
scp najdi-classifier/sada_fetch.py nsa@192.168.1.134:~/sada/
ssh nsa@192.168.1.134
cd ~/sada
python3 sada_fetch.py meta && python3 sada_fetch.py stats
python3 sada_fetch.py select                      # 5 classes, <= 1500 segments each, show-disjoint splits
nohup python3 sada_fetch.py audio --workers 16 > audio.log 2>&1 &
python3 sada_fetch.py cut                         # clips/<SegmentID>.wav + clips.jsonl
```

More MSA shows (Clean audio has only 19): `extra` adds every usable MSA segment from Music/Noisy audio
plus the same number of dialect segments from the same environments, keeping each show's split:

```bash
python3 sada_fetch.py extra --env Music,Noisy                 # -> selection_extra.jsonl (1,018 segments)
python3 sada_fetch.py audio --selection selection_extra.jsonl --workers 32
python3 sada_fetch.py cut --selection selection_extra.jsonl    # -> clips_extra.jsonl
```

Then copy the clips (~1 GB) to the machine that trains:

```bash
rsync -a nsa@192.168.1.134:sada/clips nsa@192.168.1.134:sada/clips.jsonl nsa@192.168.1.134:sada/clips_extra.jsonl outputs/sada/
```

Source of record: Kaggle `sdaiancai/sada2022` v23, CC BY-NC-SA 4.0 (`docs/worklog/0.5.md`). The data,
features and model stay out of git (`outputs/`).

## 2. Train (notebook)

```bash
uv venv najdi-classifier/.venv --python 3.11
uv pip install --python najdi-classifier/.venv/bin/python -r najdi-classifier/requirements.txt ipykernel
najdi-classifier/.venv/bin/python -m ipykernel install --user --name najdi-classifier --display-name "Python (najdi-classifier)"

najdi-classifier/.venv/bin/jupyter lab najdi-classifier/najdi_classifier.ipynb     # kernel: Python (najdi-classifier)
# or headless (feature extraction takes ~1 h on an M5, then cached; the model comparison ~10 min;
# caffeinate keeps the Mac awake):
caffeinate -i najdi-classifier/.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 najdi-classifier/najdi_classifier.ipynb
```
In VS Code / Cursor: open the notebook → Select Kernel → "Python (najdi-classifier)".

Faster features on a GPU (a vast.ai RTX 4090 extracted 1,018 clips in 95 s): copy `outputs/sada/` and
`outputs/najdi-classifier/features.npz` there, run `python najdi-classifier/extract_features.py --device
cuda`, and copy `features.npz` back; the notebook then only loads it. Features match across machines
(float32; max difference ~1e-5 between the 4090 and the M5).

Candidates (logistic regression, RBF-SVM, gradient boosting, a class-weighted neural head with learned
layer weights) are compared by 5-fold CV grouped by TV show on train + valid; the best by CV AUC is refit
and reported once on the test shows. Writes `outputs/najdi-classifier/model.joblib` (+ `model.json` with
the chosen model, layers, CV and test scores).

## 3. Use

Published (public, CC BY-NC-SA 4.0): **https://huggingface.co/nsa01n/najdi-classifier** — the
dialect-vs-MSA head as `model.safetensors` + a numpy/transformers loader (`inference.py`). Re-export after
retraining with `.venv-2/bin/python najdi-classifier/export_hf.py` (checks the export against
`model.joblib`), then upload `outputs/najdi-classifier/hf/` with `huggingface_hub`. Card source:
`hf_model_card.md`; loader source: `hf_inference.py`.


```python
from najdi_score import DialectScorer, load_audio

DialectScorer("outputs/najdi-classifier/model.joblib").p_dialect(load_audio("clip.wav"))  # 0..1
```

In the eval pipeline, set `"dialect": {"model": "outputs/najdi-classifier/model.joblib"}` under
`metrics`, then `eval/.venv/bin/python eval/run.py --config <cfg> --stage score --only dialect`.

## Classes

The model predicts MSA vs Dialect (every other label). SADA labels used: Najdi, Hijazi, Khaliji, ModernStandardArabic, Other (Shamali, Janubi, Levantine, Egyptian, Iraqi,
Yemeni, Maghrebi; Shamali and Janubi have under 30 clean segments each). Only clean, single-speaker,
3–15 s segments are used. Each TV show is in exactly one of train / valid / test.
