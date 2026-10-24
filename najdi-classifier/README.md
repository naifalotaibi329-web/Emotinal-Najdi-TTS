# najdi-classifier/: automatic Najdi-ness score (task 3.1)

A speech dialect classifier trained on SADA dialect labels. Its P(Najdi) is the `najdi` metric of the
evaluation pipeline (`eval/`). Proposal and open decisions: `docs/najdi-measure-proposal.md` (pending
agreement in 0.3 / 0.4).

| File | What |
|---|---|
| `sada_fetch.py` | On the storage server (standard library only): SADA metadata, selection, episode download, segment cutting |
| `najdi_classifier.ipynb` | Features, training, test on unseen shows, sanity check on TTS outputs, saves the model |
| `najdi_score.py` | Whisper-encoder features + `NajdiScorer`, shared by the notebook and `eval/metrics.py` |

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

Then copy the clips (~1 GB) to the machine that trains:

```bash
rsync -a nsa@192.168.1.134:sada/clips nsa@192.168.1.134:sada/clips.jsonl outputs/sada/
```

Source of record: Kaggle `sdaiancai/sada2022` v23, CC BY-NC-SA 4.0 (`docs/worklog/0.5.md`). The data,
features and model stay out of git (`outputs/`).

## 2. Train (notebook)

```bash
uv venv najdi-classifier/.venv --python 3.11
uv pip install --python najdi-classifier/.venv/bin/python -r najdi-classifier/requirements.txt ipykernel
najdi-classifier/.venv/bin/python -m ipykernel install --user --name najdi-classifier --display-name "Python (najdi-classifier)"

najdi-classifier/.venv/bin/jupyter lab najdi-classifier/najdi_classifier.ipynb     # kernel: Python (najdi-classifier)
# or headless (feature extraction takes ~1 h on an M5; caffeinate keeps the Mac awake):
caffeinate -i najdi-classifier/.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 najdi-classifier/najdi_classifier.ipynb
```
In VS Code / Cursor: open the notebook → Select Kernel → "Python (najdi-classifier)".

Writes `outputs/najdi-classifier/model.joblib` (+ `model.json` with layer, C, test scores).

## 3. Use

```python
from najdi_score import NajdiScorer, load_audio
NajdiScorer("outputs/najdi-classifier/model.joblib").proba(load_audio("clip.wav"))
```

In the eval pipeline, set `"najdi": {"model": "outputs/najdi-classifier/model.joblib"}` under
`metrics`, then `eval/.venv/bin/python eval/run.py --config <cfg> --stage score --only najdi`.

## Classes

Najdi, Hijazi, Khaliji, ModernStandardArabic, Other (Shamali, Janubi, Levantine, Egyptian, Iraqi,
Yemeni, Maghrebi; Shamali and Janubi have under 30 clean segments each). Only clean, single-speaker,
3–15 s segments are used. Each TV show is in exactly one of train / valid / test.
