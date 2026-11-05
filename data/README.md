# data/: manifest builders (no audio, no datasets)

Scripts that turn a source into a manifest in the common format (`docs/architecture.md` §3.1). Audio,
clips and manifests are written to `outputs/` (git-ignored); only the code lives here.

| File | Task | What |
|---|---|---|
| `sada_najdi.py` | 1.1 | 20–30 h of natural Najdi speech from SADA: select → audio → cut → quality → final |

## sada_najdi.py (task 1.1)

```bash
python3 najdi-classifier/sada_fetch.py meta --root outputs/sada-full     # SADA CSVs (Kaggle v23)
python3 data/sada_najdi.py select --root outputs/sada-full                # funnel + najdi/candidates.jsonl
python3 data/sada_najdi.py audio  --root outputs/sada-full --workers 64   # resumable
python3 data/sada_najdi.py cut    --root outputs/sada-full                # najdi/clips/*.wav
najdi-classifier/.venv/bin/python data/sada_najdi.py quality --root outputs/sada-full   # SQUIM, needs torch
python3 data/sada_najdi.py final  --root outputs/sada-full --hours 28.7   # najdi/manifest.jsonl (= 2.3 hours, RQ2)
```

- Najdi, single speaker, a transcript, 2–20 s, Clean or Noisy audio; nothing from the 0.4 held-out set
  (`outputs/heldout/exclusion.json`: shows, speakers, segments), checked again in code on the final manifest.
- Clean alone is ~19 h, so every Clean clip that passes the checks is kept and the Noisy clips with the best
  reference-free PESQ estimate (torchaudio SQUIM) fill up to `--hours`.
- Splits by show (SADA speaker IDs are only unique within an episode file): a few whole shows are `dev`.
- Native check of a sample (dialect, emotion, audio, transcript): `labels/label_app/`.

Decisions and numbers: `docs/worklog/1.1.md`.
