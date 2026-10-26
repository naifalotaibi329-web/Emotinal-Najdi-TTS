# testset/: held-out Najdi test set (task 0.4)

Owner: Mohammed Alasiri (Naif Alotaibi helping, agreed with Mohammed). Protocol: `docs/evaluation-plan.md`
(0.3); manifest format: `docs/architecture.md` section 3.1.

| File | What |
|---|---|
| `build_heldout.py` | On the storage server (standard library only): selects, downloads and cuts the set from SADA |

```bash
scp testset/build_heldout.py nsa@192.168.1.134:~/sada/ && ssh nsa@192.168.1.134
cd ~/sada && python3 build_heldout.py select && python3 build_heldout.py audio && python3 build_heldout.py cut
rsync -a nsa@192.168.1.134:sada/heldout/ outputs/heldout/      # on the machine that evaluates
shasum -a 256 outputs/heldout/test.jsonl                        # must match the frozen hash below
```

Outputs (git-ignored, `outputs/heldout/`): `test.jsonl` (the `test_heldout` manifest), `refs.jsonl` (one
fixed voice reference per item, in the eval pipeline's format), `clips/` (16 kHz WAV), `exclusion.json`
(shows, speakers and segments that every training manifest must exclude).

## How it is built

- **Real Najdi speech** from SADA (Kaggle `sdaiancai/sada2022` v23, CC BY-NC-SA 4.0): `SpeakerDialect`
  Najdi, Clean audio, single speaker, 3–12 s, hand transcript (`GroundTruthText` as `text`).
- **Held out by TV show.** SADA speaker IDs are unique only within an episode file, so a speaker-level
  split is impossible; whole shows are held out instead (the 9 shows the 3.1 dialect classifier was
  tested on, 8.1 h of Najdi out of 122 h). 1.1 excludes them entirely: `exclusion.json`.
- At most 4 items per speaker; every eligible female speaker's clips are kept (the shows are mostly male).
- **One fixed reference per item:** another Clean clip of the same speaker in the same episode.
- **Not yet:** emotion labels (SADA has none; manual labels for RQ3 are a later step), `text_norm`
  (needs the 1.6 normalizer), and the 80 text-only marker sentences (3.1, added when 3.1 merges).

## Frozen version

Not frozen yet: Mohammed Alasiri reviews this draft before training starts. When frozen, record here the
`test.jsonl` sha256 and never change the file; a new version gets a new hash and a worklog entry.

Draft 2026-10-26: `test.jsonl` sha256 `4bf3befcae913795c67e14fa619860e5819e59e87ae673159dd8c5b1fa030e01`.
