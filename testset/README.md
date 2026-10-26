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
- **13 held-out TV shows chosen by design** (`HELDOUT_SHOWS`): everyday conversation only (5 drama,
  5 family/comedy, 3 social/majlis), with female speakers, and not the big training shows (about 15 h of
  SADA's 122 h of Najdi). Left out on purpose: kids' shows, game shows, history drama, documentaries,
  awareness and cooking programmes. **Every SADA spelling of a show is held out** (e.g. «شير شات» /
  «شير شاتشير شات»), so a show cannot reach training under another name.
- SADA speaker IDs are unique only within an episode file, so the split is by show; 1.1 excludes
  everything in `exclusion.json`.
- Equal quota per show (no show above ~8%), ≤ 4 items per speaker, speakers taken alternately female /
  male; **one fixed reference per item**: another Clean clip of the same speaker and episode, 6–15 s.
- **Native review** (keep / drop: not Najdi speech, poetry, music, wrong transcript) before freezing;
  drops go in `DROPPED` with a reason, then the builder is rerun.
- **Not yet:** emotion labels (SADA has none; part C), `text_norm` (1.6), the 80 text-only marker
  sentences (part B, on the 3.1 branch).

## Frozen version

Not frozen yet: Mohammed Alasiri reviews this draft before training starts. When frozen, record here the
`test.jsonl` sha256 and never change the file; a new version gets a new hash and a worklog entry.

Draft 2 (2026-10-26): `test.jsonl` sha256 `c47b9e161315556428cf7aae8a75004325eecb485a03b3ea6a398843a3dbb15b` (245 items, before review).
