# testset/: held-out Najdi test set (task 0.4)

Owner: Naif Alotaibi (took over from Mohammed Alasiri on 2026-10-27). Protocol: `docs/evaluation-plan.md`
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
  drops go in `DROPPED` with a reason. `select` ignores `DROPPED` (it still reproduces the reviewed
  draft) and `cut` leaves the drops out, so no unreviewed item can enter the set.
- **Not yet:** emotion labels (SADA has none; part C), `text_norm` (1.6), the 80 text-only marker
  sentences (part B, on the 3.1 branch).

## Frozen version

**v1, frozen 2026-10-27** (Naif Alotaibi): draft 2 minus the 72 items in `DROPPED` (67 dropped in the
native review, 5 not reviewed). Never change these files; a new version gets a new hash and a worklog entry.

| File | Items | sha256 |
|---|---|---|
| `test.jsonl` | 173 | `1dce056b9afaac71773b2c9aa52ee283e2a66e48b441598cc971f1afd2a60ac7` |
| `refs.jsonl` | 173 | `cdcb6160ddd05b3a54985b44872b5dc0dfe6650e2e0c13329ceec7cef8d76479` |

**Download (private, team only):** Hugging Face dataset
[`nsa01n/najdi-heldout-test`](https://huggingface.co/datasets/nsa01n/najdi-heldout-test) holds exactly these
two files, the 247 clips they use (items and references) and `exclusion.json`:

```bash
hf download nsa01n/najdi-heldout-test --repo-type dataset --local-dir outputs/heldout
shasum -a 256 outputs/heldout/test.jsonl outputs/heldout/refs.jsonl   # must match the table
```

16.6 min of speech, 74 speakers, 120 male / 53 female; drama 60, comedy 73, social 40. Two shows are
thin after the review: «غلطة نوف» 8 items, «حديث المجالس» 4.

Draft 2 (2026-10-26, before review): `test.jsonl` sha256 `c47b9e161315556428cf7aae8a75004325eecb485a03b3ea6a398843a3dbb15b` (245 items).
