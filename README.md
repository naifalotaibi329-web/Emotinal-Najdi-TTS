# Emotional Najdi TTS

Text-to-speech that speaks the **Najdi dialect** of central Saudi Arabia, with control over emotion
(neutral, happy, sad, angry). Instead of training from scratch, we fine-tune open-source pretrained TTS
models on Najdi speech and measure whether they really sound Najdi.
MSc AI project, Group 3.

## Why

Arabic TTS models mostly speak Modern Standard Arabic (MSA). Najdi is spoken, not written, and there
is little clean Najdi speech to train on. The project asks three questions:

| | Research question |
|---|---|
| **RQ1** | Can fine-tuning a pretrained TTS model on Najdi speech produce natural Najdi-dialect speech? |
| **RQ2** | Which training data works better: natural Najdi speech or synthetic Najdi speech? |
| **RQ3** | Can reference-audio emotion prompting reliably control the expressed emotion (happy, sad, angry)? |

Full goals, scope and the task plan: [`project-goals.md`](.agents/skills/najdi-commit/references/project-goals.md).

## How it works

```
Najdi text ──► fine-tuned TTS (XTTS-v2 / Habibi / VoxCPM2) ──► speech
                     ▲                                          │
   training data:    │                                          ▼
   · natural Najdi speech from SADA (2.2)          evaluation on a held-out Najdi test set:
   · synthetic Najdi speech, 28.7 h (1.2 → 2.3)    CER/WER, speaker similarity, UTMOS,
   · emotion reference clips (2.4 / 2.5)           P(dialect) classifier, native listeners
```

1. **Data.** Natural Najdi speech is filtered from the SADA corpus (1.1). The synthetic set (1.2) is
   20,485 Najdi sentences written with Claude and spoken by one ElevenLabs voice: 28.7 h.
2. **Training.** The same recipe runs on natural data (2.2) and synthetic data (2.3), with the same model,
   hours and settings, so that only the data type differs (RQ2).
3. **Evaluation.** Every system is scored on the same held-out Najdi test set (0.4, 173 SADA clips
   that no model trains on). Scores come with 95% bootstrap confidence intervals and paired differences.
4. **Listening test.** Native speakers judge whether each clip sounds Najdi (`eval/najdi_vote.py`). They
   also check the automatic dialect score.

## Results so far (held-out set, 173 items)

Mean over the test items. Full table with CIs and paired tests: `outputs/eval/heldout/results.md`,
summarised in [`docs/worklog/2.3.md`](docs/worklog/2.3.md).

| System | CER ↓ | WER ↓ | Speaker sim ↑ | P(dialect) ↑ | UTMOS ↑ |
|---|---|---|---|---|---|
| Real recordings (SADA) | 0.105 | 0.246 | – | 0.819 | 1.84 |
| XTTS-v2, pretrained | 0.083 | 0.162 | 0.576 | 0.453 | 2.21 |
| **XTTS-v2 fine-tuned on synthetic Najdi (ours, 2.3)** | **0.030** | **0.109** | 0.493 | 0.761 | 2.81 |
| Habibi SAU | 0.071 | 0.149 | 0.717 | 0.745 | 1.73 |
| NAMAA-Saudi-TTS-V2 | 0.084 | 0.164 | **0.720** | 0.743 | 1.72 |
| Wittify Fasee7-Najdi-Small | 0.084 | 0.212 | 0.541 | 0.779 | 2.06 |
| OmniVoice-Najdi | 0.091 | 0.192 | 0.543 | 0.731 | 2.43 |
| Magpie-TTS-Saudi-Arabic (no voice cloning) | 0.033 | 0.131 | 0.132 | **0.812** | 2.80 |

Fine-tuning XTTS-v2 on the synthetic set raised P(dialect) from 0.453 to 0.761. Our model is now the
most intelligible system and as dialectal as the public Najdi/Saudi models that clone a voice, but it
clones voices less well than they do. P(dialect) separates dialect from MSA but not Najdi from other
Saudi dialects. The listening test is there for that.
RQ1 (natural data, 2.2) and RQ3 (emotion, 2.4/2.5) are still in progress.

## Repository map

| Folder | What | Task |
|---|---|---|
| [`synth/`](synth) | Synthetic dataset: Najdi sentences, ElevenLabs synthesis, manifests | 1.2 |
| [`testset/`](testset/README.md) | Builds the held-out Najdi test set from SADA | 0.4 |
| [`train/`](train/README.md) | Fine-tuning recipes (Habibi, XTTS-v2, VoxCPM2 LoRA), Colab and vast.ai runners | 2.2, 2.3 |
| [`models/`](models) | One inference adapter per TTS model, all called the same way by the pipeline | 3.1 |
| [`eval/`](eval/README.md) | Evaluation pipeline: synthesize, score, report; listening tests | 3.1, 3.6 |
| [`najdi-classifier/`](najdi-classifier/README.md) | Dialect-vs-MSA speech classifier behind the P(dialect) metric | 3.1 |
| [`docs/`](docs) | Architecture, evaluation plan, and one worklog per task in `docs/worklog/` | all |

Datasets, audio and model weights are not in git. The worklogs link to where they are stored. Generated
results go to `outputs/` (git-ignored).

## Quick start

Evaluate systems on the held-out set (each model adapter has its own venv under `models/<name>/.venv`):

```bash
uv venv eval/.venv --python 3.11
uv pip install --python eval/.venv/bin/python -r eval/requirements.txt
eval/.venv/bin/python eval/run.py --config eval/configs/heldout.json --stage score --systems xtts_2_3
eval/.venv/bin/python eval/run.py --config eval/configs/heldout.json --stage report
```

Run the "Is it Najdi?" listening test with native speakers:

```bash
eval/.venv/bin/python eval/najdi_vote.py make  --config eval/configs/heldout.json --items 20   # blind page
eval/.venv/bin/python eval/najdi_vote.py site  --config eval/configs/heldout.json             # web copy, no key
eval/.venv/bin/python eval/najdi_vote.py score --config eval/configs/heldout.json --labels votes/*.csv
```

`make` picks 20 held-out sentences and plays each one from every system in random order, with names hidden.
Listeners mark each clip Najdi / Other dialect / MSA / Can't tell. `score` reports, per system, the share
heard as Najdi with a 95% CI, next to the automatic P(dialect). Details: [`eval/README.md`](eval/README.md).

## Licensing

SADA is cleared for non-commercial use. The Habibi Saudi checkpoints are CC-BY-NC-SA 4.0. Model and data
licences are recorded in [`docs/worklog/0.5.md`](docs/worklog/0.5.md). The project is for research only.

## Team

Naif Alotaibi, Mohammed Aldekhiyl (project manager), Mohammed Alasiri, Meshal Almutairi, Waleed Almutairi.

### Setup (once per member)

```bash
git clone https://github.com/naifalotaibi329-web/Emotinal-Najdi-TTS.git
cd Emotinal-Najdi-TTS
bash .agents/skills/najdi-commit/scripts/install-hooks.sh   # hooks + lint/spacing checks (installs pre-commit)
git config user.name  "Your Name"
git config user.email "you@example.com"   # the email on your GitHub account
```

Every commit runs the checks in `.pre-commit-config.yaml` on the staged files: ruff lint and format
(settings in `ruff.toml`, 120 columns) and whitespace / end-of-file / JSON / YAML checks. If a check fixes
a file, the commit stops: review the change, `git add` it, and commit again. Run them on everything with
`pre-commit run --all-files`. Hand-laid tables can be kept with `# fmt: off` / `# fmt: on`.

### How we work (with any AI coding agent)

Works with Claude Code, Codex, Prime Agent, or any agent that reads `AGENTS.md`.
The skills live in `.agents/skills/` (Claude Code sees them through `.claude/skills/`).

1. Open your agent in the repo and say who you are and your task, e.g. **"I'm Naif, working on 1.1"**.
   The agent (`najdi-start` skill) switches to your task branch, reads where the task stopped, checks
   dependencies, and continues the work.
2. When you finish a step, say **"commit my work"**. The agent (`najdi-commit` skill) documents it in
   `docs/worklog/<task-id>.md`, commits with the format `[<task-id>] <type>: <summary>`, and pushes.
3. When a task is done, say **"open a PR"**. The agent (`najdi-pr` skill) opens a pull request to `main`
   and requests review from Naif Alotaibi (plus the task's reviewer).

Rules enforced by git hooks: commit messages need a task ID, no audio/data/model weights/secrets in
git, every commit on a task branch is pushed automatically. Nobody commits directly to `main`.
