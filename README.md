# Emotinal-Najdi-TTS

Emotional Najdi Text-To-Speech: fine-tuning an open-source pretrained TTS model on Saudi speech so it
speaks natural Najdi dialect in four styles (neutral, happy, sad, angry).
MSc AI project, Group 3.

## Team setup (once per member)

```bash
git clone https://github.com/naifalotaibi329-web/Emotinal-Najdi-TTS.git
cd Emotinal-Najdi-TTS
bash .agents/skills/najdi-commit/scripts/install-hooks.sh   # hooks + lint/spacing checks (installs pre-commit)
git config user.name  "Your Name"
git config user.email "you@example.com"   # the email on your GitHub account
```

Every commit runs the checks in `.pre-commit-config.yaml` on the staged files (required; the
`najdi-commit` skill runs them before committing): ruff lint and format
(settings in `ruff.toml`, 120 columns) and whitespace / end-of-file / JSON / YAML checks. If a check fixes
a file, the commit stops: review the change, `git add` it, and commit again. Run them on everything with
`pre-commit run --all-files`. Hand-laid tables can be kept with `# fmt: off` / `# fmt: on`.

## How we work (with any AI coding agent)

Works with Claude Code, Codex, Prime Agent, or any agent that reads `AGENTS.md`.
The skills live in `.agents/skills/` (Claude Code sees them through `.claude/skills/`).

1. Open your agent in the repo and say who you are and your task, e.g.
   **"I'm Naif, working on 1.1"**. the agent (`najdi-start` skill) switches to your task branch,
   reads where the task stopped, checks dependencies, and continues the work.
2. When you finish a step, say **"commit my work"**. the agent (`najdi-commit` skill) documents it in
   `docs/worklog/<task-id>.md`, commits with the format `[<task-id>] <type>: <summary>`, and pushes.
3. When a task is done, say **"open a PR"**. the agent (`najdi-pr` skill) opens a pull request to
   `main` and requests review from Naif Alotaibi (plus the task's reviewer).

Rules enforced by git hooks: commit messages need a task ID, no audio/data/model weights/secrets in
git, every commit on a task branch is pushed automatically. Nobody commits directly to `main`.

Plan, goals and task IDs: [`.agents/skills/najdi-commit/references/project-goals.md`](.agents/skills/najdi-commit/references/project-goals.md)
