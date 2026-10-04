# Emotinal-Najdi-TTS

Emotional Najdi Text-To-Speech: fine-tuning an open-source pretrained TTS model on Saudi speech so it
speaks natural Najdi dialect in four styles (neutral, happy, sad, angry).
MSc AI project, Group 3.

## Team setup (once per member)

```bash
git clone https://github.com/naifalotaibi329-web/Emotinal-Najdi-TTS.git
cd Emotinal-Najdi-TTS
bash .claude/skills/najdi-commit/scripts/install-hooks.sh
git config user.name  "Your Name"
git config user.email "you@example.com"   # the email on your GitHub account
```

## How we work (with Claude Code)

1. Open Claude Code in the repo and say who you are and your task, e.g.
   **"I'm Naif, working on 1.1"**. Claude (`najdi-start` skill) switches to your task branch,
   reads where the task stopped, checks dependencies, and continues the work.
2. When you finish a step, say **"commit my work"**. Claude (`najdi-commit` skill) documents it in
   `docs/worklog/<task-id>.md`, commits with the format `[<task-id>] <type>: <summary>`, and pushes.
3. When a task is done, Claude opens a pull request to `main` for the PM to review.

Rules enforced by git hooks: commit messages need a task ID, no audio/data/model weights/secrets in
git, every commit on a task branch is pushed automatically. Nobody commits directly to `main`.

Plan, goals and task IDs: [`.claude/skills/najdi-commit/references/project-goals.md`](.claude/skills/najdi-commit/references/project-goals.md)
