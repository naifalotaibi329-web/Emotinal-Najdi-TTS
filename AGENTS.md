# Emotional Najdi TTS: instructions for AI coding agents

These instructions apply to every agent harness used on this repo (Claude Code, Codex, Prime Agent,
or any other). The team workflow is defined in three skills, stored in the open Agent Skills format
(`SKILL.md` with `name` / `description` front matter):

| Skill | File | When |
|---|---|---|
| `najdi-start` | `.agents/skills/najdi-start/SKILL.md` | Start of every session: who is working, on which task; resume it |
| `najdi-commit` | `.agents/skills/najdi-commit/SKILL.md` | Every commit: document, commit, push |
| `najdi-pr` | `.agents/skills/najdi-pr/SKILL.md` | Task done: open the PR to `main` with Naif Alotaibi as reviewer |

If your harness loads skills automatically (Codex reads `.agents/skills/`, Claude Code reads
`.claude/skills/`, which links to the same folders), use them by name. If it does not, **open the
SKILL.md file and follow it step by step**; paths inside a skill are relative to that skill's folder.

## Rules

1. **Start of session:** before doing any other work, follow `najdi-start`: ask the member for their
   name and task (if they haven't said), then resume the task from `docs/worklog/<task-id>.md`.
2. **Commits:** only through `najdi-commit`. Every commit is documented in
   `docs/worklog/<task-id>.md`, uses the message format `[<task-id>] <type>: <summary>`, and is pushed
   immediately. Never commit directly to `main`.
3. **Scope:** keep all work inside the proposal goals, scope and task list in
   `.agents/skills/najdi-commit/references/project-goals.md`; flag anything out of scope or belonging
   to another member's task before doing it.
4. **Never commit** datasets, audio, model checkpoints, or secrets. Link them in the worklog instead.
5. **Git hooks** in `.agents/skills/najdi-commit/hooks/` enforce rules 2, 4 and 6 for everyone,
   whichever agent (or none) made the commit. Setup once per clone (also installs `pre-commit`):
   `bash .agents/skills/najdi-commit/scripts/install-hooks.sh`.
6. **One code style:** every commit must pass `.pre-commit-config.yaml` (ruff lint + format with
   `ruff.toml`, whitespace checks). Write code in that style, fix findings instead of silencing them,
   and never skip the checks with `--no-verify`.
