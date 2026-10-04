# Emotional Najdi TTS: instructions for Claude

- At the start of every session, before doing any other work, use the `najdi-start` skill: ask the
  member for their name and task (if they haven't said), then resume the task from its worklog.
- Commit and push only through the `najdi-commit` skill. Every commit is documented in
  `docs/worklog/<task-id>.md` and pushed immediately.
- Keep all work inside the proposal goals and scope in
  `.claude/skills/najdi-commit/references/project-goals.md`; flag anything out of scope before doing it.
- Never commit datasets, audio, model checkpoints, or secrets. Link them in the worklog instead.
