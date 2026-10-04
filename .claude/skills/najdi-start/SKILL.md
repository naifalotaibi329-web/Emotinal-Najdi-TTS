---
name: najdi-start
description: Start or resume a work session on the Emotional Najdi TTS project. Use at the beginning of every session, when a team member introduces themselves ("I'm Naif, working on 1.1"), names a task to work on, or asks "where did I stop?" / "continue my task". Identifies the member and task, restores the task branch, reads the task's worklog to find where the last session stopped, checks dependencies, then continues the work.
---

# Najdi TTS: start / resume a session

Goal: the member says who they are and which task they are on; you pick up exactly where that task
was left, without them having to re-explain anything.

Project goals and task list: `../najdi-commit/references/project-goals.md`. Read it first.

## 1. Who and what

If the member has not given both, ask in one short message:
"What's your name, and which task are you working on (ID like 1.1, or the task name)?"

- Match the name to a team member in **Who works on what** (first name is enough; accept spelling
  variants such as Aldekhiyl/Aldakhyl). There are two members called Mohammed: if only "Mohammed" is
  given, ask which one. If the name matches no one, ask again.
- If they gave only their name, list their tasks from **Who works on what** (owned tasks first, with
  each task's Status from `docs/worklog/<task-id>.md` if it exists) and ask which one to work on.
  Suggest the owned task that is In progress, or the first Not started task whose dependencies are Done.
- Match the task by ID or by name against the task table. If several fit, show the candidates and ask.
- Check the task's **Assignee** column. If the member is not an assignee and the task is not "All",
  say who owns it and ask whether they are helping that person or picking the wrong task. If the task
  has a co-assignee (e.g. Waleed Almutairi, Mohammed Aldekhiyl), mention them, since they share the branch.
- Note the task's **Reviewer**; it is used when the PR is opened.

## 2. Sync the repo

1. `git fetch origin --prune`
2. If the working tree has uncommitted changes, stop and ask: commit them first (use `najdi-commit`),
   stash them, or keep them. Never discard them.
3. Run the one-time setup check from `najdi-commit` step 0 (hooks path, git user.name/email).
4. Switch to `main` and `git pull --ff-only` so dependencies merged by teammates are present.

## 3. Restore the task branch

Branch name: `<firstname-lowercase>/<task-id>-<slug>`.

- Look for an existing branch for this task: `git branch -a --list "*/<task-id>-*"`.
  - Member's own branch exists (local or `origin/...`): switch to it, then
    `git pull --rebase origin <branch>`; then `git rebase main` only if the member agrees (it rewrites
    their branch; push afterwards needs `--force-with-lease`).
  - Only a teammate's branch exists for this task: tell the member, and ask whether to continue on
    that branch (shared task) or start their own from it.
  - None: create it from `main` with a short slug from the task name, e.g. `naif/1.1-sada-filter`.

## 4. Find where the work stopped

Read, in this order:
1. `docs/worklog/<task-id>.md`: the header **Status** and **Resume here** lines, then the newest
   entry (top), especially **Next steps** and **Problems / decisions**.
2. `git log --oneline -15 --grep "^\[<task-id>\]" --all`: recent commits for the task on any branch.
3. Open PRs or merged commits on `main` for the task, if any.
4. The files those commits touched, to see the current state of the code.

If there is no worklog file and no commits, this is a fresh start: create
`docs/worklog/<task-id>.md` from `../najdi-commit/templates/worklog-entry.md` with Status
"In progress" and leave it uncommitted until the first real change.

## 5. Check dependencies

From the task list, read the task's **Depends on** IDs. For each, check its worklog Status (or merged
commits on `main`). If a dependency is not Done, say which one and what that means (e.g. "2.2 needs
the normalized data from 1.6, which is still In progress; you can build the training script now but
not run the final training"). Do not block the member; inform them.

## 6. Brief the member, then continue

Give a short briefing (no more than ~10 lines):
- Name, task ID and name, branch, co-assignee and reviewer, the proposal goal it serves (objective / RQ).
- What was done last (date, who) and the **Resume here** / **Next steps** items.
- Dependency warnings and any open problem from the last entry.
- The concrete next action you propose.

Then ask "Continue with <next action>?" and, once confirmed, do the work. Keep the work inside the
task's scope and the proposal's **In scope** list; if the member asks for something out of scope or
belonging to another task, say so before doing it.

## 7. During and at the end of the session

- Commit and push through `najdi-commit` at every meaningful step (each one pushes).
- Before the session ends (member says they are done / stopping), run `najdi-commit` once more so the
  worklog's **Status** and **Resume here** lines say exactly where to pick up next time.
