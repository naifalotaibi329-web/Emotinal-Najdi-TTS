---
name: najdi-commit
description: Commit, document, and push work on the Emotional Najdi TTS project. Use whenever a team member wants to commit, push, save, or "wrap up" their work, finishes a task from the project plan, or asks to document what they did. Every commit gets a task ID from the plan, a worklog entry explaining what was done and which proposal goal it serves, and is pushed to GitHub immediately.
---

# Najdi TTS: commit → document → push

Every commit in this repo must (1) belong to a task in the project plan, (2) be documented in the
worklog, (3) serve a goal in the proposal, and (4) be pushed to GitHub right after it is made.
Follow the steps in order. Do not skip the push.

Project goals, research questions, scope and the task list: `references/project-goals.md`.
Read it at the start of every run; it is short.

## 0. One-time setup (only if not done in this clone)

Check: `git config core.hooksPath`. If it does not print `.agents/skills/najdi-commit/hooks`, run
`bash .agents/skills/najdi-commit/scripts/install-hooks.sh`. This enables the hooks that check the
commit message format, block large/secret files, and auto-push after each commit made outside the agent.

Also check `git config user.name` and `git config user.email` are set to the member's real name and
the email on their GitHub account. If not, ask the member for them; never invent them.

## 1. Look at the work

Run `git status`, `git diff --stat`, and `git diff` (plus `git diff --cached`). Read the changes;
understand what was actually done before writing anything about it.

Stop and fix before committing if any of these appear in the changes:
- Secrets: `.env`, API keys, Hugging Face / Cohere / vast.ai tokens, SSH keys → remove, add to `.gitignore`.
- Data or weights: audio (`.wav .mp3 .flac`), datasets, checkpoints (`.pt .ckpt .safetensors .bin`),
  or any file over 50 MB → do not commit; add to `.gitignore`, store on Hugging Face Hub / shared drive,
  and record the link in the worklog instead.
- Notebook outputs with large embedded audio/images → clear outputs first.

## 2. Map the work to the plan

Identify the task ID (0.1 – 4.4) from the task table in `references/project-goals.md`, using the branch
name, the files changed, and what the member says. If the member is not an assignee of that task,
mention it (they may be helping) and record it in the worklog entry. If more than one task fits or none does, ask the member;
do not guess.

Then check alignment with the proposal:
- Which objective / research question (RQ1, RQ2, RQ3) does this move forward?
- Is any of it in the **Out of scope** list? If yes, tell the member plainly and ask whether to keep it
  before committing. Do not silently drop or keep it.
- For experiment tasks (2.x, 3.x), check the fairness rules in the reference file (same held-out test
  set, same model and hours for RQ2, baseline for RQ1). If one is broken, say so in the worklog.

## 3. Branch

Never commit directly to `main`. If on `main`, create and switch to
`<firstname>/<task-id>-<short-slug>` (e.g. `naif/1.1-sada-filter`). If the work is on an existing task
branch, stay on it.

## 4. Write the documentation (before committing)

Append an entry to `docs/worklog/<task-id>.md` (create it from `templates/worklog-entry.md` if it does
not exist; newest entry at the top under the header). Fill every section from the actual diff and
what the member tells you:

- **What I did**: concrete changes, in plain sentences; name the files/modules.
- **Why / proposal goal**: the task ID, objective, and RQ it serves.
- **How to run / reproduce**: exact commands, config files, data location (links, not files).
- **Results**: numbers for experiments (UTMOS, CER/WER, MOS, emotion accuracy, hours of data…) with
  the test set used. Write "No results yet" rather than leaving it vague. Never invent numbers.
- **Problems / decisions**: what went wrong, what was changed from the plan and why.
- **Next steps**: what comes next and any task that is now unblocked.

Also update the two header lines at the top of the worklog file:
- **Status**: Not started / In progress / Blocked / Done.
- **Resume here**: one or two lines with the exact next action (file, function, command) so the
  `najdi-start` skill can continue the task in the next session, possibly for a different member.

If the change adds or changes how a module is used, also update that module's `README.md`
(or the root `README.md` if it is a top-level change). Keep the docs in the same commit as the code.

If the member does not know a result or a reason, ask once; if they still don't know, write that it is
unknown. Accuracy over completeness.

## 5. Commit

Stage only the intended files (`git add <paths>`, never `git add -A` blindly). Commit message format,
enforced by the `commit-msg` hook:

```
[<task-id>] <type>: <short summary in imperative mood, ≤ 72 chars>

What: <1–3 lines>
Why: <objective / RQ it serves>
Docs: docs/worklog/<task-id>.md
```

`<type>` is one of: `feat`, `fix`, `data`, `exp` (experiment/training run), `eval`, `docs`, `refactor`,
`chore`. Example: `[2.2] exp: fine-tune F5-TTS on 25h natural Najdi data`.

One logical change per commit. If the diff mixes two tasks, split it into two commits.

## 6. Push (every commit, no exceptions)

1. `git push -u origin HEAD`
2. If rejected because the remote has new commits: `git pull --rebase origin <branch>`, resolve
   conflicts with the member if any, then push again.
3. Never `git push --force` on `main` or on someone else's branch. Use `--force-with-lease` on the
   member's own branch only, and only after asking.
4. Confirm with `git status -sb` that the branch is not ahead of `origin`. If the push failed
   (auth, network), tell the member the exact error and the command to retry; do not report success.

## 7. Pull request when the task is done

When the member says the task is finished (or all Next steps for the task are done), open a PR to
`main` with `gh pr create` (if `gh` is not installed, give the member the compare link
`https://github.com/naifalotaibi329-web/Emotinal-Najdi-TTS/compare/main...<branch>` instead), titled `[<task-id>] <task name>`, body = the latest worklog entry plus a
checklist: docs updated, no data/secrets committed, results recorded. Request review from the
task's **Reviewer** in the task table (for "All" tasks, any other member; for "-", the PM picks one),
and mention the reviewer by name in the PR body so they are notified.

## 8. Report back

Tell the member in a few lines: task ID, commit hash, branch, push status, worklog file updated, and
any alignment or fairness issue you found.
