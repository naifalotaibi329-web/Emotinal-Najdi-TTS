---
name: najdi-pr
description: Open a pull request to main for a task on the Emotional Najdi TTS project, with Naif Alotaibi requested as reviewer. Use whenever a team member says a task is done, asks to "open a PR", "create a pull request", "send for review", or "merge my task", or when najdi-commit reaches its pull-request step.
---

# Najdi TTS: open a pull request

Goal: every finished task reaches `main` through one PR that explains what was done, links the
worklog, and asks **Naif Alotaibi** (GitHub `naifalotaibi329-web`) to review it.

Task table (IDs, names, reviewers): `../najdi-commit/references/project-goals.md`.

## Reviewers

| Member | GitHub login |
|---|---|
| Naif Alotaibi | `naifalotaibi329-web` |
| Meshal Almutairi | `meshal011` |
| Mohammed Aldekhiyl (PM) | `mohammed-aldekhiyl` |
| Mohammed Alasiri | unknown: mention by name only |
| Waleed Almutairi | unknown: mention by name only |

The reviewer requested in GitHub is always **Naif** (`naifalotaibi329-web`). Also request the
task's **Reviewer** from the task table if it is someone else whose login is known. If Naif is
the author of the PR, GitHub does not allow him to review it. In that case, request the task's
Reviewer instead (or the PM, `mohammed-aldekhiyl`, if the task's Reviewer is "-", "All", or has
no known login), and tell the member.

If a login above is wrong, or a member's login becomes known, update this table in the same PR.

## 1. Check the branch is ready

1. Current branch must be a task branch `<firstname>/<task-id>-<slug>`, never `main`. Take the
   task ID from the branch name; if it is missing, ask.
2. `git status --porcelain` must be empty. If not, commit first with `najdi-commit`.
3. `git fetch origin` and make sure the branch is pushed and not ahead:
   `git status -sb` shows no `ahead`. If it is ahead, `git push -u origin HEAD`.
4. `git log --oneline origin/main..HEAD` must list at least one commit. Every subject must start
   with `[<task-id>]` (`[0.0]` is fine on any branch for housekeeping).
5. `docs/worklog/<task-id>.md` exists. Its **Status** should be `Done` for a finished task. If the
   member is opening the PR early (draft, or asking for feedback), use `--draft` and say so.
6. The whole branch passes the lint/spacing checks:
   `pre-commit run --from-ref origin/main --to-ref HEAD`. If files change, commit the fixes with
   `najdi-commit` (type `chore`) before opening the PR.
7. Check for an existing PR: `gh pr list --head <branch> --state open`. If one exists, do not open
   a second one: update it (`gh pr edit`) and add the reviewer if missing.

Stop and tell the member if any check fails; do not open the PR with data, audio, checkpoints or
secrets in the diff (`git diff --stat origin/main...HEAD` and look).

## 2. Write the PR

- **Title:** `[<task-id>] <task name from the task table>` (housekeeping: `[0.0] <short summary>`).
- **Body** (write it to a temporary file and pass `--body-file`):

```markdown
## Task
<task-id> · <task name> · Assignee: <names> · Proposal goal: <objective / RQ>

## What was done
<the newest worklog entry's "What I did" and "Results", shortened; real numbers only>

## How to check it
<the worklog's "How to run / reproduce" commands>

Worklog: docs/worklog/<task-id>.md

## Checklist
- [ ] Worklog updated (Status, Resume here, newest entry)
- [ ] No datasets, audio, checkpoints or secrets committed
- [ ] Results recorded with the test set used (or "No results yet")
- [ ] Stays inside the proposal scope

Reviewer: @naifalotaibi329-web <and the task reviewer's name, with @login if known>

🤖 Generated with [Claude Code](https://claude.com/claude-code)
```

Use the attribution line your harness asks for at the end, or none if it asks for none.

## 3. Create it

```bash
gh pr create --base main --head <branch> \
  --title "[<task-id>] <task name>" --body-file <tmp-body.md> \
  --reviewer naifalotaibi329-web [--reviewer <task reviewer login>] [--draft]
```

- If `gh` reports that a reviewer cannot be requested (author, or not a collaborator), create the
  PR without that `--reviewer`, then add the fallback reviewer with
  `gh pr edit <number> --add-reviewer <login>`.
- If `gh` is not installed or not logged in, give the member the compare link
  `https://github.com/naifalotaibi329-web/Emotinal-Najdi-TTS/compare/main...<branch>?expand=1`
  together with the title and body to paste, and tell them to add Naif as reviewer.
- Never merge the PR yourself, and never push to `main`.

## 4. Record and report

1. Add the PR link to the newest entry of `docs/worklog/<task-id>.md` (under **Next steps**:
   "PR #<n> waiting for review by <reviewer>") and set **Resume here** to "Address review comments
   on PR #<n>". Commit and push it through `najdi-commit` (`[<task-id>] docs: link PR #<n>`).
2. Tell the member: PR number and URL, reviewers requested, draft or ready, and anything a check
   flagged.
