#!/usr/bin/env bash
# One-time setup per clone: use the team hooks, install the lint/format checks, create the docs folder.
set -e
root=$(git rev-parse --show-toplevel)
cd "$root"
chmod +x .agents/skills/najdi-commit/hooks/*
git config core.hooksPath .agents/skills/najdi-commit/hooks
mkdir -p docs/worklog
[ -f docs/worklog/README.md ] || cat > docs/worklog/README.md <<'EOF'
# Worklog

One file per task from the project plan: `docs/worklog/<task-id>.md` (e.g. `1.1.md`).
Each commit adds an entry at the top (newest first): what was done, which proposal goal it serves,
how to reproduce it, results, problems, and next steps.
Template: `.agents/skills/najdi-commit/templates/worklog-entry.md`.
EOF
# Lint and spacing checks (.pre-commit-config.yaml, ruff.toml) run in the pre-commit hook, which needs
# the pre-commit tool: prefer an existing install, then uv, then pip.
if ! command -v pre-commit >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv tool install pre-commit
  else
    python3 -m pip install --user pre-commit
  fi
fi
pc=$(command -v pre-commit || true)
[ -n "$pc" ] || pc="$(python3 -m site --user-base)/bin/pre-commit"
if [ -x "$pc" ] || command -v pre-commit >/dev/null 2>&1; then
  "$pc" install-hooks >/dev/null  # download ruff and the checks once, so the first commit is fast
  echo "✔ Lint/spacing checks ready ($("$pc" --version))."
else
  echo "✖ Could not install pre-commit. Install it (pip install pre-commit) and rerun this script." >&2
  exit 1
fi
echo "✔ Hooks enabled (commit-msg, pre-commit with lint/spacing, post-commit auto-push). Worklog folder ready."
