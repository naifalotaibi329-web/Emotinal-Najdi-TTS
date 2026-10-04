#!/usr/bin/env bash
# One-time setup per clone: use the team hooks and create the docs folder.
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
echo "✔ Hooks enabled (commit-msg, pre-commit, post-commit auto-push). Worklog folder ready."
