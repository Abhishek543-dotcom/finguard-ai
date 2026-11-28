#!/usr/bin/env bash
set -euo pipefail

BRANCH_NAME="${1:-feat/genai-2026-expansion-and-wiki-docs}"
BASE_BRANCH="${2:-main}"

echo "=== FinGuard AI: Automated Feature Branch, Commit, Push & PR Helper ==="

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "ERROR: Run this script from inside your cloned finguard-ai Git repository."
  exit 1
fi

# 1. Create or switch to feature branch
if git show-ref --verify --quiet "refs/heads/${BRANCH_NAME}"; then
  echo "Switching to existing branch: ${BRANCH_NAME}"
  git checkout "${BRANCH_NAME}"
else
  echo "Creating new feature branch: ${BRANCH_NAME}"
  git checkout -b "${BRANCH_NAME}"
fi

# 2. Run test suite before committing if pytest is available
if command -v poetry >/dev/null 2>&1; then
  echo "Running Poetry test suite..."
  poetry run pytest -v || { echo "Tests failed! Fix before pushing."; exit 1; }
elif command -v pytest >/dev/null 2>&1; then
  echo "Running pytest..."
  PYTHONPATH=src pytest -v || { echo "Tests failed! Fix before pushing."; exit 1; }
fi

# 3. Stage & commit
git add src/ notebooks/ docs/ tests/ scripts/ PR_DESCRIPTION.md
if git diff --cached --quiet; then
  echo "No new staged changes to commit."
else
  git commit -m "feat: add 2026 GenAI notebooks (11-15), A2A/memory/context modules, and wiki docs"
fi

# 4. Push branch to origin
echo "Pushing ${BRANCH_NAME} to origin..."
git push -u origin "${BRANCH_NAME}"

# 5. Open Pull Request automatically via GitHub CLI (if installed) or print direct PR link
if command -v gh >/dev/null 2>&1; then
  echo "Creating GitHub Pull Request via gh CLI..."
  gh pr create \
    --base "${BASE_BRANCH}" \
    --head "${BRANCH_NAME}" \
    --title "feat: 2026 GenAI Expansion (NB 11-15), A2A/Memory/Context Modules & Deep-Dive Wiki Docs" \
    --body-file PR_DESCRIPTION.md
else
  REMOTE_URL=$(git config --get remote.origin.url | sed -E 's#git@github.com:#https://github.com/#; s#\.git$##')
  echo ""
  echo "Branch pushed! GitHub CLI (gh) not installed — open your PR in 1 click here:"
  echo "  ${REMOTE_URL}/compare/${BASE_BRANCH}...${BRANCH_NAME}?expand=1"
  echo "(Paste the contents of PR_DESCRIPTION.md as the Pull Request body.)"
fi
