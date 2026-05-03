#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/publish_to_github.sh https://github.com/mohammedzizi1/coral-rf.git
#
# Before running:
#   1. Create a new empty public repository on GitHub.
#   2. Do not initialize it with README/LICENSE, because this package already includes them.

REMOTE_URL="${1:-}"
if [ -z "$REMOTE_URL" ]; then
  echo "Error: provide the GitHub remote URL."
  echo "Example: bash scripts/publish_to_github.sh https://github.com/mohammedzizi1/coral-rf.git"
  exit 1
fi

git init
git branch -M main
git add .
git commit -m "Initial release of CoRAL-RF research code"
git remote add origin "$REMOTE_URL"
git push -u origin main

echo "Published to $REMOTE_URL"
