#!/usr/bin/env bash
# Export the project into repo/ (website in docs/, code, inputs) and push it live
# (notes/DECISIONS.md W24, W30).
# Usage: app/publish.sh "what changed" [--data]
#   --data  also rerun build_data.py (only needed when runs or definitions change)
# GitHub Pages redeploys about a minute after the push:
# https://pioneer-research-labs.github.io/mars-greenhouse-explorer/
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MSG="${1:?give a short description of the change}"
if [[ "${2:-}" == "--data" ]]; then
  (cd "$HERE/mockup" && python3 build_data.py | head -1)
fi
python3 "$HERE/export_repo.py"
cd "$HERE/../repo"
git add -A
if git diff --cached --quiet; then
  echo "nothing changed; not pushed"
  exit 0
fi
git commit -q -m "$MSG" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q origin main
echo "pushed $(git rev-parse --short HEAD): $MSG"
