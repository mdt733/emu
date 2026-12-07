#!/usr/bin/env bash
# Default consolidated release-candidate school. Legacy single-run recipe
# remains in source-pinned Git history, not a second competing launch path.
set -euo pipefail
MODE="${1:-plan}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="${EMU_PYTHON:-$REPO/.venv/bin/python}"
[[ -x "$PY" ]] || PY="$HOME/emu/.venv/bin/python"
[[ -x "$PY" ]] || { echo "Install the EMU Python environment"; exit 1; }
SHA="$(git rev-parse --short=12 HEAD)"
ROOT="${EMU_SCHOOL_ROOT:-$HOME/emu-data/studies/consolidated-school-v2-$SHA}"
export PYTHONPATH="$REPO" EMU_PHYSICAL_PROFILE=h40-spring-only XLA_PYTHON_CLIENT_PREALLOCATE=false
case "$MODE" in
  plan) exec "$PY" -m scripts.consolidated_school --root "$ROOT" --plan ;;
  preflight) exec "$PY" -m scripts.consolidated_school --root "$ROOT" --preflight ;;
  gpu-smoke) exec "$PY" -m scripts.consolidated_school --root "$ROOT" --gpu-smoke ;;
  all) exec "$PY" -m scripts.consolidated_school --root "$ROOT" ;;
  report) test -f "$ROOT/results-consolidated-school-v2.zip" && printf '%s\n' "$ROOT/results-consolidated-school-v2.zip" ;;
  *) echo "Usage: $0 plan|preflight|gpu-smoke|all|report" >&2; exit 2 ;;
esac
