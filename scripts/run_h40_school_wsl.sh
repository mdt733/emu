#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python="${EMU_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$python" ]] || python="$HOME/emu/.venv/bin/python"
[[ -x "$python" ]] || { echo "Run bash scripts/setup_wsl.sh --cuda13 first"; exit 1; }
export PYTHONPATH="$PWD"
exec "$python" -u -m scripts.school "$@"
