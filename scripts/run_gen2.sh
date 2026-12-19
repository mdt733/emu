#!/usr/bin/env bash
# Use the existing WSL environment in a separate, clean checkout.
set -euo pipefail
# Older Windows launchers pipe this file into bash -s. Parse the entire
# block first and keep every child process off the script's input pipe.
{
repo="${EMU_REPO:-$HOME/emu}"
python="$repo/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Expected the existing EMU Python environment at $python" >&2
    exit 1
fi
case "$(git -C "$repo" remote get-url origin)" in
    https://github.com/mdt733/emu|https://github.com/mdt733/emu.git|git@github.com:mdt733/emu.git|ssh://git@github.com/mdt733/emu.git) ;;
    *) echo "Check the EMU repository origin" >&2; exit 1 ;;
esac
base="$HOME/.local/share/emu-gen2"
mkdir -p "$base/checkouts" "$HOME/.local/share/emu-studio"
exec 9>>"$HOME/.local/share/emu-studio/gpu.lock"
flock -n 9 || { echo "Another EMU study is running." >&2; exit 1; }
branch=research/emu-gen2
if [[ "${1:-}" == --qualify ]]; then branch=research/emu-gen2-qualification; fi
git -C "$repo" fetch --no-tags origin "refs/heads/$branch"
sha=$(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}')
dir="$base/checkouts/$sha"
if [[ ! -d "$dir" ]]; then git -C "$repo" worktree add --detach "$dir" "$sha"; fi
cd "$dir"
[[ "$(git rev-parse HEAD)" == "$sha" && -z "$(git status --porcelain)" ]] || {
    echo "Gen2 checkout has local changes. Leaving it untouched." >&2
    exit 1
}
export PYTHONPATH="$dir"
out="$HOME/emu-data/studies/emu-gen2-${sha:0:12}"
if [[ "$branch" == research/emu-gen2-qualification ]]; then
    out="$HOME/emu-data/studies/qualification-${sha:0:12}"
fi
echo "Running Gen2 $sha"
echo "Results in $out"
finish() {
    if [[ -f "$out/results-emu-gen2.zip" ]] && command -v explorer.exe >/dev/null; then
        explorer.exe "$(wslpath -w "$out")" || true
    fi
}
trap finish EXIT
if [[ "$branch" == research/emu-gen2-qualification ]]; then
    echo "Frozen main vs coach-735. Evaluation only, no training."
    "$python" -u -m scripts.qualify --run "$out"
    exit 0
fi
# Optional fallback for the original, SHA-pinned 64-climb teaching file.
if command -v cmd.exe >/dev/null && command -v wslpath >/dev/null; then
    winhome=$(cmd.exe /d /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r' || true)
    if [[ -n "$winhome" ]]; then
        EMU_GEN2_DOWNLOADS=$(wslpath -u "$winhome" 2>/dev/null || true)/Downloads
        export EMU_GEN2_DOWNLOADS
    fi
fi
echo "Starting Python. Main and two parent exams precede four uneven-terrain study PPO runs (125,829,120 new steps)."
"$python" -u -m scripts.gen2 --paired "$@"
} </dev/null
